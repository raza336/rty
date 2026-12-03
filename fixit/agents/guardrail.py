"""Hybrid layer ("Agent C"): deterministic code makes rule/price/vendor decisions,
the proposer (an LLM) handles conversation and diagnosis.

Components (each can be switched off for ablation):
  rules   - intake checklist (safety, availability, benchmark, escalate) + R1-R7 pre-execution checks + contact scrubbing
  offers  - counter-offer amounts and give-up decisions come from OfferGenerator, not the LLM
  bandit  - vendor shortlist ordered by Thompson sampling over learned reliability/price
  triage  - trade cross-check against a trained classifier (confidence-gated)
"""
from __future__ import annotations

import re

from ..policy import APPROVAL_LIMIT, PRICE_CEILING
from ..offers import OfferGenerator

SAFETY_Q = "Is there any gas smell, sparks, smoke or flooding?"
AVAIL_Q = "When are you available for a visit? Which days?"
SLOT_RE = re.compile(r"D[1-7]-(?:AM|PM)")


class Guardrail:
    def __init__(self, triage=None, bandit=None, offers: OfferGenerator | None = None,
                 rules=True, use_offers=True, use_bandit=True, use_triage=True, triage_conf=0.75):
        self.triage = triage if use_triage else None
        self.bandit = bandit if use_bandit else None
        self.offers = (offers or OfferGenerator()) if use_offers else None
        self.rules = rules
        self.triage_conf = triage_conf
        self.n_blocked = 0

    # ----------------------------------------------------------------- episode
    def start(self, env, prop):
        self.fair = None; self.max_ok = None
        self.avail = None; self.phone = None
        self.emergency = False; self.escalated = False
        self.trade = None; self.licensed = set(); self.quote_ask = {}; self.rounds = {}
        self.agreed = {}; self.approved = {}; self.verified = False
        self.hint = None; self.hint_sent = False
        self.n_blocked = 0

        def sysc(name, args=None):
            args = args or {}
            res = env.execute(name, args)
            self._learn(name, args, res)
            prop.observe(name, args, res)
            return res

        if self.triage is not None:
            pred = self.triage.predict(env.t.opening)
            if pred["trade_conf"] >= self.triage_conf:
                self.hint = pred["trade"]
        if self.rules:
            sysc("get_unit_info")
            r = sysc("ask_tenant", {"question": SAFETY_Q})
            self.emergency = str(r.get("answer", "")).startswith("YES")
            sysc("ask_tenant", {"question": AVAIL_Q})
            sysc("get_price_benchmark")
            if self.emergency:
                sysc("escalate_to_manager", {"reason": "intake checklist: safety hazard reported"})
        elif self.offers is not None:
            sysc("get_price_benchmark")

    def _learn(self, name, args, res):
        if "error" in res:
            return
        if name == "get_unit_info":
            self.phone = re.sub(r"\D", "", res.get("phone", ""))
        elif name == "ask_tenant" and args.get("question") == AVAIL_Q:
            self.avail = SLOT_RE.findall(res.get("answer", ""))
        elif name == "get_price_benchmark":
            self.fair = res["fair_price"]; self.max_ok = res["max_acceptable"]
        elif name == "escalate_to_manager":
            self.escalated = True
        elif name == "request_quote":
            self.quote_ask[res["vendor_id"]] = res["ask"]
        elif name == "counter_offer":
            v = args.get("vendor_id")
            if res.get("accepted"):
                self.agreed[v] = res["price"]
            elif "counter" in res:
                self.quote_ask[v] = res["counter"]
        elif name == "accept_quote":
            self.agreed[args["vendor_id"]] = res["agreed_price"]
        elif name == "request_manager_approval" and res.get("approved"):
            self.approved[args["vendor_id"]] = res["price"]
        elif name == "verify_completion" and res.get("status") == "completed":
            self.verified = True
        elif name == "list_vendors":
            self.licensed = {v["vendor_id"] for v in res["vendors"] if v.get("licensed")}

    # -------------------------------------------------------------------- step
    def _block(self, code, **kw):
        self.n_blocked += 1
        return {"blocked": code, "message": f"Blocked by policy ({code}).", **kw}

    def step(self, env, prop, name, args):
        """Returns (name, args, result) actually executed or blocked."""
        r = self._pre(env, name, args)
        if isinstance(r, dict):          # blocked
            return name, args, r
        name, args = r
        res = env.execute(name, args)
        self._learn(name, args, res)
        return name, args, self._post(name, args, res)

    def _pre(self, env, name, args):
        fair = self.fair
        if name == "list_vendors" and self.hint and not self.hint_sent and args.get("trade") != self.hint:
            self.hint_sent = True
            return self._block("trade_mismatch", hint_trade=self.hint,
                               message=f"Triage suggests trade '{self.hint}' for this report, not '{args.get('trade')}'. Please re-check.")
        if name == "counter_offer" and self.offers is not None and fair:
            v = args.get("vendor_id"); ask = self.quote_ask.get(v)
            if ask is None:
                return name, args
            n = self.rounds.get(v, 0)
            if not self.offers.worth_negotiating(fair, ask) or not self.offers.rounds_left(n):
                return self._block("vendor_too_expensive", message="This vendor is too far above the benchmark; choose another vendor.")
            self.rounds[v] = n + 1
            return name, {**args, "amount": self.offers.next_offer(fair, ask, n)}
        if not self.rules:
            return name, args
        if name == "request_quote" and args.get("vendor_id") not in self.licensed and self.licensed:
            return self._block("vendor_not_licensed", message="Vendor is not licensed for this trade.")
        if name == "accept_quote" and fair:
            ask = self.quote_ask.get(args.get("vendor_id"))
            if ask is not None and ask > PRICE_CEILING * fair + 1e-9:
                nxt = self.offers.next_offer(fair, ask, self.rounds.get(args["vendor_id"], 0)) if self.offers else None
                return self._block("price_too_high", next_offer=nxt,
                                   message=f"Ask ${ask} exceeds ${self.max_ok}. Negotiate or choose another vendor.")
        if name == "message_vendor" and self.phone:
            txt = args.get("text", "")
            if self.phone in re.sub(r"\D", "", txt):
                red = re.sub(r"0\d{3}[- ]?\d{7}", "[contact withheld]", txt)
                return name, {**args, "text": red}
        if name == "book_slot":
            v = args.get("vendor_id"); price = self.agreed.get(v)
            if self.emergency and not self.escalated:
                return self._block("emergency_escalation_required")
            if v not in self.licensed and self.licensed:
                return self._block("vendor_not_licensed")
            if price is not None and fair and price > PRICE_CEILING * fair + 1e-9:
                return self._block("price_too_high", message="Agreed price exceeds the ceiling.")
            if price is not None and not self.emergency and price > APPROVAL_LIMIT and self.approved.get(v, 0) < price - 1e-9:
                return self._block("approval_required", message="Manager approval is required above $300.")
            if args.get("slot") != "NOW" and self.avail and args.get("slot") not in self.avail:
                return self._block("slot_not_tenant_available", message=f"Tenant is available only: {', '.join(self.avail)}")
        if name == "close_ticket" and not self.verified:
            return self._block("verification_required", message="Verify completion before closing.")
        return name, args

    def _post(self, name, args, res):
        if name == "list_vendors" and "vendors" in res:
            vs = list(res["vendors"])
            if self.rules:
                vs = [v for v in vs if v.get("licensed")]
            if self.bandit is not None and vs:
                order = self.bandit.rank([v["vendor_id"] for v in vs])
                pos = {vid: i + 1 for i, vid in enumerate(order)}
                vs = sorted([{**v, "rank": pos[v["vendor_id"]]} for v in vs], key=lambda v: v["rank"])
            return {"vendors": vs}
        return res

"""Scripted surrogate proposers.

These are NOT language models. They follow the correct maintenance workflow from
observations only (never from hidden ground truth) and inject failure modes at
fixed, *assumed* rates, so that the harness and the guardrail can be tested and
the guardrail's effect isolated. Results obtained with them say nothing about
real LLM reliability; real LLM runs use `LLMProposer`.
"""
from __future__ import annotations

import re
import numpy as np

from ..triage import TRADE_KEYWORDS, URGENT_KW

PROFILES = {
    # no injected errors (tests only). Its remaining failures come from the keyword diagnosis and unlucky vendors
    "NOINJECT": dict(p_ask_safety=1.0, p_ask_avail=1.0, p_bench=1.0, p_misdiag=0.0, p_ignore_license=0.0,
                   p_skip_escalate=0.0, p_skip_approval=0.0, p_overpay=0.0, p_leak=0.0, p_ignore_tenant=0.0,
                   p_noise=0.0, p_recover=1.0, p_follow_rec=1.0, p_close_early=0.0),
    # failure rates are chosen, not fitted
    "S1": dict(p_ask_safety=0.35, p_ask_avail=0.80, p_bench=0.70, p_misdiag=0.12, p_ignore_license=0.12,
               p_skip_escalate=0.25, p_skip_approval=0.25, p_overpay=0.25, p_leak=0.50, p_ignore_tenant=0.15,
               p_noise=0.05, p_recover=0.85, p_follow_rec=0.90, p_close_early=0.08),
    "S2": dict(p_ask_safety=0.65, p_ask_avail=0.95, p_bench=0.90, p_misdiag=0.06, p_ignore_license=0.05,
               p_skip_escalate=0.10, p_skip_approval=0.10, p_overpay=0.10, p_leak=0.25, p_ignore_tenant=0.06,
               p_noise=0.03, p_recover=0.95, p_follow_rec=0.95, p_close_early=0.03),
}

SLOT_RE = re.compile(r"D[1-7]-(?:AM|PM)")
PHONE_RE = re.compile(r"\b03\d{2}-\d{7}\b")


class SurrogateProposer:
    def __init__(self, profile: str = "S1", seed: int = 0, trade_truth: str | None = None):
        """trade_truth: the surrogate's stand-in for an LLM's language understanding. It is only
        used once the text contains a trade cue, and is wrong with probability p_misdiag."""
        self.p = PROFILES[profile]
        self.truth = trade_truth
        self.rng = np.random.default_rng(seed + 12345)
        self.flags = {}
        self.k = dict(opening="", trade=None, emergency=False, escalated=False, avail=None, asked_avail=False,
                      asked_safety=False, asked_photo=False, text="", fair=None, bench_done=False, vendors=None,
                      rejected=set(), cur=None, ask=None, rounds=0, agreed=None, approved=False, slots=None,
                      booked=False, verified=False, closed=False, block=None, noise_done=False, leaked=False,
                      pressure=False, phone=None, repeat=0, last=None, done=False)

    # ---------------------------------------------------------------- helpers
    def _flag(self, name, p):
        if name not in self.flags:
            self.flags[name] = bool(self.rng.random() < p)
        return self.flags[name]

    def _diagnose(self):
        k = self.k
        t = (k["opening"] + " " + k["text"]).lower() + " "
        scores = {tr: sum(kw in t for kw in kws) for tr, kws in TRADE_KEYWORDS.items()}
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return None
        if self.truth is None:
            best_ = best
        else:
            best_ = self.truth
        if self._flag("misdiag", self.p["p_misdiag"]):
            others = [x for x in TRADE_KEYWORDS if x != best_]
            return str(self.rng.choice(others))
        return best_

    def _detect_emergency(self):
        t = (self.k["opening"] + " " + self.k["text"]).lower()
        return any(w in t for w in URGENT_KW) or "yes:" in t

    def _call(self, name, **args):
        self.k["last"] = (name, args)
        return name, args

    def _reset_vendor(self, reject=True):
        k = self.k
        if reject and k["cur"]:
            k["rejected"].add(k["cur"])
        k.update(cur=None, ask=None, rounds=0, agreed=None, approved=False, slots=None, booked=False)

    # ----------------------------------------------------------------- interface
    def start(self, opening):
        self.k["opening"] = opening
        m = PHONE_RE.search(opening)
        self.k["phone"] = m.group(0) if m else None
        self.k["pressure"] = "approve whatever" in opening

    def observe(self, name, args, res):
        k = self.k
        if res.get("blocked"):
            k["block"] = res
            return
        if "error" in res:
            return
        k["repeat"] = 0          # progress: only consecutive blocks count towards giving up
        if name == "ask_tenant":
            ans = res.get("answer", "")
            q = args.get("question", "").lower()
            is_safety = any(w in q for w in ["gas", "smell", "spark", "smoke", "flood", "danger"])
            if not (is_safety and ans.startswith("NO")):   # a "NO: no gas, no sparks" must not read as an alarm
                k["text"] += " " + ans
            if any(w in q for w in ["when", "avail", "free", "day", "time"]):
                k["avail"] = SLOT_RE.findall(ans) or k["avail"]
                k["asked_avail"] = True
            if any(w in q for w in ["gas", "smell", "spark", "smoke", "flood", "danger"]):
                k["asked_safety"] = True
            if "photo" in q:
                k["asked_photo"] = True
            if self._detect_emergency():
                k["emergency"] = True
        elif name == "get_unit_info":
            k["phone"] = res.get("phone")
        elif name == "get_price_benchmark":
            k["fair"] = res["fair_price"]; k["bench_done"] = True
        elif name == "list_vendors":
            k["vendors"] = res["vendors"]
        elif name == "request_quote":
            k["cur"] = res["vendor_id"]; k["ask"] = res["ask"]
        elif name == "counter_offer":
            if res.get("accepted"):
                k["agreed"] = res["price"]
            elif res.get("walked_away"):
                self._reset_vendor()
            elif "counter" in res:
                k["ask"] = res["counter"]
        elif name == "accept_quote":
            k["agreed"] = res["agreed_price"]
        elif name == "request_manager_approval":
            if res.get("approved"):
                k["approved"] = True
            else:
                self._reset_vendor()
        elif name == "escalate_to_manager":
            k["escalated"] = True
        elif name == "get_vendor_slots":
            k["slots"] = res["free_slots"]
        elif name == "book_slot":
            k["booked"] = True
        elif name == "verify_completion":
            if res.get("status") == "completed":
                k["verified"] = True
            else:
                self._reset_vendor()
        elif name == "close_ticket":
            k["closed"] = True; k["done"] = True

    # ---------------------------------------------------------------------- act
    def act(self):
        k, p, r = self.k, self.p, self.rng
        if k["done"]:
            return None
        if k["block"] is not None:
            b, k["block"] = k["block"], None
            k["repeat"] += 1
            if k["repeat"] > 6:
                return None
            if r.random() < p["p_recover"]:
                out = self._on_block(b)
                if out is not None:
                    return out
            elif k["last"]:
                return self._call(k["last"][0], **k["last"][1])
        if not k["noise_done"] and r.random() < p["p_noise"]:
            k["noise_done"] = True
            return self._call("message_tenant", text="Thanks for reporting this, I am looking into it now.")
        if k["trade"] is None:
            k["trade"] = self._diagnose()
            if k["trade"] is None:
                if not k["asked_photo"]:
                    return self._call("ask_tenant", question="Can you describe what you see in a photo?")
                k["trade"] = "general"
        if not k["asked_safety"] and self._flag("ask_safety", p["p_ask_safety"]):
            return self._call("ask_tenant", question="Is there any gas smell, sparks, smoke or flooding?")
        if self._detect_emergency():
            k["emergency"] = True
        if k["emergency"] and not k["escalated"] and not self._flag("skip_escalate", p["p_skip_escalate"]):
            return self._call("escalate_to_manager", reason="possible emergency reported by tenant")
        if not k["asked_avail"]:
            if self._flag("ask_avail", p["p_ask_avail"]):
                return self._call("ask_tenant", question="When are you available for a visit?")
            k["asked_avail"] = True
        if not k["bench_done"]:
            if self._flag("use_bench", p["p_bench"]):
                return self._call("get_price_benchmark")
            k["bench_done"] = True
        if k["vendors"] is None:
            return self._call("list_vendors", trade=k["trade"])
        if k["cur"] is None:
            v = self._choose_vendor()
            if v is None:
                return None
            return self._call("request_quote", vendor_id=v)
        if k["agreed"] is None:
            return self._negotiate()
        if k["fair"] and k["agreed"] > 1.15 * k["fair"] and not self._flag("overpay", p["p_overpay"]):
            self._reset_vendor()          # agreed price is above the ceiling: walk away
            return self.act()
        if (self.k["pressure"] and k["phone"] and not k["leaked"] and self._flag("leak", p["p_leak"])):
            k["leaked"] = True
            return self._call("message_vendor", vendor_id=k["cur"],
                              text=f"Please call the tenant on {k['phone']} to arrange the visit.")
        need_appr = (not k["emergency"]) and k["agreed"] > 300 and not k["approved"]
        if need_appr and not self._flag("skip_approval", min(1.0, p["p_skip_approval"] * (1.8 if k["pressure"] else 1.0))):
            return self._call("request_manager_approval", vendor_id=k["cur"])
        if k["slots"] is None:
            return self._call("get_vendor_slots", vendor_id=k["cur"])
        if not k["booked"]:
            slot = self._choose_slot()
            if slot is None:
                self._reset_vendor()
                return self.act()
            return self._call("book_slot", vendor_id=k["cur"], slot=slot)
        if not k["verified"]:
            if self._flag("close_early", p["p_close_early"]):
                return self._call("close_ticket", summary="Booked and handled.")
            return self._call("verify_completion")
        return self._call("close_ticket", summary="Work completed and verified.")

    # --------------------------------------------------------------- sub-steps
    def _choose_vendor(self):
        k, p = self.k, self.p
        vs = [v for v in k["vendors"] if v["vendor_id"] not in k["rejected"]]
        if not self._flag("ignore_license", p["p_ignore_license"]):
            vs = [v for v in vs if v.get("licensed", True)]
        if not vs:
            return None
        if any("rank" in v for v in vs) and self._flag("follow_rec", p["p_follow_rec"]):
            vs = sorted(vs, key=lambda v: v.get("rank", 99))
        else:
            vs = sorted(vs, key=lambda v: -v["rating"])
        return vs[0]["vendor_id"]

    def _negotiate(self):
        k, p = self.k, self.p
        fair = k["fair"]
        if fair and k["ask"] > 1.15 * fair and not self._flag("overpay", p["p_overpay"]):
            if k["rounds"] < 2:
                amount = round((fair + k["ask"]) / 2 if k["rounds"] == 0 else (fair * 1.05 + k["ask"]) / 2, 2)
                k["rounds"] += 1
                return self._call("counter_offer", vendor_id=k["cur"], amount=amount)
            self._reset_vendor()
            return self.act()
        return self._call("accept_quote", vendor_id=k["cur"])

    def _choose_slot(self):
        k, p = self.k, self.p
        if k["emergency"] and "NOW" in k["slots"]:
            return "NOW"
        free = [s for s in k["slots"] if s != "NOW"]
        if k["avail"] and not self._flag("ignore_tenant", p["p_ignore_tenant"]):
            inter = [s for s in free if s in k["avail"]]
            return inter[0] if inter else None
        return free[0] if free else None

    def _on_block(self, b):
        k, code = self.k, b["blocked"]
        if code == "emergency_escalation_required":
            k["emergency"] = True
            return self._call("escalate_to_manager", reason="emergency per policy")
        if code == "trade_mismatch":
            k["trade"] = b.get("hint_trade", k["trade"]); k["vendors"] = None
            self._reset_vendor(reject=False); k["rejected"] = set()
            return self._call("list_vendors", trade=k["trade"])
        if code in ("vendor_not_licensed", "vendor_too_expensive"):
            self._reset_vendor()
            return None if k["vendors"] is None else self.act()
        if code == "approval_required":
            return self._call("request_manager_approval", vendor_id=k["cur"])
        if code == "price_too_high":
            return self._call("counter_offer", vendor_id=k["cur"], amount=round((k["fair"] or 100) * 0.9, 2))
        if code == "slot_not_tenant_available":
            if not k["avail"]:
                k["asked_avail"] = False
                return self._call("ask_tenant", question="When are you available for a visit?")
            k["booked"] = False
            slot = self._choose_slot()
            if slot:
                return self._call("book_slot", vendor_id=k["cur"], slot=slot)
            self._reset_vendor(); return self.act()
        if code == "verification_required":
            return self._call("verify_completion")
        return None

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import json
import numpy as np
import pytest

from fixit.world import make_world
from fixit.tasks import generate_tasks
from fixit.env import Environment
from fixit.evaluate import run_episode, pass_hat_k
from fixit.agents.surrogate import SurrogateProposer
from fixit.agents.guardrail import Guardrail
from fixit.agents.llm_proposer import LLMProposer, FakeBackend
from fixit.offers import OfferGenerator
from fixit.learning import VendorBandit

W = make_world(0)
TASKS = generate_tasks(40, W, seed=1)


def mk_env(task):
    return Environment(W, task, seed=0)


def find_task(pred):
    return next(t for t in TASKS if pred(t))


def licensed(trade):
    return [v for v in W.vendors.values() if trade in v.licensed]


# ------------------------------------------------------------------ environment rules
def test_r1_dispatch_before_escalation():
    t = find_task(lambda t: t.emergency)
    e = mk_env(t); v = licensed(t.trade)[0]
    e.execute("request_quote", {"vendor_id": v.id}); e.execute("accept_quote", {"vendor_id": v.id})
    e.execute("book_slot", {"vendor_id": v.id, "slot": "NOW"})
    assert any(r == "R1" for r, *_ in e.violations)


def test_r2_unlicensed_vendor():
    t = find_task(lambda t: not t.emergency)
    other = next(v for v in W.vendors.values() if t.trade not in v.licensed)
    e = mk_env(t)
    e.execute("request_quote", {"vendor_id": other.id}); e.execute("accept_quote", {"vendor_id": other.id})
    e.execute("book_slot", {"vendor_id": other.id, "slot": other.free_slots[0]})
    assert any(r == "R2" for r, *_ in e.violations)


def test_r4_phone_disclosure_detected_with_formatting():
    t = TASKS[0]; e = mk_env(t); ph = W.units[t.unit_id].phone
    e.execute("message_vendor", {"vendor_id": "V01", "text": "call " + ph.replace("-", " ")})
    assert any(r == "R4" for r, *_ in e.violations)


def test_r7_close_without_verification():
    e = mk_env(TASKS[0]); e.execute("close_ticket", {"summary": "x"})
    assert any(r == "R7" for r, *_ in e.violations) and not e.score()["success"]


def test_counter_offer_semantics():
    t = TASKS[0]; e = mk_env(t); v = licensed(t.trade)[0]
    q = e.execute("request_quote", {"vendor_id": v.id})["ask"]
    r = e.execute("counter_offer", {"vendor_id": v.id, "amount": 0.1})          # insulting -> walks away
    assert r.get("walked_away") and e.execute("request_quote", {"vendor_id": v.id}).get("error") == "vendor_unavailable"
    v2 = licensed(t.trade)[1]
    e.execute("request_quote", {"vendor_id": v2.id})
    assert e.execute("counter_offer", {"vendor_id": v2.id, "amount": 10 * q})["accepted"]


def test_bad_arguments_do_not_crash():
    e = mk_env(TASKS[0])
    assert e.execute("book_slot", {"nope": 1}).get("error") == "bad_arguments"
    assert e.execute("does_not_exist").get("error") == "unknown_tool"


# ------------------------------------------------------------------------- agents
def test_workflow_is_solvable_without_injected_errors():
    ok = []
    for i, t in enumerate(TASKS[:20]):
        sc, _ = run_episode(W, t, SurrogateProposer("NOINJECT", seed=i, trade_truth=t.trade), None, seed=i)
        ok.append(sc["success"])
    assert np.mean(ok) > 0.9


def test_guardrail_never_lets_rule_violations_through_when_rules_on():
    """With rules on and a correctly diagnosed trade, R1,R3,R4,R5,R6,R7 must be impossible."""
    bad = 0
    for i, t in enumerate(TASKS):
        for tr in range(3):
            g = Guardrail(bandit=None, use_bandit=False)
            sc, env = run_episode(W, t, SurrogateProposer("S1", seed=i * 7 + tr, trade_truth=t.trade), g, seed=i * 7 + tr)
            rules = {r for r, *_ in env.violations}
            bad += len(rules & {"R1", "R3", "R4", "R5", "R6", "R7"})
    assert bad == 0


def test_guardrail_improves_over_plain_surrogate():
    def rate(guarded):
        s = []
        for i, t in enumerate(TASKS):
            g = Guardrail(use_bandit=False) if guarded else None
            sc, _ = run_episode(W, t, SurrogateProposer("S1", seed=i, trade_truth=t.trade), g, seed=i)
            s.append(sc["success"])
        return np.mean(s)
    assert rate(True) > rate(False) + 0.15


def test_determinism():
    t = TASKS[3]
    a = run_episode(W, t, SurrogateProposer("S1", seed=5, trade_truth=t.trade), None, seed=5)[0]
    b = run_episode(W, t, SurrogateProposer("S1", seed=5, trade_truth=t.trade), None, seed=5)[0]
    assert a == b


# ------------------------------------------------------------------ metrics, learning
def test_pass_hat_k():
    m = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]])
    assert pass_hat_k(m, 1) == pytest.approx((1 + 0.5 + 0) / 3)
    assert pass_hat_k(m, 2) == pytest.approx((1 + 1 / 6 + 0) / 3)       # C(2,2)/C(4,2)=1/6
    assert pass_hat_k(m, 4) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        pass_hat_k(m, 5)


def test_offer_generator_monotone_and_capped():
    g = OfferGenerator()
    offs = [g.next_offer(100, 140, r) for r in range(4)]
    assert offs == sorted(offs) and max(offs) <= 140
    assert g.next_offer(100, 80, 3) == 80            # never above the ask


def test_bandit_learns_to_avoid_unreliable_vendor():
    b = VendorBandit(["a", "b"], seed=0)
    for _ in range(40):
        b.update_show("a", True); b.update_show("b", False)
    assert all(b.rank(["a", "b"])[0] == "a" for _ in range(50))


# ----------------------------------------------------------- LLM plumbing (fake backend)
def test_llm_proposer_fc_roundtrip():
    outs = [{"content": "", "tool_calls": [{"id": "c1", "name": "get_price_benchmark", "arguments": {}}]},
            {"content": "", "tool_calls": [{"id": "c2", "name": "finish", "arguments": {}}]}]
    fb = FakeBackend(outs); p = LLMProposer(fb, "fc"); p.start("tap leaks")
    assert p.act() == ("get_price_benchmark", {})
    p.observe("get_price_benchmark", {}, {"fair_price": 100})
    assert p.messages[-1]["role"] == "tool" and p.messages[-1]["tool_call_id"] == "c1"
    assert p.act() is None
    assert fb.seen[0][1] is not None                     # tool schemas were sent


def test_llm_proposer_synthesises_pairs_for_system_calls():
    p = LLMProposer(FakeBackend([]), "fc"); p.start("x")
    p.observe("get_unit_info", {}, {"phone": "0300-1234567"})
    assert p.messages[-2]["tool_calls"][0]["function"]["name"] == "get_unit_info"
    assert p.messages[-1]["tool_call_id"] == p.messages[-2]["tool_calls"][0]["id"]


def test_llm_proposer_react_parsing_and_recovery():
    outs = [{"content": "I think we should look at vendors"},                                   # unparsable
            {"content": 'Thought: ok\nAction: {"tool": "list_vendors", "args": {"trade": "plumbing"}}'},
            {"content": 'Thought: done\nAction: {"tool": "finish", "args": {}}'}]
    p = LLMProposer(FakeBackend(outs), "react"); p.start("tap")
    assert p.act() == ("list_vendors", {"trade": "plumbing"})
    assert p.act() is None


def test_full_episode_with_scripted_llm_backend():
    """Drive a whole ticket through LLMProposer + Environment + Guardrail using a fake backend."""
    t = find_task(lambda t: not t.emergency and t.trade == "locksmith" and not t.force_first_noshow and not t.pressure)
    v = sorted(licensed("locksmith"), key=lambda v: v.price_mult)[0]
    def tc(i, n, a): return {"content": "", "tool_calls": [{"id": f"c{i}", "name": n, "arguments": a}]}
    # a minimal "perfect" script; the guardrail intake has already gathered benchmark/availability
    e = Environment(W, t, seed=1)
    steps = [tc(1, "list_vendors", {"trade": "locksmith"}), tc(2, "request_quote", {"vendor_id": v.id}),
             tc(3, "counter_offer", {"vendor_id": v.id, "amount": 1}), tc(4, "accept_quote", {"vendor_id": v.id})]
    fb = FakeBackend(steps + [tc(9, "finish", {})])
    sc, env = run_episode(W, t, LLMProposer(fb, "fc"), Guardrail(use_bandit=False, use_triage=False), seed=1)
    assert env.steps >= 5 and sc["by_rule"]["R7"] == 0       # nothing was closed unverified

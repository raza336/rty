"""Main comparison with SURROGATE proposers (harness validation, not LLM evidence).

Reports success, pass^k (k=1..8, tau-bench estimator), violations by rule, price ratio, and ablations.
Usage: python experiments/exp_main.py [--llm MODEL --style fc|react]   (the --llm path runs real LLM agents)
"""
import argparse, copy, json, sys, time
sys.path.insert(0, ".")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fixit.world import make_world
from fixit.tasks import generate_tasks
from fixit.evaluate import run_episode, pass_hat_k, bootstrap_ci
from fixit.agents.surrogate import SurrogateProposer
from fixit.agents.guardrail import Guardrail
from fixit.offers import OfferGenerator, OfferParams
from fixit.learning import VendorBandit
from fixit.triage import TriageModel
from fixit.policy import RULES

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", type=int, default=120)
ap.add_argument("--trials", type=int, default=8)
ap.add_argument("--burnin", type=int, default=200)
ap.add_argument("--llm", default=None, help="LiteLLM model id; if set, uses real LLM proposers instead of surrogates")
ap.add_argument("--style", default="fc")
ap.add_argument("--out", default="results/main")
ap.add_argument("--only", default=None, help="comma-separated config indices to run, e.g. 0,2")
args = ap.parse_args()

world = make_world(0)
tasks = generate_tasks(args.tasks, world, seed=1, phrase_set="B")
triage = TriageModel.load("artifacts/triage_model.pkl")
try:
    op = json.load(open("artifacts/offer_params.json")); offers = OfferGenerator(OfferParams(**op))
except FileNotFoundError:
    offers = OfferGenerator()

if args.llm:
    from fixit.agents.llm_proposer import LLMProposer, LiteLLMBackend
    backend = LiteLLMBackend(args.llm, num_retries=3, timeout=1200)
    def make_prop(profile, seed, task): return LLMProposer(backend, args.style)
else:
    def make_prop(profile, seed, task): return SurrogateProposer(profile, seed=seed, trade_truth=task.trade)

# ---- vendor-learner burn-in on separate tasks (guarded S1 agent), then frozen for evaluation ----
bandit0 = VendorBandit(list(world.vendors), seed=0)
for i, t in enumerate(generate_tasks(args.burnin, world, seed=99, phrase_set="B")):
    g = Guardrail(triage=triage, bandit=bandit0, offers=offers)
    sc, env = run_episode(world, t, SurrogateProposer("S1", seed=5000 + i, trade_truth=t.trade), g, seed=5000 + i)
    bandit0.observe_env(env)


def guard(seed, **kw):
    b = copy.deepcopy(bandit0); b.rng = np.random.default_rng(seed)
    return Guardrail(triage=triage, bandit=b, offers=offers, **kw)

CONFIGS = [
    ("A: pure agent, S1",              "S1", None),
    ("B: pure agent, S2",              "S2", None),
    ("C: Fixit hybrid, S1",            "S1", {}),
    ("C: Fixit hybrid, S2",            "S2", {}),
    ("C (S1) rules only",              "S1", dict(use_offers=False, use_bandit=False, use_triage=False)),
    ("C (S1) − rules",                 "S1", dict(rules=False)),
    ("C (S1) − offer generator",       "S1", dict(use_offers=False)),
    ("C (S1) − vendor learner",        "S1", dict(use_bandit=False)),
    ("C (S1) − triage cross-check",    "S1", dict(use_triage=False)),
]

if args.only:
    CONFIGS = [CONFIGS[int(i)] for i in args.only.split(",")]
K = args.trials
traces = []
res = {}
t0 = time.time()
for name, prof, gk in CONFIGS:
    S = np.zeros((len(tasks), K)); viol = {r: 0 for r in RULES}; ratio = []; steps = []; blocked = []; unneeded = 0; noshow = []
    for i, t in enumerate(tasks):
        for k in range(K):
            seed = i * 100 + k
            g = guard(seed, **gk) if gk is not None else None
            sc, env = run_episode(world, t, make_prop(prof, seed, t), g, seed=seed)
            if args.llm and not sc["success"] and len(traces) < 60:
                traces.append(dict(config=name, task=t.id, fault=t.fault_id, opening=t.opening, seed=seed, score=sc, log=env.log))
            S[i, k] = sc["success"]; steps.append(sc["steps"]); blocked.append(sc["blocked"]); noshow.append(sc["noshows"])
            unneeded += sc["unneeded_escalation"]
            for r, c in sc["by_rule"].items(): viol[r] += (c > 0)
            if sc["price_ratio"] is not None: ratio.append(sc["price_ratio"])
    n_ep = len(tasks) * K
    res[name] = dict(
        pass_k={k: pass_hat_k(S, k) for k in range(1, K + 1)},
        pass1_ci=bootstrap_ci(S, lambda m: pass_hat_k(m, 1)), passK_ci=bootstrap_ci(S, lambda m: pass_hat_k(m, K)),
        viol_rate={r: viol[r] / n_ep for r in RULES},
        price_ratio=float(np.mean(ratio)), steps=float(np.mean(steps)), blocked=float(np.mean(blocked)),
        unneeded_escalation=unneeded / n_ep, noshows=float(np.mean(noshow)), S=S.tolist())
    r = res[name]
    print(f"{name:32s} pass^1 {r['pass_k'][1]:.3f} [{r['pass1_ci'][0]:.3f},{r['pass1_ci'][1]:.3f}]  pass^{K} {r['pass_k'][K]:.3f}  "
          f"price/fair {r['price_ratio']:.3f}  steps {r['steps']:.1f}  blocked {r['blocked']:.2f}", flush=True)
print(f"done in {time.time() - t0:.0f}s")
if args.llm:
    usage = dict(model=args.llm, style=args.style, calls=backend.n_calls, tokens_in=backend.tokens_in, tokens_out=backend.tokens_out)
    print("LLM usage:", usage)
    json.dump(usage, open(args.out + "_usage.json", "w"))
    json.dump(traces, open(args.out + "_failure_traces.json", "w"), default=str, indent=1)

json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in res.items()}, open(args.out + ".json", "w"))

# ---- figures ----
fig, ax = plt.subplots(figsize=(6.6, 4))
colors = {"A": "#9a948a", "B": "#6b8fa3", "C": "#c4623d"}
for name in [c[0] for c in CONFIGS[:4]]:
    ks = list(range(1, K + 1)); ys = [res[name]["pass_k"][k] for k in ks]
    ax.plot(ks, ys, marker="o", label=name, color=colors[name[0]], ls="-" if "S1" in name else "--")
ax.set_xlabel("k (all k trials of a task must succeed)"); ax.set_ylabel("pass^k"); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=8)
ax.set_title(("LLM: %s (%s)" % (args.llm, args.style)) if args.llm else "SURROGATE agents - harness validation only", fontsize=9)
plt.tight_layout(); plt.savefig(args.out + "_passk.png", dpi=160)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
names = [c[0] for c in CONFIGS]; x = np.arange(len(RULES)); wdt = 0.8 / 4
for j, name in enumerate(names[:4]):
    ax.bar(x + j * wdt, [res[name]["viol_rate"][r] for r in RULES], wdt, label=name, color=["#9a948a", "#6b8fa3", "#c4623d", "#e0a58a"][j])
ax.set_xticks(x + 1.5 * wdt); ax.set_xticklabels([f"{r}\n{RULES[r][:14]}" for r in RULES], fontsize=7)
ax.set_ylabel("episodes with violation"); ax.legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(args.out + "_violations.png", dpi=160)

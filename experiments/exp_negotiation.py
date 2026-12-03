"""Tune the deterministic offer generator on simulated vendors; evaluate on held-out vendors.

Uses the real Environment counter-offer semantics (vendor private floor, walk-away rule).
Reward per vendor = (1.15 - price/fair) if a policy-compliant deal is reached, else 0; minus 0.005 per round.
"""
import itertools, json, sys
sys.path.insert(0, ".")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fixit.world import World, Unit, sample_vendor
from fixit.tasks import Task
from fixit.env import Environment
from fixit.offers import OfferGenerator, OfferParams
from fixit.policy import PRICE_CEILING

FAIR = 200.0
TASK = Task("N", "U01", "leaky_tap", "plumbing", "routine", False, FAIR, "", False, ("D1-AM",), False, False)


def sample_vendors(n, seed):
    rng = np.random.default_rng(seed)
    return [sample_vendor(rng, f"V{i}", "plumbing") for i in range(n)]


def run(strategy, v, seed):
    w = World({"U01": Unit("U01", "t", "0300-1234567", "A")}, {v.id: v})
    e = Environment(w, TASK, seed)
    ask = e.execute("request_quote", {"vendor_id": v.id})["ask"]
    rounds = 0
    price = None
    if strategy == "accept_first":
        price = ask
    elif strategy == "naive_midpoint":      # what the scripted LLM surrogate does
        while ask > PRICE_CEILING * FAIR and rounds < 2:
            amt = (FAIR + ask) / 2 if rounds == 0 else (FAIR * 1.05 + ask) / 2
            r = e.execute("counter_offer", {"vendor_id": v.id, "amount": round(amt, 2)}); rounds += 1
            if r.get("accepted"): ask = r["price"]; break
            if r.get("walked_away"): return None, rounds
            ask = r["counter"]
        price = ask
    else:                                    # OfferGenerator with params
        g = strategy
        while not g.acceptable(FAIR, ask):
            if not g.worth_negotiating(FAIR, ask) or not g.rounds_left(rounds):
                return None, rounds
            r = e.execute("counter_offer", {"vendor_id": v.id, "amount": g.next_offer(FAIR, ask, rounds)}); rounds += 1
            if r.get("accepted"): ask = r["price"]; break
            if r.get("walked_away"): return None, rounds
            ask = r["counter"]
        price = ask
    if price is None or price > PRICE_CEILING * FAIR + 1e-9:
        return None, rounds
    return price / FAIR, rounds


def evaluate(strategy, vendors, seed0=0):
    out = [run(strategy, v, seed0 + i) for i, v in enumerate(vendors)]
    deal = np.array([o[0] is not None for o in out]); ratio = np.array([o[0] if o[0] is not None else np.nan for o in out])
    rounds = np.array([o[1] for o in out])
    reward = np.where(deal, PRICE_CEILING - np.nan_to_num(ratio), 0.0) - 0.005 * rounds
    return dict(deal_rate=float(deal.mean()), mean_ratio=float(np.nanmean(ratio)), rounds=float(rounds.mean()),
                reward=float(reward.mean()), _r=reward)


train, test = sample_vendors(500, 0), sample_vendors(500, 1)
grid = [OfferParams(s, st, 3, gu) for s, st, gu in itertools.product([0.6, 0.7, 0.8, 0.85, 0.9, 1.0], [0.03, 0.05, 0.08, 0.12, 0.16], [1.25, 1.35, 1.45, 1.6])]
scores = [(evaluate(OfferGenerator(p), train)["reward"], p) for p in grid]
scores.sort(key=lambda x: -x[0])
best = scores[0][1]
print("best params:", best, "train reward", round(scores[0][0], 4))
default = OfferParams()
rows = {"accept_first": "accept_first", "naive_midpoint (LLM-style)": "naive_midpoint",
        "generator (untuned default)": OfferGenerator(default), "generator (tuned on train vendors)": OfferGenerator(best)}
res = {}
rng = np.random.default_rng(0)
for name, strat in rows.items():
    r = evaluate(strat, test)
    b = [rng.choice(r["_r"], len(r["_r"])).mean() for _ in range(1000)]
    res[name] = {k: round(v, 4) for k, v in r.items() if k != "_r"} | {"reward_ci95": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]}
    print(f"{name:38s} deal {r['deal_rate']:.3f}  price/fair {r['mean_ratio']:.3f}  rounds {r['rounds']:.2f}  reward {r['reward']:.4f}  CI {res[name]['reward_ci95']}")
res["best_params"] = dict(start=best.start, step=best.step, max_rounds=best.max_rounds, give_up_ratio=best.give_up_ratio)
json.dump(res, open("results/negotiation.json", "w"), indent=1)
json.dump(res["best_params"], open("artifacts/offer_params.json", "w"))
fig, ax = plt.subplots(figsize=(6, 3.2))
names = list(rows); vals = [res[n]["reward"] for n in names]
err = [[res[n]["reward"] - res[n]["reward_ci95"][0] for n in names], [res[n]["reward_ci95"][1] - res[n]["reward"] for n in names]]
ax.barh(names, vals, xerr=err, color="#c4623d"); ax.set_xlabel("reward per vendor (held-out vendors, 95% CI)"); ax.invert_yaxis()
plt.tight_layout(); plt.savefig("results/negotiation.png", dpi=160)

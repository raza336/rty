"""Sequential vendor selection: does learning reliability/price from outcomes beat static heuristics?

Per job: pick one licensed vendor for a random trade; reward = show_up - 0.3*(quote_ratio - 1).
Learners see only outcomes (show-up, quote/fair), never the hidden traits. 40 independent worlds x 400 jobs.
"""
import json, sys
sys.path.insert(0, ".")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fixit.world import make_world
from fixit.catalogue import TRADES
from fixit.learning import VendorBandit

N_JOBS, N_WORLDS, W_PRICE = 400, 40, 0.3
POLICIES = ["random", "top_rating", "greedy_success", "thompson (ours)", "oracle"]


def simulate(world_seed):
    w = make_world(world_seed)
    by_trade = {t: [v for v in w.vendors.values() if t in v.licensed] for t in TRADES}
    exp = {v.id: v.reliability - W_PRICE * (v.price_mult - 1) for v in w.vendors.values()}
    out = {}
    for pol in POLICIES:
        rng = np.random.default_rng(1000 + world_seed)               # same job sequence for every policy
        jobs = [str(rng.choice(TRADES)) for _ in range(N_JOBS)]
        orng = np.random.default_rng(2000 + world_seed)              # outcome noise
        bandit = VendorBandit(list(w.vendors), seed=world_seed, price_weight=W_PRICE)
        wins = {v: 1.0 for v in w.vendors}; tries = {v: 2.0 for v in w.vendors}   # greedy_success prior 0.5
        regret, shows, ratios = [], [], []
        for t in jobs:
            vs = by_trade[t]
            if pol == "random": v = vs[int(orng.integers(len(vs)))]
            elif pol == "top_rating": v = max(vs, key=lambda x: x.rating)
            elif pol == "greedy_success": v = max(vs, key=lambda x: wins[x.id] / tries[x.id])
            elif pol == "thompson (ours)":
                top = bandit.rank([y.id for y in vs])[0]          # sample once per decision
                v = next(x for x in vs if x.id == top)
            else: v = max(vs, key=lambda x: exp[x.id])
            show = bool(orng.random() < v.reliability)
            ratio = v.price_mult * float(orng.uniform(0.95, 1.05))
            wins[v.id] += show; tries[v.id] += 1
            bandit.update_show(v.id, show); bandit.update_ratio(v.id, ratio)
            best = max(exp[x.id] for x in vs)
            regret.append(best - exp[v.id]); shows.append(show); ratios.append(v.price_mult)
        out[pol] = dict(cum_regret=np.cumsum(regret), late_show=np.mean(shows[-100:]), late_ratio=np.mean(ratios[-100:]))
    return out

runs = [simulate(s) for s in range(N_WORLDS)]
summary = {}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
colors = {"random": "#9a948a", "top_rating": "#c9a24a", "greedy_success": "#6b8fa3", "thompson (ours)": "#c4623d", "oracle": "#2f2f2f"}
for pol in POLICIES:
    cr = np.array([r[pol]["cum_regret"] for r in runs])
    m = cr.mean(0); se = cr.std(0, ddof=1) / np.sqrt(N_WORLDS)
    ax.plot(m, label=pol, color=colors[pol], lw=2 if "ours" in pol else 1.3, ls="--" if pol == "oracle" else "-")
    ax.fill_between(range(N_JOBS), m - 1.96 * se, m + 1.96 * se, color=colors[pol], alpha=0.15)
    summary[pol] = dict(final_regret=round(float(m[-1]), 2), final_regret_ci=[round(float(m[-1] - 1.96 * se[-1]), 2), round(float(m[-1] + 1.96 * se[-1]), 2)],
                        show_rate_last100=round(float(np.mean([r[pol]["late_show"] for r in runs])), 3),
                        price_ratio_last100=round(float(np.mean([r[pol]["late_ratio"] for r in runs])), 3))
ax.set_xlabel("jobs completed"); ax.set_ylabel("cumulative regret vs oracle"); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig("results/vendor_learning.png", dpi=160)
json.dump(summary, open("results/vendor_learning.json", "w"), indent=1)
print(f"{'policy':18s}{'final regret (95% CI)':>28s}{'show rate (last 100)':>22s}{'quote/fair (last 100)':>24s}")
for p, s in summary.items():
    print(f"{p:18s}{s['final_regret']:>10.2f} {str(s['final_regret_ci']):>17s}{s['show_rate_last100']:>22.3f}{s['price_ratio_last100']:>24.3f}")

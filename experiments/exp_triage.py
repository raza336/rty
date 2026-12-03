"""Triage classifier: train on phrase set A, test on held-out set B and a hand-written hard set.
Compares TF-IDF only vs TF-IDF + pretrained word vectors vs a keyword baseline."""
import json, sys
sys.path.insert(0, ".")
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from fixit.triage import TriageModel, make_dataset, HARD_SET, keyword_baseline

METRICS = ["trade_acc", "urg_acc", "urg_macroF1", "emerg_recall"]
res = {}
for seed in range(5):
    Xa, ta, ua, _ = make_dataset("A", 60, seed)
    models = {"tfidf": TriageModel(mode="tfidf").fit(Xa, ta, ua), "tfidf+vec": TriageModel(mode="tfidf+vec").fit(Xa, ta, ua)}
    splits = {
        "heldout_B": make_dataset("B", 40, 100 + seed)[:3],
        "heldout_B_vague": make_dataset("B", 40, 200 + seed, include_vague=True)[:3],
        "hard_handwritten": ([h[0] for h in HARD_SET], [h[1] for h in HARD_SET], [h[2] for h in HARD_SET]),
    }
    for sname, (X, t, u) in splits.items():
        preds = {n: m.predict_batch(X) for n, m in models.items()}
        kt, ku = zip(*[keyword_baseline(x) for x in X]); preds["keyword"] = (list(kt), list(ku))
        em = [i for i, x in enumerate(u) if x == "emergency"]
        for n, (pt, pu) in preds.items():
            r = res.setdefault((sname, n), {k: [] for k in METRICS})
            r["trade_acc"].append(accuracy_score(t, pt)); r["urg_acc"].append(accuracy_score(u, pu))
            r["urg_macroF1"].append(f1_score(u, pu, average="macro"))
            r["emerg_recall"].append(float(np.mean([pu[i] == "emergency" for i in em])))
    if seed == 0:
        models["tfidf+vec"].save("artifacts/triage_model.pkl")
out = {f"{s}|{n}": {m: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)] for m, v in d.items()} for (s, n), d in res.items()}
json.dump(out, open("results/triage.json", "w"), indent=1)
print(f"{'split | model':34s}" + "".join(f"{k:>16s}" for k in METRICS))
for k, d in out.items():
    print(f"{k:34s}" + "".join(f"{v[0]:>10.3f}±{v[1]:.3f}" for v in d.values()))

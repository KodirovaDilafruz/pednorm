# -*- coding: utf-8 -*-
"""Paired delta-AUC: bootstrap CI for the A-minus-B difference on identical resamples."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import run_experiment as R

d = R.prepare(R.load_nhanes(str(DATA_DIR / "cycle_2017_2020")))
tr, te = train_test_split(d, test_size=0.3, random_state=R.SEED, stratify=d["y"])
y = te["y"].to_numpy()
full = json.load(open("natijalar/ablation_full.json"))
P = {k: np.asarray(v["_p"]) for k, v in full.items()}
for k, p in P.items():
    assert len(p) == len(y), (k, len(p), len(y))

rng = np.random.default_rng(R.SEED)
B = 4000
idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]

def paired(a, b, label):
    obs = roc_auc_score(y, P[b]) - roc_auc_score(y, P[a])
    diffs = np.empty(B)
    for i in range(B):
        s = np.concatenate([rng.choice(idx_pos, len(idx_pos), True),
                            rng.choice(idx_neg, len(idx_neg), True)])
        diffs[i] = roc_auc_score(y[s], P[b][s]) - roc_auc_score(y[s], P[a][s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p2 = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    print(f"{label:28s} dAUC = {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"P(dAUC>0) = {(diffs>0).mean():.3f}  p = {max(p2,1/B):.4f}")
    return dict(delta=round(float(obs),4), lo=round(float(lo),4),
                hi=round(float(hi),4), p_gt0=round(float((diffs>0).mean()),3),
                pval=round(float(max(p2,1/B)),4))

print(f"\nsinov to'plami: n={len(y)}, musbat={int(y.sum())} ({y.mean()*100:.1f}%)\n")
out = {}
out["XGBoost"] = paired("A | XGBoost", "B | XGBoost", "XGBoost  B - A")
out["LR"] = paired("A | Logistik regressiya", "B | Logistik regressiya",
                   "Logistik regr.  B - A")
print()
out["B_LR_vs_B_XGB"] = paired("B | XGBoost", "B | Logistik regressiya",
                              "B: LR - XGBoost")
json.dump(out, open("natijalar/paired_delta.json","w"), indent=1)
print("\nsaqlandi: natijalar/paired_delta.json")

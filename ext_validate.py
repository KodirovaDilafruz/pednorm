# -*- coding: utf-8 -*-
"""Temporal external validation: fit on the 2017-2020 (P) cycle, test on 2021-2023 (L)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

import json, os, numpy as np, pandas as pd
import run_experiment as R
from pednorm import PedNormTransformer
from sklearn.metrics import roc_auc_score, brier_score_loss

L_MAP = {"DEMO_L": R.NHANES_MAP["P_DEMO"], "BIOPRO_L": R.NHANES_MAP["P_BIOPRO"],
         "CBC_L": R.NHANES_MAP["P_CBC"], "LUX_L": R.NHANES_MAP["P_LUX"],
         "BMX_L": R.NHANES_MAP["P_BMX"]}

def load_cycle(folder, mapping):
    out = None
    for stem, cols in mapping.items():
        df = pd.read_sas(os.path.join(folder, f"{stem}.XPT"), format="xport")
        keep = {k: v for k, v in cols.items() if k in df.columns}
        df = df[list(keep)].rename(columns=keep)
        print(f"  {stem:9s} {len(df):6d} rows, {len(keep)} columns")
        out = df if out is None else out.merge(df, on="SEQN", how="outer")
    return out

print("2017-2020 (P) sikli:")
dev = R.prepare(R.load_nhanes(str(DATA_DIR / "cycle_2017_2020")))
print("2021-2023 (L) sikli:")
ext = R.prepare(load_cycle(str(DATA_DIR / "cycle_2021_2023"), L_MAP))
print(f"\no'qitish (P): {len(dev)} nafar, musbat {int(dev.y.sum())} ({dev.y.mean()*100:.1f}%)")
print(f"tashqi  (L): {len(ext)} nafar, musbat {int(ext.y.sum())} ({ext.y.mean()*100:.1f}%)")

ref = dev[dev["y"] == 0]
print(f"LMS reference sample: {len(ref)} (P cycle only, y=0)")
tf = PedNormTransformer(analytes=R.ANALYTES); tf.fit(ref)

Xd_raw, Xe_raw = tf.transform_raw(dev), tf.transform_raw(ext)
Xd_pn,  Xe_pn  = tf.transform(dev),     tf.transform(ext)
res = {}
res.update({f"A | {k}": v for k, v in
            R.fit_eval(Xd_raw, dev["y"], Xe_raw, ext["y"], "A xom").items()})
res.update({f"B | {k}": v for k, v in
            R.fit_eval(Xd_pn, dev["y"], Xe_pn, ext["y"], "B PedNorm").items()})

y = ext["y"].to_numpy()
P = {k: np.asarray(v["_p"]) for k, v in res.items()}
rng = np.random.default_rng(R.SEED); B = 4000
ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
def paired(a, b, lab):
    obs = roc_auc_score(y, P[b]) - roc_auc_score(y, P[a])
    dd = np.empty(B)
    for i in range(B):
        s = np.concatenate([rng.choice(ip, len(ip), True), rng.choice(ineg, len(ineg), True)])
        dd[i] = roc_auc_score(y[s], P[b][s]) - roc_auc_score(y[s], P[a][s])
    lo, hi = np.percentile(dd, [2.5, 97.5])
    p2 = max(2*min((dd <= 0).mean(), (dd >= 0).mean()), 1/B)
    print(f"{lab:30s} dAUC = {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p = {p2:.4f}")
    return dict(delta=round(float(obs),4), lo=round(float(lo),4), hi=round(float(hi),4),
                pval=round(float(p2),4))

tab = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in res.items()}).T
print("\n" + "="*78); print("TASHQI VALIDATSIYA (2021-2023)"); print("="*78)
print(tab[["AUC","AUC_lo","AUC_hi","Brier","calib_intercept","calib_slope","max_net_benefit"]].to_string())
print()
pd_ = {}
pd_["LR"]  = paired("A | Logistik regressiya", "B | Logistik regressiya", "LR:      B - A")
pd_["XGB"] = paired("A | XGBoost", "B | XGBoost", "XGBoost: B - A")
pd_["LRvsXGB"] = paired("B | XGBoost", "B | Logistik regressiya", "B: LR - XGBoost")

os.makedirs("natijalar_ext", exist_ok=True)
tab.to_csv("natijalar_ext/external_results.csv")
json.dump(res, open("natijalar_ext/external_full.json","w"), indent=1)
json.dump(pd_, open("natijalar_ext/external_paired.json","w"), indent=1)
json.dump({"n_dev":int(len(dev)),"pos_dev":int(dev.y.sum()),
           "n_ext":int(len(ext)),"pos_ext":int(ext.y.sum()),
           "n_ref":int(len(ref))}, open("natijalar_ext/counts.json","w"), indent=1)
print("\nsaqlandi: natijalar_ext/")

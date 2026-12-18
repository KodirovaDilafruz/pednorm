# -*- coding: utf-8 -*-
"""Birlashtirilgan namunada takroriy stratifikatsiyalangan 5-karrali CV.

The LMS reference is refitted in EVERY fold, on the y=0 part of the training split only."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import json, os, numpy as np, pandas as pd
import run_experiment as R
from ext_validate import load_cycle, L_MAP
from pednorm import PedNormTransformer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
import warnings; warnings.filterwarnings("ignore")

N_REPEATS, N_SPLITS = 10, 5
dev = R.prepare(R.load_nhanes(str(DATA_DIR / "cycle_2017_2020"))); dev["cycle"] = "2017-2020"
ext = R.prepare(load_cycle(str(DATA_DIR / "cycle_2021_2023"), L_MAP));  ext["cycle"] = "2021-2023"
d = pd.concat([dev, ext], ignore_index=True)
print(f"\nbirlashtirilgan namuna: {len(d)} nafar, musbat {int(d.y.sum())} ({d.y.mean()*100:.1f}%)")
print(f"  2017-2020: {len(dev)} ({int(dev.y.sum())} musbat) | 2021-2023: {len(ext)} ({int(ext.y.sum())} musbat)")

def models():
    return {"XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                eval_metric="logloss", random_state=R.SEED, n_jobs=4),
            "Logistik regressiya": make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(max_iter=4000, C=1.0))}

y_all = d["y"].to_numpy()
oof = {f"{v} | {m}": np.full((N_REPEATS, len(d)), np.nan)
       for v in ("A", "B") for m in ("XGBoost", "Logistik regressiya")}
cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=R.SEED)
for f, (itr, ite) in enumerate(cv.split(d, y_all)):
    rep = f // N_SPLITS
    tr, te = d.iloc[itr], d.iloc[ite]
    tf = PedNormTransformer(analytes=R.ANALYTES); tf.fit(tr[tr["y"] == 0])
    X = {"A": (tf.transform_raw(tr), tf.transform_raw(te)),
         "B": (tf.transform(tr),     tf.transform(te))}
    for v in ("A", "B"):
        Xtr, Xte = X[v]
        Xtr = Xtr.replace([np.inf,-np.inf], np.nan); Xte = Xte.replace([np.inf,-np.inf], np.nan)
        for mn, mdl in models().items():
            cal = CalibratedClassifierCV(mdl, method="isotonic", cv=5)
            cal.fit(Xtr, tr["y"]); oof[f"{v} | {mn}"][rep, ite] = cal.predict_proba(Xte)[:, 1]
    if (f + 1) % N_SPLITS == 0: print(f"  takror {rep+1}/{N_REPEATS} tugadi")

def per_repeat_auc(k): return np.array([roc_auc_score(y_all, oof[k][r]) for r in range(N_REPEATS)])
rows, deltas = [], {}
for mn in ("XGBoost", "Logistik regressiya"):
    for v in ("A", "B"):
        a = per_repeat_auc(f"{v} | {mn}")
        p = np.nanmean(oof[f"{v} | {mn}"], axis=0)
        rows.append({"Variant": "A — xom" if v=="A" else "B — PedNorm", "Algoritm": mn,
                     "AUC": round(float(a.mean()),4), "AUC_sd": round(float(a.std(ddof=1)),4),
                     "Brier": round(float(brier_score_loss(y_all, p)),4)})
    da = per_repeat_auc(f"B | {mn}") - per_repeat_auc(f"A | {mn}")
    lo, hi = np.percentile(da, [2.5, 97.5])
    deltas[mn] = dict(delta=round(float(da.mean()),4), lo=round(float(lo),4),
                      hi=round(float(hi),4), pos=int((da>0).sum()), n=N_REPEATS)

tab = pd.DataFrame(rows)
print("\n" + "="*76); print(f"BIRLASHTIRILGAN CV ({N_SPLITS}-karra x {N_REPEATS} takror, n={len(d)})"); print("="*76)
print(tab.to_string(index=False))
print("\nTakrorlar bo'yicha dAUC (B - A):")
for mn, v in deltas.items():
    print(f"  {mn:22s} {v['delta']:+.4f}  95% oraliq [{v['lo']:+.4f}, {v['hi']:+.4f}]  "
          f"ijobiy: {v['pos']}/{v['n']} takrorda")

# juftlashtirilgan bootstrap (takrorlar bo'ylab o'rtachalangan OOF)
rng = np.random.default_rng(R.SEED); B = 4000
ip, ineg = np.where(y_all==1)[0], np.where(y_all==0)[0]
boot = {}
print("\nJuftlashtirilgan bootstrap (barcha ishtirokchilar ustida):")
for mn in ("Logistik regressiya", "XGBoost"):
    pa, pb = np.nanmean(oof[f"A | {mn}"],axis=0), np.nanmean(oof[f"B | {mn}"],axis=0)
    obs = roc_auc_score(y_all, pb) - roc_auc_score(y_all, pa); dd = np.empty(B)
    for i in range(B):
        s = np.concatenate([rng.choice(ip,len(ip),True), rng.choice(ineg,len(ineg),True)])
        dd[i] = roc_auc_score(y_all[s], pb[s]) - roc_auc_score(y_all[s], pa[s])
    lo, hi = np.percentile(dd,[2.5,97.5]); pv = max(2*min((dd<=0).mean(),(dd>=0).mean()), 1/B)
    boot[mn] = dict(delta=round(float(obs),4), lo=round(float(lo),4), hi=round(float(hi),4), pval=round(float(pv),4))
    print(f"  {mn:22s} dAUC = {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p = {pv:.4f}")

os.makedirs("natijalar_pool", exist_ok=True)
tab.to_csv("natijalar_pool/pooled_cv.csv", index=False)
json.dump({"per_repeat":deltas,"bootstrap":boot,"n":int(len(d)),"pos":int(y_all.sum()),
           "n_dev":int(len(dev)),"n_ext":int(len(ext))}, open("natijalar_pool/pooled_delta.json","w"), indent=1)
np.save("natijalar_pool/oof.npy", {k: np.nanmean(v,axis=0) for k,v in oof.items()}, allow_pickle=True)
d[["age","sex","y","cycle"]].to_csv("natijalar_pool/pooled_meta.csv", index=False)
print("\nsaqlandi: natijalar_pool/")

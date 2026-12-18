# -*- coding: utf-8 -*-
"""
PedNorm ablation experiment.

One question: does an age- and sex-conditional normalization layer (L1+L2)
improve predictive performance?

Design: same data, same algorithm, same partition and seed -- only the
feature matrix is exchanged.
    Variant A   raw values + APRI/FIB-4 on the adult threshold
    Variant B   LMS z-scores + age-referenced APRI*/FIB-4*

Usage:
    python run_experiment.py --data <dir>       # NHANES .XPT files
    python run_experiment.py --csv <file.csv>   # a prepared table
    python run_experiment.py --smoke            # smoke-test the pipeline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
from pednorm import PedNormTransformer  # noqa: E402

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss

ANALYTES = ["ALT", "AST", "PLT", "BIL", "ALB", "GGT"]
SEED = 20261128


# ───────────────────────── ma'lumot ─────────────────────────
NHANES_MAP = {
    "P_DEMO":   {"SEQN": "SEQN", "RIDAGEYR": "age", "RIAGENDR": "sex"},
    "P_BIOPRO": {"SEQN": "SEQN", "LBXSATSI": "ALT", "LBXSASSI": "AST",
                 "LBXSTB": "BIL", "LBXSAL": "ALB", "LBXSGTSI": "GGT"},
    "P_CBC":    {"SEQN": "SEQN", "LBXPLTSI": "PLT"},
    "P_LUX":    {"SEQN": "SEQN", "LUXSMED": "LSM", "LUXCAPM": "CAP"},
    "P_BMX":    {"SEQN": "SEQN", "BMXBMI": "BMI"},
}


def load_nhanes(folder: str) -> pd.DataFrame:
    frames = {}
    for stem, cols in NHANES_MAP.items():
        path = None
        for cand in (f"{stem}.XPT", f"{stem}.xpt", f"{stem.lower()}.xpt"):
            p = os.path.join(folder, cand)
            if os.path.exists(p):
                path = p
                break
        if path is None:
            raise FileNotFoundError(f"{stem}.XPT not found: {folder}")
        df = pd.read_sas(path, format="xport")
        keep = {k: v for k, v in cols.items() if k in df.columns}
        missing = set(cols) - set(keep)
        if missing:
            print(f"  warning: columns absent from {stem}: {sorted(missing)}")
        frames[stem] = df[list(keep)].rename(columns=keep)
        print(f"  {stem:9s} {len(df):6d} rows, {len(keep)} columns")
    out = frames["P_DEMO"]
    for stem in ("P_BIOPRO", "P_CBC", "P_LUX", "P_BMX"):
        out = out.merge(frames[stem], on="SEQN", how="left")
    return out


def prepare(df: pd.DataFrame, age_lo: float = 12, age_hi: float = 19,
            lsm_cut: float = 7.0) -> pd.DataFrame:
    d = df[(df["age"] >= age_lo) & (df["age"] <= age_hi)].copy()
    d["sex"] = pd.to_numeric(d["sex"], errors="coerce")
    d = d[d["sex"].isin([1, 2])]
    d = d.dropna(subset=["LSM"])
    d["y"] = (d["LSM"] >= lsm_cut).astype(int)
    for a in ANALYTES:
        if a not in d.columns:
            d[a] = np.nan
    return d.reset_index(drop=True)


# ───────────────────────── baholash ─────────────────────────
def boot_auc(y, p, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    out = []
    idx = np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        out.append(roc_auc_score(y[s], p[s]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(np.mean(out)), float(lo), float(hi)


def calibration_fit(y, p):
    """Calibration intercept and slope on the logit scale."""
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    sl = LogisticRegression(penalty=None, max_iter=2000)
    sl.fit(lp.reshape(-1, 1), y)
    slope = float(sl.coef_[0][0])
    it = LogisticRegression(penalty=None, max_iter=2000, fit_intercept=True)
    it.fit(np.zeros((len(y), 1)), y)
    inter = float(np.mean(y) - np.mean(p))
    return inter, slope


def net_benefit(y, p, thresholds):
    y = np.asarray(y)
    p = np.asarray(p)
    n = len(y)
    nb, nb_all = [], []
    for t in thresholds:
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        nb.append(tp / n - (fp / n) * (t / (1 - t)))
        tp_a, fp_a = int(np.sum(y == 1)), int(np.sum(y == 0))
        nb_all.append(tp_a / n - (fp_a / n) * (t / (1 - t)))
    return np.array(nb), np.array(nb_all)


def fit_eval(Xtr, ytr, Xte, yte, label, seed=SEED):
    from xgboost import XGBClassifier
    res = {}
    imp = SimpleImputer(strategy="median")
    Xtr_i = imp.fit_transform(Xtr)
    Xte_i = imp.transform(Xte)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            eval_metric="logloss", random_state=seed),
        "Logistik regressiya": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=4000)),
    }
    for name, mdl in models.items():
        cal = CalibratedClassifierCV(mdl, method="isotonic", cv=5)
        cal.fit(Xtr_i, ytr)
        p = cal.predict_proba(Xte_i)[:, 1]
        auc, lo, hi = boot_auc(yte, p)
        inter, slope = calibration_fit(yte, p)
        ths = np.linspace(0.05, 0.50, 46)
        nb, nb_all = net_benefit(yte, p, ths)
        res[name] = {
            "variant": label,
            "AUC": round(auc, 4), "AUC_lo": round(lo, 4), "AUC_hi": round(hi, 4),
            "Brier": round(float(brier_score_loss(yte, p)), 4),
            "calib_intercept": round(inter, 4),
            "calib_slope": round(slope, 4),
            "max_net_benefit": round(float(np.max(nb)), 4),
            "net_benefit_gain_vs_treat_all": round(float(np.max(nb - nb_all)), 4),
            "n_train": int(len(ytr)), "n_test": int(len(yte)),
            "prevalence_test": round(float(np.mean(yte)), 4),
        }
        res[name]["_p"] = p.tolist()
        res[name]["_nb"] = nb.tolist()
        res[name]["_nb_all"] = nb_all.tolist()
        res[name]["_ths"] = ths.tolist()
    return res


# ───────────────────────── asosiy oqim ─────────────────────────
def run(d: pd.DataFrame, outdir: str):
    print(f"\nnamuna: {len(d)} nafar, musbat {int(d['y'].sum())} "
          f"({d['y'].mean() * 100:.1f}%)")
    if d["y"].nunique() < 2 or len(d) < 120:
        print("!! namuna yetarli emas, tajriba to'xtatildi")
        return None

    tr, te = train_test_split(d, test_size=0.3, random_state=SEED,
                              stratify=d["y"])
    print(f"o'qitish {len(tr)} | sinov {len(te)}")

    # LMS reference fitted ONLY on disease-free training participants
    ref_pool = tr[tr["y"] == 0]
    print(f"LMS reference sample: {len(ref_pool)} (training split only, y=0)")

    tf = PedNormTransformer(analytes=ANALYTES)
    tf.fit(ref_pool)
    print("\nLMS parametrlari:")
    print(tf.ref.summary().to_string(index=False))

    Xtr_raw, Xte_raw = tf.transform_raw(tr), tf.transform_raw(te)
    Xtr_pn, Xte_pn = tf.transform(tr), tf.transform(te)

    out = {}
    out.update({f"A | {k}": v for k, v in
                fit_eval(Xtr_raw, tr["y"], Xte_raw, te["y"], "A xom").items()})
    out.update({f"B | {k}": v for k, v in
                fit_eval(Xtr_pn, tr["y"], Xte_pn, te["y"], "B PedNorm").items()})

    tab = pd.DataFrame({k: {kk: vv for kk, vv in v.items()
                            if not kk.startswith("_")}
                        for k, v in out.items()}).T
    os.makedirs(outdir, exist_ok=True)
    tab.to_csv(os.path.join(outdir, "ablation_results.csv"))
    with open(os.path.join(outdir, "ablation_full.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n" + "=" * 70)
    print("ABLATSIYA NATIJALARI")
    print("=" * 70)
    print(tab[["AUC", "AUC_lo", "AUC_hi", "Brier", "calib_slope",
               "max_net_benefit"]].to_string())
    print(f"\nsaqlandi: {outdir}")
    return out


def smoke():
    """Synthetic fixture for smoke-testing the pipeline. NOT A SCIENTIFIC RESULT.

    Generates structured data so the code path can be exercised without the
    NHANES files. Nothing produced here appears in the paper.
    """
    rng = np.random.default_rng(SEED)
    n = 900
    age = rng.uniform(12, 19, n)
    sex = rng.integers(1, 3, n)
    # age- and sex-dependent reference means, as in real paediatric labs
    ast_m = 30 - 0.9 * (age - 12) + 2.5 * (sex == 1)
    alt_m = 20 - 0.4 * (age - 12) + 4.0 * (sex == 1)
    plt_m = 300 - 4.0 * (age - 12)
    d = pd.DataFrame({
        "age": age, "sex": sex,
        "AST": np.clip(rng.lognormal(np.log(ast_m), 0.28), 5, None),
        "ALT": np.clip(rng.lognormal(np.log(alt_m), 0.35), 5, None),
        "PLT": np.clip(rng.normal(plt_m, 55), 60, None),
        "BIL": np.clip(rng.lognormal(np.log(0.6), 0.4), 0.1, None),
        "ALB": np.clip(rng.normal(4.3, 0.3), 2.5, None),
        "GGT": np.clip(rng.lognormal(np.log(15), 0.4), 5, None),
    })
    # target depends on the AGE-RELATIVE deviation, not the raw value,
    # plus substantial noise and two predictors not in the index
    rel = (np.log(d["AST"]) - np.log(ast_m)) / 0.28
    lin = 0.9 * rel - 0.6 * (d["PLT"] - plt_m) / 55 + 0.4 * (d["GGT"] - 15) / 6
    pr = 1 / (1 + np.exp(-(lin - 1.2 + rng.normal(0, 1.1, n))))
    d["y"] = (rng.random(n) < pr).astype(int)
    d["LSM"] = np.nan
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="directory holding the NHANES .XPT files")
    ap.add_argument("--csv", help="tayyor jadval (age, sex, ALT, AST, PLT, ..., y)")
    ap.add_argument("--smoke", action="store_true", help="quvurni tekshirish")
    ap.add_argument("--out", default="natijalar")
    ap.add_argument("--lsm-cut", type=float, default=7.0)
    a = ap.parse_args()

    if a.smoke:
        print("SMOKE TEST — quvurni tekshirish, ilmiy natija emas")
        run(smoke(), a.out)
    elif a.csv:
        run(prepare(pd.read_csv(a.csv), lsm_cut=a.lsm_cut), a.out)
    elif a.data:
        print("Reading NHANES files...")
        run(prepare(load_nhanes(a.data), lsm_cut=a.lsm_cut), a.out)
    else:
        ap.error("--data, --csv yoki --smoke dan birini ko'rsating")

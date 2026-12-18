# -*- coding: utf-8 -*-
"""Normalization strategies compared: five variants x two learners x two tasks.

Pooled sample, 5-fold CV with repeats; the LMS reference is refitted inside every fold."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import json, os, numpy as np, pandas as pd
import run_experiment as R
L_MAP = {"DEMO_L": R.NHANES_MAP["P_DEMO"], "BIOPRO_L": R.NHANES_MAP["P_BIOPRO"],
         "CBC_L": R.NHANES_MAP["P_CBC"], "LUX_L": R.NHANES_MAP["P_LUX"],
         "BMX_L": R.NHANES_MAP["P_BMX"]}
def load_cycle(folder, mapping):
    import os as _os
    out = None
    for stem, cols in mapping.items():
        df = pd.read_sas(_os.path.join(folder, f"{stem}.XPT"), format="xport")
        keep = {k: v for k, v in cols.items() if k in df.columns}
        df = df[list(keep)].rename(columns=keep)
        out = df if out is None else out.merge(df, on="SEQN", how="outer")
    return out
from pednorm import PedNormTransformer, apri_star, fib4_star
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
import warnings; warnings.filterwarnings("ignore")

AN = R.ANALYTES; SEED = R.SEED; N_SPLITS, N_REPEATS = 5, 3
TASK_ARG = sys.argv[1] if len(sys.argv) > 1 else "all"

def build_pool():
    dev = R.load_nhanes(str(DATA_DIR / "cycle_2017_2020"))
    ext = load_cycle(str(DATA_DIR / "cycle_2021_2023"), L_MAP)
    d = pd.concat([dev, ext], ignore_index=True)
    d = d[(d["age"] >= 12) & (d["age"] <= 19)].copy()
    d["sex"] = pd.to_numeric(d["sex"], errors="coerce")
    d = d[d["sex"].isin([1, 2])]
    for a in AN:
        if a not in d.columns: d[a] = np.nan
    return d.reset_index(drop=True)

d = build_pool()
TASKS = {"LSM>=7.0 kPa (fibroz)": ("LSM", 7.0), "CAP>=248 dB/m (steatoz)": ("CAP", 248.0)}

# -- normalization strategies --
def feat_raw(tr, te):
    f = lambda x: pd.DataFrame({**{a: x[a].to_numpy() for a in AN},
        "age": x["age"].to_numpy(), "sex": x["sex"].to_numpy(),
        "APRI": apri_star(x["AST"].to_numpy(), x["PLT"].to_numpy(), 40.0),
        "FIB4": fib4_star(x["age"].to_numpy(), x["AST"].to_numpy(),
                          x["ALT"].to_numpy(), x["PLT"].to_numpy()),
        "AST_ALT": x["AST"].to_numpy()/np.maximum(x["ALT"].to_numpy(),1e-9)})
    return f(tr), f(te)

def feat_global_z(tr, te):
    A, B = feat_raw(tr, te); cols = AN
    mu, sd = A[cols].mean(), A[cols].std(ddof=0).replace(0, 1)
    for X in (A, B): X[cols] = (X[cols] - mu) / sd
    return A, B

def feat_quantile(tr, te):
    A, B = feat_raw(tr, te); cols = AN
    qt = QuantileTransformer(output_distribution="normal",
                             n_quantiles=min(1000, len(A)), random_state=SEED).fit(A[cols])
    A[cols] = qt.transform(A[cols]); B[cols] = qt.transform(B[cols])
    return A, B

def feat_binned_z(tr, te, healthy):
    """z-scoring within two-year age bins by sex: the crude alternative to a smooth LMS fit."""
    A, B = feat_raw(tr, te)
    ref = healthy.copy()
    ref["bin"] = ((ref["age"] - 12) // 2).astype(int).clip(0, 3)
    st = ref.groupby(["bin","sex"])[AN].agg(["mean","std"])
    gm, gs = ref[AN].mean(), ref[AN].std(ddof=0).replace(0,1)
    def apply(X, src):
        b = ((src["age"].to_numpy() - 12)//2).astype(int).clip(0,3)
        sx = src["sex"].to_numpy()
        for a in AN:
            m = np.array([st[(a,"mean")].get((bb,ss), gm[a]) for bb,ss in zip(b,sx)])
            s = np.array([st[(a,"std")].get((bb,ss), gs[a]) for bb,ss in zip(b,sx)])
            s = np.where((~np.isfinite(s))|(s<=0), gs[a], s)
            X[a] = (src[a].to_numpy() - m)/s
        # ULN ni guruh o'rtachasi + 1.96 SD dan olamiz
        m = np.array([st[("AST","mean")].get((bb,ss), gm["AST"]) for bb,ss in zip(b,sx)])
        s = np.array([st[("AST","std")].get((bb,ss), gs["AST"]) for bb,ss in zip(b,sx)])
        s = np.where((~np.isfinite(s))|(s<=0), gs["AST"], s)
        X["APRI"] = apri_star(src["AST"].to_numpy(), src["PLT"].to_numpy(), np.maximum(m+1.96*s,1e-6))
        X["AST_ALT"] = X["AST"] - X["ALT"]
        return X
    return apply(A, tr), apply(B, te)

def feat_pednorm(tr, te, healthy):
    tf = PedNormTransformer(analytes=AN); tf.fit(healthy)
    return tf.transform(tr), tf.transform(te)

METHODS = ["N1 xom qiymatlar", "N2 global z-baho", "N3 kvantil almashtirish",
           "N4 yosh guruhi z-bahosi", "N5 PedNorm (LMS)"]

def models():
    return {"XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                eval_metric="logloss", random_state=SEED, n_jobs=1),
            "Logistik regressiya": make_pipeline(SimpleImputer(strategy="median"),
                StandardScaler(), LogisticRegression(max_iter=4000, C=1.0))}

ALL = {}
for tname, (col, cut) in TASKS.items():
    if TASK_ARG != "all" and TASK_ARG not in col: continue
    dd = d.dropna(subset=[col]).copy()
    dd["y"] = (dd[col] >= cut).astype(int)
    y = dd["y"].to_numpy()
    print(f"\n### {tname}: n={len(dd)}, musbat={int(y.sum())} ({y.mean()*100:.1f}%)", flush=True)
    oof = {f"{m} | {a}": np.full((N_REPEATS, len(dd)), np.nan)
           for m in METHODS for a in ("XGBoost","Logistik regressiya")}
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    for f,(itr,ite) in enumerate(cv.split(dd,y)):
        rep=f//N_SPLITS; tr,te=dd.iloc[itr],dd.iloc[ite]; hea=tr[tr["y"]==0]
        FS={"N1 xom qiymatlar":feat_raw(tr,te),"N2 global z-baho":feat_global_z(tr,te),
            "N3 kvantil almashtirish":feat_quantile(tr,te),
            "N4 yosh guruhi z-bahosi":feat_binned_z(tr,te,hea),
            "N5 PedNorm (LMS)":feat_pednorm(tr,te,hea)}
        for mname,(Xtr,Xte) in FS.items():
            Xtr=Xtr.replace([np.inf,-np.inf],np.nan); Xte=Xte.replace([np.inf,-np.inf],np.nan)
            for an,mdl in models().items():
                cal=CalibratedClassifierCV(mdl,method="isotonic",cv=5); cal.fit(Xtr,tr["y"])
                oof[f"{mname} | {an}"][rep,ite]=cal.predict_proba(Xte)[:,1]
        if (f+1)%N_SPLITS==0: print(f"   takror {rep+1}/{N_REPEATS}", flush=True)
    rows=[]
    for mname in METHODS:
        for an in ("Logistik regressiya","XGBoost"):
            k=f"{mname} | {an}"
            aucs=np.array([roc_auc_score(y,oof[k][r]) for r in range(N_REPEATS)])
            p=np.nanmean(oof[k],axis=0)
            rows.append({"Usul":mname,"Algoritm":an,"AUC":round(float(aucs.mean()),4),
                         "SD":round(float(aucs.std(ddof=1)),4),
                         "Brier":round(float(brier_score_loss(y,p)),4)})
    t=pd.DataFrame(rows); print(t.pivot(index="Usul",columns="Algoritm",values="AUC").to_string(), flush=True)
    # N5 against each alternative, paired bootstrap, for BOTH learners
    rng=np.random.default_rng(SEED); Bn=2000
    ip,ineg=np.where(y==1)[0],np.where(y==0)[0]; comp={}
    for an in ("Logistik regressiya","XGBoost"):
        print(f"  N5 (PedNorm) ni muqobillar bilan taqqoslash — {an}:", flush=True)
        pb=np.nanmean(oof[f"N5 PedNorm (LMS) | {an}"],axis=0); comp[an]={}
        for mname in METHODS[:-1]:
            pa=np.nanmean(oof[f"{mname} | {an}"],axis=0)
            obs=roc_auc_score(y,pb)-roc_auc_score(y,pa); ddv=np.empty(Bn)
            for i in range(Bn):
                s_=np.concatenate([rng.choice(ip,len(ip),True),rng.choice(ineg,len(ineg),True)])
                ddv[i]=roc_auc_score(y[s_],pb[s_])-roc_auc_score(y[s_],pa[s_])
            lo,hi=np.percentile(ddv,[2.5,97.5]); pv=max(2*min((ddv<=0).mean(),(ddv>=0).mean()),1/Bn)
            comp[an][mname]=dict(delta=round(float(obs),4),lo=round(float(lo),4),
                                 hi=round(float(hi),4),pval=round(float(pv),4))
            print(f"    N5 - {mname:26s} {obs:+.4f} [{lo:+.4f},{hi:+.4f}] p={pv:.4f}", flush=True)
    np.save(f"natijalar_base/oof_{TASK_ARG}.npy",
            {k:np.nanmean(v,axis=0) for k,v in oof.items()}, allow_pickle=True)
    np.save(f"natijalar_base/y_{TASK_ARG}.npy", y)
    ALL[tname]={"n":int(len(dd)),"pos":int(y.sum()),"table":rows,"vs_N5":comp}

os.makedirs("natijalar_base",exist_ok=True)
json.dump(ALL,open(f"natijalar_base/baselines_{TASK_ARG}.json","w"),indent=1,ensure_ascii=False)
print(f"\nsaqlandi: natijalar_base/baselines_{TASK_ARG}.json")

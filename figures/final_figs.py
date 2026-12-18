# -*- coding: utf-8 -*-

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys; sys.path.insert(0, str(ROOT))
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, json
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve
OUT=str(OUT_DIR)
BLUE,ORANGE="#2a78d6","#eb6834"; INK2="#52514e"; SURF="#ffffff"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "savefig.facecolor":SURF,"figure.facecolor":SURF})
def clean(ax):
    ax.grid(True,color="#d9d9d6",lw=.8); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)

ext=json.load(open("natijalar_ext/external_full.json"))
Pe={k:np.asarray(v["_p"]) for k,v in ext.items()}
import run_experiment as R
from ext_validate import load_cycle, L_MAP
ye=R.prepare(load_cycle(str(DATA_DIR / "cycle_2021_2023"),L_MAP))["y"].to_numpy()

oof=np.load("natijalar_pool/oof.npy",allow_pickle=True).item()
meta=pd.read_csv("natijalar_pool/pooled_meta.csv"); yp=meta["y"].to_numpy()

fig,axes=plt.subplots(1,3,figsize=(12.6,3.8))
ax=axes[0]
for k,lab,c,ls in [("A | Logistik regressiya","A — xom",ORANGE,"--"),
                   ("B | Logistik regressiya","B — PedNorm",BLUE,"-")]:
    f,t,_=roc_curve(ye,Pe[k]); ax.plot(f,t,ls,lw=2,color=c,
        label=f"{lab}  AUC = {roc_auc_score(ye,Pe[k]):.3f}")
ax.plot([0,1],[0,1],":",lw=1,color=INK2); clean(ax)
ax.set_xlabel("1 − o‘ziga xoslik"); ax.set_ylabel("Sezgirlik")
ax.legend(frameon=False,fontsize=7.8,loc="lower right")
ax.set_title("a) Tashqi validatsiya, 2021–2023 (n = 1085)",fontsize=9,loc="left")

ax=axes[1]
for k,lab,c,ls in [("A | Logistik regressiya","A — xom",ORANGE,"--"),
                   ("B | Logistik regressiya","B — PedNorm",BLUE,"-")]:
    f,t,_=roc_curve(yp,oof[k]); ax.plot(f,t,ls,lw=2,color=c,
        label=f"{lab}  AUC = {roc_auc_score(yp,oof[k]):.3f}")
ax.plot([0,1],[0,1],":",lw=1,color=INK2); clean(ax)
ax.set_xlabel("1 − o‘ziga xoslik"); ax.set_ylabel("Sezgirlik")
ax.legend(frameon=False,fontsize=7.8,loc="lower right")
ax.set_title(f"b) Birlashtirilgan CV (n = {len(yp)})",fontsize=9,loc="left")

ax=axes[2]
for k,lab,c,m in [("A | Logistik regressiya","A — xom",ORANGE,"s"),
                  ("B | Logistik regressiya","B — PedNorm",BLUE,"o")]:
    pt,pp=calibration_curve(yp,oof[k],n_bins=6,strategy="quantile")
    ax.plot(pp,pt,m+"-",lw=1.6,ms=5,color=c,label=lab)
mx=0.30; ax.plot([0,mx],[0,mx],":",lw=1,color=INK2,label="ideal kalibrlash")
clean(ax); ax.set_xlabel("Bashorat qilingan ehtimollik"); ax.set_ylabel("Kuzatilgan ulush")
ax.legend(frameon=False,fontsize=7.6,loc="upper left")
ax.set_title("c) Kalibrlash, birlashtirilgan CV",fontsize=9,loc="left")
plt.tight_layout(); plt.savefig(f"{OUT}/pn_4rasm.png",dpi=400,bbox_inches="tight",facecolor=SURF)
print("4-rasm OK")

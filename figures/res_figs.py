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
import run_experiment as R
from pednorm import PedNormTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve

OUT=str(OUT_DIR)
BLUE,ORANGE="#2a78d6","#eb6834"; INK,INK2="#0b0b0b","#52514e"; SURF="#ffffff"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "savefig.facecolor":SURF,"figure.facecolor":SURF})
def clean(ax):
    ax.grid(True,color="#d9d9d6",lw=.8); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)

d=R.prepare(R.load_nhanes(str(DATA_DIR / "cycle_2017_2020")))
tr,te=train_test_split(d,test_size=0.3,random_state=R.SEED,stratify=d["y"])
tf=PedNormTransformer(analytes=R.ANALYTES); tf.fit(tr[tr["y"]==0])
y=te["y"].to_numpy()
full=json.load(open("natijalar/ablation_full.json"))
P={k:np.asarray(v["_p"]) for k,v in full.items()}

# ── 2-rasm (REAL): fitted ULN_AST vs fixed 40 ──
fig,ax=plt.subplots(figsize=(6.3,3.5))
a=np.linspace(12,19,120)
for sex,lab,c,ls in ((1,"o‘g‘il bolalar",BLUE,"-"),(2,"qizlar","#7fb2ea","-")):
    u=tf.ref.uln("AST",a,np.full(len(a),sex))
    m=tf.ref.uln("AST",a,np.full(len(a),sex),z=0.0)
    ax.plot(a,u,ls,lw=2.2,color=c,label=f"ULN_AST, {lab} (z = 1,96)")
    ax.plot(a,m,"-",lw=1.1,color=c,alpha=.45)
ax.axhline(40,ls="--",lw=2.0,color=ORANGE,label="fixed adult ULN = 40 U/L")
ub=tf.ref.uln("AST",a,np.ones(len(a)))
ax.fill_between(a,ub,40,color=ORANGE,alpha=.10)
ax.annotate("qat’iy chegara haqiqiy ULN dan\n7–54% yuqori — patologiya o‘tkazib yuboriladi",
            (15.5,40),xytext=(0,-54),textcoords="offset points",ha="center",
            fontsize=7.6,color=ORANGE,
            arrowprops=dict(arrowstyle="->",lw=.9,color=ORANGE))
ax.text(12.15,21,"ingichka chiziqlar — mediana M(yosh)",fontsize=7.2,color=INK2)
ax.set_xlabel("Yosh, yil"); ax.set_ylabel("AST, U/L"); ax.set_xlim(12,19); ax.set_ylim(14,45)
clean(ax); ax.legend(frameon=False,fontsize=7.6,loc="lower right")
ax.set_title("Age-referenced ULN estimated on the NHANES sample vs the fixed adult threshold",
             fontsize=9.2,loc="left",pad=8)
plt.tight_layout(); plt.savefig(f"{OUT}/pn_2rasm.png",dpi=400,bbox_inches="tight",facecolor=SURF); plt.close()
print("2-rasm (real) OK")

# ── 3-rasm: ROC | kalibrlash | qaror egri chizig'i ──
fig,axes=plt.subplots(1,3,figsize=(12.6,3.8))
pairs=[("A | Logistik regressiya","A — xom belgilar",ORANGE,"--"),
       ("B | Logistik regressiya","B — PedNorm",BLUE,"-")]
ax=axes[0]
for k,lab,c,ls in pairs:
    fpr,tpr,_=roc_curve(y,P[k]); ax.plot(fpr,tpr,ls,lw=2,color=c,
        label=f"{lab}  AUC = {roc_auc_score(y,P[k]):.3f}")
ax.plot([0,1],[0,1],":",lw=1,color=INK2); clean(ax)
ax.set_xlabel("1 − o‘ziga xoslik"); ax.set_ylabel("Sezgirlik")
ax.legend(frameon=False,fontsize=7.8,loc="lower right")
ax.set_title("a) ROC egri chizig‘i (logistik regressiya)",fontsize=9,loc="left")

ax=axes[1]
for k,lab,c,m in [("A | XGBoost","A — xom, XGBoost",ORANGE,"s"),
                  ("B | XGBoost","B — PedNorm, XGBoost",BLUE,"o")]:
    pt,pp=calibration_curve(y,P[k],n_bins=5,strategy="quantile")
    sl=full[k]["calib_slope"]
    ax.plot(pp,pt,m+"-",lw=1.6,ms=5,color=c,label=f"{lab}  qiyalik = {sl:.3f}")
ax.plot([0,.35],[0,.35],":",lw=1,color=INK2,label="ideal kalibrlash")
clean(ax); ax.set_xlabel("Bashorat qilingan ehtimollik"); ax.set_ylabel("Kuzatilgan ulush")
ax.legend(frameon=False,fontsize=7.6,loc="upper left")
ax.set_title("b) Kalibrlash egri chizig‘i",fontsize=9,loc="left")

ax=axes[2]
th=np.asarray(full["B | XGBoost"]["_ths"])
ax.plot(th,full["B | XGBoost"]["_nb_all"],":",lw=1.3,color=INK2,label="hammani yo‘naltirish")
ax.axhline(0,lw=1.3,color=INK2,alpha=.6)
for k,lab,c,ls in [("A | XGBoost","A — xom",ORANGE,"--"),("B | XGBoost","B — PedNorm",BLUE,"-")]:
    ax.plot(th,full[k]["_nb"],ls,lw=2,color=c,label=lab)
clean(ax); ax.set_xlabel("Qaror chegarasi t"); ax.set_ylabel("Sof foyda NB(t)")
ax.set_ylim(-0.02,0.09); ax.legend(frameon=False,fontsize=7.6)
ax.set_title("c) Qaror egri chizig‘i tahlili",fontsize=9,loc="left")
plt.tight_layout(); plt.savefig(f"{OUT}/pn_3rasm.png",dpi=400,bbox_inches="tight",facecolor=SURF); plt.close()
print("3-rasm OK")

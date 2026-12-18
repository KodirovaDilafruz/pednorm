# -*- coding: utf-8 -*-

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys; sys.path.insert(0, str(ROOT))
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, json
OUT=str(OUT_DIR)
BLUE,ORANGE="#2a78d6","#eb6834"; INK,INK2="#0b0b0b","#52514e"; SURF="#ffffff"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "savefig.facecolor":SURF,"figure.facecolor":SURF})
L=json.load(open("natijalar_base/baselines_LSM.json"))
C=json.load(open("natijalar_base/baselines_CAP.json"))
tasks=[(list(L.values())[0],"Task 1 — fibrosis (LSM ≥ 7.0 kPa)\n219 positives"),
       (list(C.values())[0],"Task 2 — steatosis (CAP ≥ 248 dB/m)\n770 positives")]
SHORT={"N1 xom qiymatlar":"N1 raw","N2 global z-baho":"N2 global z",
       "N3 kvantil almashtirish":"N3 quantile","N4 yosh guruhi z-bahosi":"N4 age-binned z",
       "N5 PedNorm (LMS)":"N5 PedNorm"}
order=list(SHORT)
fig,axes=plt.subplots(1,2,figsize=(11.6,4.2))
for ax,(T,title) in zip(axes,tasks):
    rows={(r["Usul"],r["Algoritm"]):r["AUC"] for r in T["table"]}
    x=np.arange(len(order)); w=0.37
    lr=[rows[(m,"Logistik regressiya")] for m in order]
    xg=[rows[(m,"XGBoost")] for m in order]
    ax.bar(x-w/2,lr,w,color=BLUE,label="Logistic regression",zorder=3)
    ax.bar(x+w/2,xg,w,color=ORANGE,label="Gradient boosting",zorder=3)
    for xi,v in zip(x-w/2,lr): ax.text(xi,v+0.0012,f"{v:.3f}",ha="center",fontsize=6.9,color=INK)
    for xi,v in zip(x+w/2,xg): ax.text(xi,v+0.0012,f"{v:.3f}",ha="center",fontsize=6.9,color=INK)
    lo=min(lr+xg); hi=max(lr+xg); pad=(hi-lo)*0.65+0.004
    ax.set_ylim(lo-pad*0.6,hi+pad)
    ax.axhline(rows[("N1 xom qiymatlar","Logistik regressiya")],ls=":",lw=1.1,color=INK2,zorder=2)
    # significance stars, logistic regression
    for i,m in enumerate(order[:-1]):
        p=T["vs_N5"]["Logistik regressiya"][m]["pval"]
        if p<0.05: ax.text(x[-1]-w/2,hi+pad*0.55,"",ha="center")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in order],fontsize=7.8,rotation=14)
    ax.set_ylabel("AUC (mean of 3 repeats, 5-fold CV)")
    ax.grid(True,axis="y",color="#d9d9d6",lw=.8,zorder=0); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.set_title(title,fontsize=9.2,loc="left",pad=8)
axes[0].legend(frameon=False,fontsize=8,loc="upper left")
axes[1].annotate("dotted line = raw-feature baseline (N1)",(0,0),xytext=(0,-54),
                 textcoords="offset points",xycoords="axes fraction",fontsize=7.2,color=INK2)
plt.tight_layout(rect=[0,0.05,1,1])
plt.savefig(f"{OUT}/pn_5rasm.png",dpi=400,bbox_inches="tight",facecolor=SURF)
print("5-rasm OK")

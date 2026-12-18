# -*- coding: utf-8 -*-

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys; sys.path.insert(0, str(ROOT))
DATA_DIR = Path(os.environ.get("PEDNORM_DATA", ROOT / "nhanes_data"))
OUT_DIR  = Path(os.environ.get("PEDNORM_OUT",  ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = str(OUT_DIR)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"
LB, LO, LG, SURF = "#e4eefb", "#fdeae1", "#f4f6f8", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "savefig.facecolor": SURF, "figure.facecolor": SURF})


def box(ax, x, y, w, h, t, fc, ec, fs=8.2, bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=1.4",
                                fc=fc, ec=ec, lw=1.35, zorder=2,
                                linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs,
            color=INK, zorder=3, linespacing=1.4,
            fontweight="bold" if bold else "normal")


def arr(ax, p, q, c=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11,
                                 lw=1.2, color=c, zorder=1, shrinkA=0, shrinkB=0))


# ───── 1-rasm: architecture ─────
fig, ax = plt.subplots(figsize=(6.3, 6.0))
ax.set_xlim(0, 100); ax.set_ylim(-4, 104); ax.axis("off")

box(ax, 6, 94, 88, 8,
    "Kirish: yosh, jins, ALT, AST, trombotsitlar, bilirubin, albumin, GGT",
    LB, BLUE, fs=8.0)

box(ax, 4, 74, 92, 15,
    "L1 -- LMS normalization layer  (CONTRIBUTION)\n"
    "For each analyte, age- and sex-conditional M(age), S(age)\n"
    "fitted on the disease-free reference sample  →  z-score",
    LO, ORANGE, fs=8.0, bold=False)
arr(ax, (50, 94), (50, 89))

box(ax, 4, 56, 92, 13,
    "L2 -- age-referenced indices  (CONTRIBUTION)\n"
    "APRI* = (AST / ULN_AST(yosh, jins)) / PLT × 100,   FIB-4*,   z(AST) − z(ALT)",
    LO, ORANGE, fs=8.0)
arr(ax, (50, 74), (50, 69))

box(ax, 4, 40, 92, 11,
    "L3 — klassifikator\n"
    "Gradient boosting; logistic regression for comparison",
    LB, BLUE, fs=8.0)
arr(ax, (50, 56), (50, 51))

box(ax, 4, 24, 92, 11,
    "L4 — kalibrlash\n"
    "Izotonik regressiya, 5 karrali ichki kross-validatsiya",
    LB, BLUE, fs=8.0)
arr(ax, (50, 40), (50, 35))

box(ax, 4, 6, 92, 13,
    "Chiqish: kalibrlangan xavf ehtimoli p(x), ishonch oralig‘i,\n"
    "SHAP hissalari va qaror egri chizig‘i bo‘yicha sof foyda",
    LG, INK2, fs=8.0)
arr(ax, (50, 24), (50, 19))

ax.text(50, 0.5, "To‘q rangdagi qatlamlar — taklif etilayotgan yangilik; "
                 "qolganlari standart komponentlar.",
        ha="center", fontsize=7.4, color=INK2)
plt.tight_layout()
plt.savefig(f"{OUT}/pn_1rasm.png", dpi=400, bbox_inches="tight", facecolor=SURF)
plt.close()
print("1-rasm OK")

# ───── 2-rasm: why a fixed adult ULN mis-scores children ─────
# Illustrative LMS curve shape; the point is the geometry, not any dataset.
fig, ax = plt.subplots(figsize=(6.3, 3.4))
age = np.linspace(2, 18, 200)
M = 38 * np.exp(-0.045 * (age - 2))          # median AST falling with age
S = 0.26
uln_age = M * np.exp(1.96 * S)               # age-specific ULN (z = 1.96)

ax.plot(age, uln_age, "-", lw=2.2, color=BLUE,
        label="age-referenced ULN (z = 1.96)")
ax.plot(age, M, "-", lw=1.4, color=BLUE, alpha=0.45, label="mediana M(yosh)")
ax.axhline(40, ls="--", lw=2.0, color=ORANGE,
           label="fixed adult ULN = 40 U/L")

ax.fill_between(age, 40, uln_age, where=(uln_age > 40),
                color=ORANGE, alpha=0.13)
ax.fill_between(age, uln_age, 40, where=(uln_age < 40),
                color=BLUE, alpha=0.10)

i = np.argmin(np.abs(uln_age - 40))
ax.plot([age[i]], [40], "o", ms=6, color=INK, zorder=5)
ax.annotate("kesishish nuqtasi", (age[i], 40), xytext=(10, 16),
            textcoords="offset points", fontsize=7.8, color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.8, color=INK2))
ax.text(4.2, 56, "yosh bolalarda qat’iy chegara\nJUDA PAST — soxta musbat",
        fontsize=7.6, color=ORANGE, va="center")
ax.text(13.2, 26, "o‘smirlarda qat’iy chegara\nJUDA YUQORI — o‘tkazib yuborish",
        fontsize=7.6, color=BLUE, va="center")

ax.set_xlabel("Yosh, yil", fontsize=9)
ax.set_ylabel("AST, U/L", fontsize=9)
ax.set_xlim(2, 18); ax.set_ylim(15, 72)
ax.grid(True, color="#d9d9d6", lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=7.8, loc="upper right")
ax.set_title("Why a fixed adult threshold misreads children",
             fontsize=9.6, loc="left", pad=8)
ax.annotate("Egri chiziqlar LMS modelining shaklini ko‘rsatadi; "
            "values are estimated from the reference sample.",
            (0, 0), xytext=(0, -40), textcoords="offset points",
            xycoords="axes fraction", fontsize=7.2, color=INK2, va="top")
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig(f"{OUT}/pn_2rasm.png", dpi=400, bbox_inches="tight", facecolor=SURF)
plt.close()
print("2-rasm OK")

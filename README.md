# PedNorm

Covariate-conditional feature normalization for tabular clinical data, and the controlled ablation used to measure what it contributes.

This repository reproduces every number reported in the accompanying article. The data are public (NHANES); you download them yourself with the instructions below.

## What the method does

Clinical laboratory values shift with age and sex. Indices such as APRI and FIB-4 divide by a single adult upper limit of normal — 40 U/L for AST — which mis-scores children in a direction that depends on who they are.

PedNorm replaces that constant with a smooth, fitted reference surface:

- **L1** converts each analyte into an age- and sex-conditional z-score using the Cole–Green LMS method. The reference is fitted **only on the disease-free part of each training fold**, which is what keeps the estimate free of leakage.
- **L2** rebuilds APRI and FIB-4 against `ULN(age, sex)` instead of the fixed anchor, and replaces the AST/ALT ratio with a difference in z-space.
- **L3** is the classifier. **L4** calibrates its output with isotonic regression nested inside the training fold.

## What the experiment measures

Five feature matrices are compared while data, algorithm, partition and random seed stay fixed. Only the feature matrix changes.

| Code | Strategy | Age-aware |
|:--|:--|:--|
| N1 | Raw features; APRI/FIB-4 with the fixed 40 U/L anchor | No |
| N2 | Global z-scoring | No |
| N3 | Quantile transformation to normality | No |
| N4 | z-scoring within two-year age × sex bins | Discrete |
| N5 | PedNorm | Smooth |

N2 is a null control: tree ensembles are invariant to monotone transforms of single features, so N1 and N2 must agree. If they do not, the pipeline is wrong.

## Getting the data

Download the five NHANES files for each cycle from the CDC and place them as shown. Nothing here is redistributed.

```
nhanes_data/
  cycle_2017_2020/     P_DEMO.XPT  P_BIOPRO.XPT  P_CBC.XPT  P_LUX.XPT  P_BMX.XPT
  cycle_2021_2023/     DEMO_L.XPT  BIOPRO_L.XPT  CBC_L.XPT  LUX_L.XPT  BMX_L.XPT
```

Source: <https://wwwn.cdc.gov/nchs/nhanes/> — "2017–March 2020 Pre-pandemic" and "August 2021–August 2023".

Both directories can live elsewhere; set `PEDNORM_DATA` to the parent folder. Results are written to `results/`, or to `PEDNORM_OUT` if you set it.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_experiment.py        # internal split, ULN estimates
python ext_validate.py          # temporal external validation
python pooled_cv.py             # pooled repeated cross-validation
python baselines.py 1           # N1–N5, task 1 (fibrosis surrogate)
python baselines.py 2           # N1–N5, task 2 (steatosis surrogate)
python paired_delta.py          # paired bootstrap on identical resamples
python figures/final_figs.py    # figures
```

`baselines.py` takes the task number as its only argument. On a machine with few cores, set `OMP_NUM_THREADS=1` — XGBoost otherwise contends with itself and the run stalls.

## Reproducing the reported numbers

The random seed is fixed in `run_experiment.py` (`SEED = 20261128`). With the same seed and the same NHANES files you should get the values below exactly.

Mean ROC-AUC, three repeats of stratified 5-fold cross-validation:

| Strategy | Task 1 — LR | Task 1 — GB | Task 2 — LR | Task 2 — GB |
|:--|:--|:--|:--|:--|
| N1 | 0.6391 | 0.6187 | 0.7224 | 0.7131 |
| N2 | 0.6391 | 0.6187 | 0.7224 | 0.7131 |
| N3 | 0.6525 | 0.6187 | 0.7234 | 0.7131 |
| N4 | 0.6409 | 0.6238 | 0.7141 | 0.7142 |
| N5 | 0.6533 | 0.6275 | 0.7283 | 0.7140 |

Estimated ULN for AST, ages 12–19: 32.5–37.3 U/L in boys, 25.9–29.7 U/L in girls. The fixed 40 U/L anchor exceeds the true limit by 7–23% in boys and 35–54% in girls, and flags 31 of 2862 participants.

## What the result was

The gain is real but small, and it is not universal.

Logistic regression improved with PedNorm over raw features in both tasks (+0.016, p = 0.057; +0.007, p = 0.019) and over age-binned z-scoring in both (+0.013, p = 0.044; +0.014, p = 0.0005). Gradient boosting did not: none of its eight comparisons reached significance. Age-binned z-scoring (N4) was **worse than doing nothing** in the steatosis task — 0.7141 against 0.7224 on raw features.

Under temporal external validation the direction held (+0.017 for logistic regression, p = 0.140) but calibration degraded for every model, and for PedNorm with logistic regression the calibration slope fell to 0.349 from 0.549 on raw features.

A power calculation puts the sample needed to settle the task-1 effect at roughly 6700 participants and 510 events.

## Files

| File | Purpose |
|:--|:--|
| `pednorm.py` | `LMSReference`, `PedNormTransformer`, `apri_star`, `fib4_star` |
| `run_experiment.py` | NHANES loading, cohort construction, internal split |
| `ext_validate.py` | Temporal external validation; `load_cycle`, `L_MAP` |
| `pooled_cv.py` | Pooled repeated cross-validation |
| `baselines.py` | N1–N5 × two learners × two tasks |
| `paired_delta.py` | Paired bootstrap on identical resamples |
| `figures/` | Figure scripts |

## Citing

See `CITATION.cff`. Please cite the article rather than the repository alone.

## Licence

MIT. See `LICENSE`.

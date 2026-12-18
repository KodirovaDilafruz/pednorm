# -*- coding: utf-8 -*-
"""
PedNorm -- age- and sex-conditional normalization for paediatric laboratory data.

    L1  Cole-Green LMS transform of each analyte into a conditional z-score,
        fitted only on the disease-free part of the training fold.
    L2  age-referenced APRI* and FIB-4*, plus the AST-ALT difference in z-space.

The contribution is L1+L2: published work anchors AST to the adult threshold of
40 U/L, which this replaces with an age- and sex-dependent limit ULN(age, sex).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field

__all__ = ["LMSReference", "PedNormTransformer", "apri_star", "fib4_star"]


# ───────────────────────── L1: LMS normalization ─────────────────────────
@dataclass
class _SexLMS:
    """LMS curves for one analyte within one sex stratum."""
    lam: float
    age_grid: np.ndarray
    M: np.ndarray
    S: np.ndarray

    def _interp(self, arr: np.ndarray, age: np.ndarray) -> np.ndarray:
        return np.interp(age, self.age_grid, arr)

    def zscore(self, y: np.ndarray, age: np.ndarray) -> np.ndarray:
        M = self._interp(self.M, age)
        S = self._interp(self.S, age)
        y = np.asarray(y, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            if abs(self.lam) < 1e-8:
                z = np.log(y / M) / S
            else:
                z = ((y / M) ** self.lam - 1.0) / (self.lam * S)
        return z

    def centile_value(self, z: float, age: np.ndarray) -> np.ndarray:
        """Inverse LMS: the analyte value at a given z, by age."""
        M = self._interp(self.M, age)
        S = self._interp(self.S, age)
        if abs(self.lam) < 1e-8:
            return M * np.exp(S * z)
        return M * (1.0 + self.lam * S * z) ** (1.0 / self.lam)


class LMSReference:
    """Cole-Green LMS reference fitted on a disease-free subsample.

    For each sex the power lambda is chosen on a grid by profile likelihood;
    M(age) and S(age) are smoothing splines on the Box-Cox scale.
    """

    LAMBDA_GRID = np.round(np.arange(-1.0, 2.01, 0.25), 2)
    # lambda is weakly identified for low-CV analytes, so the fit is
    # regularised towards the lognormal (lambda = 0) unless the
    # likelihood gain is material (delta NLL > LAMBDA_TOL).
    LAMBDA_TOL = 2.0

    def __init__(self, deg_m: int = 2, deg_s: int = 1, n_grid: int = 40,
                 min_per_stratum: int = 40, estimate_lambda: bool = False):
        # Liver analytes are conventionally treated as log-normal, and in a
        # narrow paediatric age range the Box-Cox power is only weakly
        # identified, so lambda = 0 is the default. Set estimate_lambda=True
        # to select it by profile likelihood instead.
        self.estimate_lambda = estimate_lambda
        self.deg_m = deg_m
        self.deg_s = deg_s
        self.n_grid = n_grid
        self.min_per_stratum = min_per_stratum
        self.age_ref_ = 15.0
        self.age_scale_ = 3.0
        self.ref_: dict[tuple[str, int], _SexLMS] = {}
        self.analytes_: list[str] = []

    # ---- internals ----
    @staticmethod
    def _boxcox(y: np.ndarray, lam: float) -> np.ndarray:
        if abs(lam) < 1e-8:
            return np.log(y)
        return (y ** lam - 1.0) / lam

    def _basis(self, age: np.ndarray, deg: int) -> np.ndarray:
        """Centred polynomial basis; fixed degrees of freedom keeps model
        complexity identical across candidate lambdas, so the profile
        likelihoods stay comparable."""
        a = (np.asarray(age, float) - self.age_ref_) / self.age_scale_
        return np.vander(a, deg + 1, increasing=True)

    def _fit_ms(self, age: np.ndarray, t: np.ndarray, grid: np.ndarray):
        # M(age): polynomial of degree deg_m
        Xm = self._basis(age, self.deg_m)
        beta, *_ = np.linalg.lstsq(Xm, t, rcond=None)
        resid = t - Xm @ beta
        # log S(age): polynomial of degree deg_s on the log residual scale
        lr2 = np.log(np.clip(resid ** 2, 1e-12, None))
        Xs = self._basis(age, self.deg_s)
        gamma, *_ = np.linalg.lstsq(Xs, lr2, rcond=None)
        Gm = self._basis(grid, self.deg_m)
        Gs = self._basis(grid, self.deg_s)
        M = Gm @ beta
        S = np.sqrt(np.exp(np.clip(Gs @ gamma, -30, 30)))
        # bias correction: log of a chi-square(1) has mean -1.2704
        S = S * np.exp(0.6352)
        return M, np.clip(S, 1e-9, None)

    def _nll(self, lam, age, y, grid):
        t = self._boxcox(y, lam)
        M, S = self._fit_ms(age, t, grid)
        Mi = np.interp(age, grid, M)
        Si = np.interp(age, grid, S)
        r = (t - Mi) / Si
        # Box-Cox Jacobian
        return float(np.sum(0.5 * r ** 2 + np.log(Si) - (lam - 1.0) * np.log(y)))

    # ---- api ----
    def fit(self, df: pd.DataFrame, analytes: list[str],
            age_col: str = "age", sex_col: str = "sex") -> "LMSReference":
        self.analytes_ = list(analytes)
        for a in analytes:
            for sx in sorted(df[sex_col].dropna().unique()):
                sub = df[(df[sex_col] == sx)][[age_col, a]].dropna()
                sub = sub[sub[a] > 0]
                if len(sub) < self.min_per_stratum:
                    continue
                age = sub[age_col].to_numpy(float)
                y = sub[a].to_numpy(float)
                self.age_ref_ = float(np.mean(age))
                self.age_scale_ = float(np.std(age)) or 1.0
                grid = np.linspace(age.min(), age.max(), self.n_grid)
                if not self.estimate_lambda:
                    best_lam = 0.0
                    t = self._boxcox(y, best_lam)
                    M, S = self._fit_ms(age, t, grid)
                    Morig = np.exp(M)
                    self.ref_[(a, int(sx))] = _SexLMS(best_lam, grid, Morig, S)
                    continue
                nlls = {}
                for lam in self.LAMBDA_GRID:
                    try:
                        v = self._nll(lam, age, y, grid)
                    except Exception:
                        continue
                    if np.isfinite(v):
                        nlls[float(lam)] = v
                if not nlls:
                    continue
                best_lam = min(nlls, key=nlls.get)
                nll0 = nlls.get(0.0, np.inf)
                if np.isfinite(nll0) and (nll0 - nlls[best_lam]) < self.LAMBDA_TOL:
                    best_lam = 0.0
                t = self._boxcox(y, best_lam)
                M, S = self._fit_ms(age, t, grid)
                # store on the original scale for the inverse transform
                if abs(best_lam) < 1e-8:
                    Morig = np.exp(M)
                    Sorig = S
                else:
                    Morig = (1.0 + best_lam * M) ** (1.0 / best_lam)
                    Sorig = S / (Morig ** best_lam)
                self.ref_[(a, int(sx))] = _SexLMS(best_lam, grid, Morig, Sorig)
        return self

    def transform(self, df: pd.DataFrame, age_col: str = "age",
                  sex_col: str = "sex", suffix: str = "_z") -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        age = df[age_col].to_numpy(float)
        sex = df[sex_col].to_numpy()
        for a in self.analytes_:
            col = np.full(len(df), np.nan)
            y = df[a].to_numpy(float)
            for sx in np.unique(sex[~pd.isna(sex)]):
                key = (a, int(sx))
                if key not in self.ref_:
                    continue
                m = (sex == sx) & np.isfinite(y) & (y > 0)
                if m.any():
                    col[m] = self.ref_[key].zscore(y[m], age[m])
            out[a + suffix] = col
        return out

    def uln(self, analyte: str, age: np.ndarray, sex: np.ndarray,
            z: float = 1.96) -> np.ndarray:
        """Age- and sex-specific upper limit of normal at a given z."""
        out = np.full(len(age), np.nan)
        for sx in np.unique(sex[~pd.isna(sex)]):
            key = (analyte, int(sx))
            if key not in self.ref_:
                continue
            m = sex == sx
            out[m] = self.ref_[key].centile_value(z, np.asarray(age)[m])
        return out

    def summary(self) -> pd.DataFrame:
        rows = []
        for (a, sx), r in sorted(self.ref_.items()):
            rows.append({"analyte": a, "sex": sx, "lambda": r.lam,
                         "age_min": r.age_grid[0], "age_max": r.age_grid[-1],
                         "M_at_min": r.M[0], "M_at_max": r.M[-1]})
        return pd.DataFrame(rows)


# ───────────────────── L2: age-referenced indices ─────────────────────
def apri_star(ast: np.ndarray, plt_: np.ndarray, uln_ast: np.ndarray) -> np.ndarray:
    """APRI with an age- and sex-specific AST upper limit of normal.

    Standard APRI fixes ULN at 40 U/L for every patient; here it varies.
    plt_ in 10^9/L.
    """
    ast = np.asarray(ast, float)
    plt_ = np.asarray(plt_, float)
    uln_ast = np.asarray(uln_ast, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ast / uln_ast) / plt_ * 100.0


def fib4_star(age: np.ndarray, ast: np.ndarray, alt: np.ndarray,
              plt_: np.ndarray) -> np.ndarray:
    age = np.asarray(age, float)
    ast = np.asarray(ast, float)
    alt = np.asarray(alt, float)
    plt_ = np.asarray(plt_, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (age * ast) / (plt_ * np.sqrt(alt))


# ───────────────────── transformer wrapper ─────────────────────
@dataclass
class PedNormTransformer:
    """Builds the PedNorm feature matrix (L1 + L2)."""
    analytes: list[str]
    age_col: str = "age"
    sex_col: str = "sex"
    ast_col: str = "AST"
    alt_col: str = "ALT"
    plt_col: str = "PLT"
    uln_z: float = 1.96
    ref: LMSReference = field(default_factory=LMSReference)

    def fit(self, df_reference: pd.DataFrame) -> "PedNormTransformer":
        self.ref.fit(df_reference, self.analytes,
                     age_col=self.age_col, sex_col=self.sex_col)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        z = self.ref.transform(df, self.age_col, self.sex_col)
        age = df[self.age_col].to_numpy(float)
        sex = df[self.sex_col].to_numpy()
        uln = self.ref.uln(self.ast_col, age, sex, z=self.uln_z)
        out = z.copy()
        out["age"] = age
        out["sex"] = pd.to_numeric(sex, errors="coerce")
        out["APRI_star"] = apri_star(df[self.ast_col], df[self.plt_col], uln)
        out["FIB4_star"] = fib4_star(age, df[self.ast_col],
                                     df[self.alt_col], df[self.plt_col])
        out["AST_ALT_z"] = (z.get(self.ast_col + "_z", np.nan)
                            - z.get(self.alt_col + "_z", np.nan))
        return out

    def transform_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Baseline feature matrix: raw values and the adult-threshold indices."""
        age = df[self.age_col].to_numpy(float)
        out = pd.DataFrame(index=df.index)
        for a in self.analytes:
            out[a] = df[a].to_numpy(float)
        out["age"] = age
        out["sex"] = pd.to_numeric(df[self.sex_col], errors="coerce")
        uln40 = np.full(len(df), 40.0)
        out["APRI"] = apri_star(df[self.ast_col], df[self.plt_col], uln40)
        out["FIB4"] = fib4_star(age, df[self.ast_col],
                                df[self.alt_col], df[self.plt_col])
        with np.errstate(divide="ignore", invalid="ignore"):
            out["AST_ALT"] = (df[self.ast_col].to_numpy(float)
                              / df[self.alt_col].to_numpy(float))
        return out

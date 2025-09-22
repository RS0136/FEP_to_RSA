# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================
# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm
# Use statistical helpers to compute derived quantities.
from statsmodels.stats.sandwich_covariance import cov_cluster

def fit_glm_logit(y, X):
    """Fit GLM Binomial(Logit). Returns (res, cov_default) where res is statsmodels result,
    and cov_default is the model's default covariance (non-robust)."""
    # Normalize values to a NumPy array and a consistent dtype.
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    model = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Logit()))
    res = model.fit()
    cov = res.cov_params()
    # Normalize values to a NumPy array and a consistent dtype.
    return res, np.asarray(cov)

def cluster_covariance(res, groups):
    """Worker-cluster sandwich covariance."""
    # Normalize values to a NumPy array and a consistent dtype.
    g = np.asarray(groups)
    # Drop NA groups to avoid clarity errors
    mask = pd.notna(g)
    if not np.all(mask):
        g = g[mask]
        # adjust model momentarily if needed, but cov_cluster can use res + filtered groups
    cov = cov_cluster(res, g)
    # Normalize values to a NumPy array and a consistent dtype.
    return np.asarray(cov)

def bic(res, n: int) -> float:
    k = int(res.params.size)
    return float(k * np.log(n) - 2.0 * res.llf)

def likelihood_ratio(res_full, res_reduced):
    llf = float(res_full.llf); llr = float(res_reduced.llf)
    stat = 2.0 * (llf - llr)
    df = int(res_full.params.size - res_reduced.params.size)
    return stat, df

def wald_t_with_cluster(res, cov_robust: np.ndarray, term_index: int):
    """Return (t, se, beta)."""
    beta = float(res.params[term_index])
    se = float(np.sqrt(max(1e-16, cov_robust[term_index, term_index])))
    t = (beta / se) if se > 0 else np.nan
    return t, se, beta
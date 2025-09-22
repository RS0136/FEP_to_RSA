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

def _stable_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-15
    # Normalize values to a NumPy array and a consistent dtype.
    p = np.clip(p.astype(float), eps, 1.0 - eps)
    y = y.astype(float)
    # Compute a simple descriptive statistic over the given axis.
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

def _norm_ppf(p: float) -> float:
    # Acklam's inverse normal CDF approximation (no SciPy dependency)
    import math
    if p <= 0.0: return -math.inf
    if p >= 1.0: return math.inf
    a = [-3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,
          2.445134137142996e+00,  3.754408661907416e+00]
    plow  = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = ( -2.0*np.log(p) )**0.5
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    if phigh < p:
        q = ( -2.0*np.log(1-p) )**0.5
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                 ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    q = p - 0.5
    r = q*q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)

def _wilson_interval(k: int, n: int, conf_level: float = 0.95):
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    alpha = 1.0 - float(conf_level)
    z = _norm_ppf(1.0 - alpha/2.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2/(2*n)) / denom
    half = z * np.sqrt((p*(1-p) + z2/(4*n)) / n) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (float(lo), float(hi))

def reliability(y_true: np.ndarray,
                y_prob: np.ndarray,
                n_bins: int = 10,
                strategy: str = "uniform",
                conf_level: float = 0.95):
    """Return (agg_df, ECE, MCE) with columns:
       ['bin','n','conf','acc','center','acc_lo','acc_hi','gap']
    """
    # Normalize values to a NumPy array and a consistent dtype.
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob).astype(float)
    N = y.size
    if strategy not in ("uniform", "quantile"):
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    if strategy == "uniform":
        # Generate evenly spaced coordinates for plotting or bin edges.
        edges = np.linspace(0.0, 1.0, n_bins+1)
        # Map continuous values to discrete bin indices.
        which = np.digitize(p, edges[1:-1], right=False)
        centers = 0.5 * (edges[:-1] + edges[1:])
    else:
        # Generate evenly spaced coordinates for plotting or bin edges.
        quantiles = np.linspace(0.0, 1.0, n_bins+1)
        # Compute empirical cut points for quantile-based binning.
        edges = np.quantile(p, quantiles, method="linear")
        # enforce strict increase
        for i in range(1, len(edges)):
            if edges[i] <= edges[i-1]:
                edges[i] = np.nextafter(edges[i-1], 1.0)
        # Map continuous values to discrete bin indices.
        which = np.digitize(p, edges[1:-1], right=False)
        centers = np.full(n_bins, np.nan)

    rows = []
    for b in range(n_bins):
        idx = (which == b)
        # Compute a simple descriptive statistic over the given axis.
        nb = int(np.sum(idx))
        if nb == 0:
            rows.append((b+1, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        pb = p[idx]; yb = y[idx]
        # Compute a simple descriptive statistic over the given axis.
        conf = float(np.mean(pb)); acc = float(np.mean(yb))
        center = float(centers[b]) if strategy == "uniform" else float(np.mean(pb))
        k = int(np.sum(yb))
        lo, hi = _wilson_interval(k, nb, conf_level=conf_level)
        gap = abs(conf - acc)
        rows.append((b+1, nb, conf, acc, center, lo, hi, gap))

    agg = pd.DataFrame(rows, columns=["bin","n","conf","acc","center","acc_lo","acc_hi","gap"])
    mask = agg["n"] > 0
    if mask.any():
        weights = agg.loc[mask, "n"].to_numpy() / float(N)
        # Compute a simple descriptive statistic over the given axis.
        ece = float(np.sum(weights * np.abs(agg.loc[mask, "conf"].to_numpy() - agg.loc[mask, "acc"].to_numpy())))
        mce = float(np.max(np.abs(agg.loc[mask, "conf"].to_numpy() - agg.loc[mask, "acc"].to_numpy())))
    else:
        ece, mce = float("nan"), float("nan")
    return agg, ece, mce
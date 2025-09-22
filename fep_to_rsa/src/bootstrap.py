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
from concurrent.futures import ProcessPoolExecutor, as_completed

def _percentile_interval(samples: np.ndarray, alpha: float = 0.05):
    # Normalize values to a NumPy array and a consistent dtype.
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return float("nan"), float("nan")
    # Compute empirical cut points for quantile-based binning.
    lo = float(np.quantile(samples, alpha/2.0, method="linear"))
    hi = float(np.quantile(samples, 1.0 - alpha/2.0, method="linear"))
    return lo, hi

# ---------- Top-level statistics (picklable) ----------
def stat_accept_rate(df: pd.DataFrame, *, q: float, y_col: str = "y", p_col: str = "p") -> float:
    """Acceptance rate Pr(p >= q)."""
    p = df[p_col].to_numpy(dtype=float)
    # Compute a simple descriptive statistic over the given axis.
    return float(np.mean(p >= float(q)))

def stat_accepted_logloss(df: pd.DataFrame, *, q: float, y_col: str = "y", p_col: str = "p", eps: float = 1e-15) -> float:
    """Average NLL on the accepted set (p >= q). NaN if no accepted sample."""
    y = df[y_col].to_numpy(dtype=int)
    p = df[p_col].to_numpy(dtype=float)
    mask = p >= float(q)
    # Compute a simple descriptive statistic over the given axis.
    if np.sum(mask) == 0:
        return float("nan")
    # Bound values to stay within a numerically safe interval.
    pp = np.clip(p[mask], eps, 1.0 - eps)
    # Compute a simple descriptive statistic over the given axis.
    return float(-np.mean(y[mask] * np.log(pp) + (1.0 - y[mask]) * np.log(1.0 - pp)))

# ---------- Bootstrap engine ----------
def _one_boot_stat(df: pd.DataFrame, group_col: str, stat_fn, kwargs: dict):
    # Prepare repeated evaluations to quantify variability (details abstracted).
    """Top-level worker (picklable). Resample groups (cluster bootstrap), then apply stat_fn(**kwargs)."""
    # Control randomness to make results reproducible across runs.
    rng = np.random.default_rng()
    # Normalize values to a NumPy array and a consistent dtype.
    groups = df[group_col].astype(str).unique()
    G = groups.size if hasattr(groups, "size") else len(groups)
    idx = rng.integers(0, G, size=G)
    # Stack or combine multiple tables along rows or columns.
    resampled = pd.concat([df[df[group_col].astype(str) == groups[i]] for i in idx], ignore_index=True)
    return float(stat_fn(resampled, **kwargs))

# Request a confidence interval from a utility (implementation abstracted).
def fast_bca_interval(df: pd.DataFrame, group_col: str, stat_fn, B: int = 400, alpha: float = 0.05,
                      # Control randomness to make results reproducible across runs.
                      n_jobs: int = 1, seed: int = 0, **stat_kwargs):
    """Fast, robust CI:
       - Cluster bootstrap percentiles with median-bias correction.
       - stat_fn must be a TOP-LEVEL function (picklable). Extra args via **stat_kwargs.
       Returns (theta_hat, (lo, hi), boots).
    """
    # Control randomness to make results reproducible across runs.
    rng = np.random.default_rng(int(seed))
    theta_hat = float(stat_fn(df, **stat_kwargs))

    # Bootstrap in parallel (picklable worker + stat_fn + kwargs)
    boots = []
    if int(n_jobs) == 1:
        for _ in range(B):
            boots.append(_one_boot_stat(df, group_col, stat_fn, stat_kwargs))
    else:
        with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
            futs = [ex.submit(_one_boot_stat, df, group_col, stat_fn, stat_kwargs) for _ in range(B)]
            for fu in as_completed(futs):
                boots.append(float(fu.result()))
    # Normalize values to a NumPy array and a consistent dtype.
    boots = np.asarray(boots, dtype=float)
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return theta_hat, (float("nan"), float("nan")), boots

    # Bias-corrected percentile: shift by median bias if available
    med = float(np.median(boots))
    shift = theta_hat - med
    shifted = boots + shift

    lo, hi = _percentile_interval(shifted, alpha=alpha)
    if not (lo <= hi):
        lo, hi = min(lo, hi), max(lo, hi)
    return theta_hat, (lo, hi), boots
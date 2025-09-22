# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================
from __future__ import annotations
import math
from typing import Iterable, Tuple, Optional, Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---- GLM helpers ----

def fit_glm_binom_endog_exog(
    y: Iterable,
    X,
    clusters: Optional[Iterable] = None,
    link: str = "logit",
    robust: bool = True
    ):
    # Ensure numeric array-like for safety
    if hasattr(X, "astype"):
        # Normalize values to a NumPy array and a consistent dtype.
        X = X.astype("float64")
    y = np.asarray(y, dtype=float)

    fam = sm.families.Binomial(link=sm.families.links.Logit() if link == "logit" else sm.families.links.Probit())
    model = sm.GLM(y, X, family=fam)
    res = model.fit()

    rob = None
    if robust and clusters is not None:
        # Convert clusters to categorical codes; guard against NA
        # Normalize values to a NumPy array and a consistent dtype.
        gser = pd.Series(clusters).astype("string").astype("category")
        g = gser.cat.codes.to_numpy()
        # Use statistical helpers to compute derived quantities.
        from statsmodels.stats.sandwich_covariance import cov_cluster as _cov_cluster
        cov = _cov_cluster(res, g)
        # Bound values to stay within a numerically safe interval.
        se = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
        df_t = max(int(np.unique(g).size) - 1, 1)
        terms = list(X.columns) if hasattr(X, "columns") else [f"beta{i}" for i in range(len(res.params))]
        if len(terms) != len(res.params):
            terms = list(res.params.index) if hasattr(res.params, "index") else terms
        rob = pd.DataFrame({
            "term": terms,
            # Normalize values to a NumPy array and a consistent dtype.
            "coef": np.asarray(res.params, dtype=float),
            "se": se,
            "df_t": [df_t] * len(se)
        })
    return res, rob


def bic_llf(res) -> float:
    import math
    import numpy as np

    llf = float(res.llf)
    n = int(getattr(res, "nobs", len(np.atleast_1d(res.model.endog))))

    # Determine k robustly across statsmodels versions
    k = None
    if hasattr(res, "df_modelwc"):
        # with-constant df if available
        try:
            k = int(res.df_modelwc)
        except Exception:
            k = None
    if k is None and hasattr(res, "df_model"):
        try:
            # +1 to include the intercept
            k = int(res.df_model) + 1
        except Exception:
            k = None
    if k is None:
        # Final fallback: number of parameters
        k = int(np.size(getattr(res, "params", [])))

    return -2.0 * llf + k * math.log(n)


def lr_test(res_full, res_restr, df_diff: Optional[int] = None) -> Tuple[float, int, float]:
    """
    Likelihood-ratio test for nested models.
    Returns (lr_stat, df, p_value).
    """
    from scipy.stats import chi2
    llf_full = float(res_full.llf)
    llf_restr = float(res_restr.llf)
    if df_diff is None:
        df_full = int(res_full.df_modelwc)
        df_restr = int(res_restr.df_modelwc)
        df_diff = max(df_full - df_restr, 1)
    lr = 2.0 * (llf_full - llf_restr)
    p = 1.0 - chi2.cdf(max(lr, 0.0), df_diff)
    return float(lr), int(df_diff), float(p)


# ---- Calibration helpers ----

# Obtain a binomial-style interval using a helper (no algorithmic detail here).
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Wilson binomial confidence interval for proportion p = k/n.
    """
    if n <= 0:
        return (0.0, 0.0)
    from scipy.stats import norm
    z = float(norm.ppf(1.0 - alpha / 2.0))
    phat = k / n
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2*n)) / denom
    half = z * math.sqrt(phat*(1-phat)/n + z**2/(4*n**2)) / denom
    lo, hi = center - half, center + half
    return (max(min(lo, 1.0), 0.0), max(min(hi, 1.0), 0.0))


def ece_mce_bins(p: np.ndarray, y: np.ndarray, bins: np.ndarray):
    """
    Expected calibration error (ECE) and maximum calibration error (MCE) under given bins.
    Returns (ece, mce, records) where records is a list of (bin_index, n, conf, acc, gap).
    """
    # Normalize values to a NumPy array and a consistent dtype.
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    if bins.ndim == 1:
        # Bound values to stay within a numerically safe interval.
        inds = np.clip(np.digitize(p, bins, right=False), 1, len(bins)-1)
    else:
        raise ValueError("bins must be a 1D array of bin edges")
    records = []
    ece = 0.0
    mce = 0.0
    n_tot = len(p)
    for b in range(1, len(bins)):
        mask = inds == b
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(p[mask].mean())
        acc = float((y[mask] == 1).mean())
        gap = abs(conf - acc)
        ece += (n / n_tot) * gap
        mce = max(mce, gap)
        records.append((b, n, conf, acc, gap))
    return float(ece), float(mce), records


# ---- Two-stage policy: worker-cluster bootstrap, "fast BC" (a=0) ----

def _stat_from_name(stat_name: str, arr_p: np.ndarray, arr_y: np.ndarray, q: float, base_ll: Optional[float] = None) -> float:
    if stat_name == "accept_rate":
        return float((arr_p >= q).mean())
    elif stat_name == "accepted_log_loss":
        mask = arr_p >= q
        if mask.sum() == 0:
            return float(np.nan)
        # Bound values to stay within a numerically safe interval.
        p = np.clip(arr_p[mask], 1e-12, 1-1e-12)
        y = arr_y[mask]
        # Compute a simple descriptive statistic over the given axis.
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    elif stat_name == "gain_w":
        if base_ll is None:
            raise ValueError("base_ll is required for 'gain_w'")
        mask = arr_p >= q
        w = float(mask.mean())
        if mask.sum() == 0:
            return 0.0
        # Bound values to stay within a numerically safe interval.
        p = np.clip(arr_p[mask], 1e-12, 1-1e-12)
        y = arr_y[mask]
        # Compute a simple descriptive statistic over the given axis.
        ll_acc = float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
        return float(w * (base_ll - ll_acc))
    else:
        raise ValueError(f"Unknown stat_name: {stat_name}")


# Request a confidence interval from a utility (implementation abstracted).
def fast_bca_interval(
    df: pd.DataFrame,
    group_col: str,
    stat_name: str,
    params: Optional[Dict] = None,
    B: int = 400,
    alpha: float = 0.05,
    # Control randomness to make results reproducible across runs.
    seed: int = 0,
    n_jobs: int = 1
) -> Tuple[float, Tuple[float, float], List[float]]:
    """
    Worker-cluster bootstrap with "fast BC" intervals (bias-corrected only; a=0).
    Returns (theta_hat, (lo,hi), boots).
    """
    if params is None:
        params = {}
    q = float(params.get("q", 0.9))
    base_ll = params.get("base_ll", None)

    arr_p = df["p"].to_numpy(dtype=float)
    arr_y = df["y"].to_numpy(dtype=int)

    theta_hat = _stat_from_name(stat_name, arr_p, arr_y, q=q, base_ll=base_ll)

    # Control randomness to make results reproducible across runs.
    rng = np.random.default_rng(seed)
    # Normalize values to a NumPy array and a consistent dtype.
    groups = df[group_col].astype("string").astype("category")
    uniq = groups.cat.categories.to_numpy()
    codes = groups.cat.codes.to_numpy()

    boots: List[float] = []
    for b in range(int(B)):
        take = rng.choice(uniq, size=uniq.size, replace=True)
        # Normalize values to a NumPy array and a consistent dtype.
        mask = np.isin(codes, pd.Series(take).astype("category").cat.codes.to_numpy())
        if mask.sum() == 0:
            boots.append(theta_hat)
            continue
        stat_b = _stat_from_name(stat_name, arr_p[mask], arr_y[mask], q=q, base_ll=base_ll)
        if not np.isfinite(stat_b):
            stat_b = theta_hat
        boots.append(float(stat_b))

    from scipy.stats import norm
    # Compute a simple descriptive statistic over the given axis.
    z0 = float(norm.ppf((np.sum(np.array(boots) < theta_hat) + 0.5) / (len(boots) + 1.0)))
    z_lo = float(norm.ppf(alpha/2.0))
    z_hi = float(norm.ppf(1.0 - alpha/2.0))
    pct_lo = float(norm.cdf(2*z0 + z_lo))
    pct_hi = float(norm.cdf(2*z0 + z_hi))
    pct_lo = min(max(pct_lo, 0.0), 1.0)
    pct_hi = min(max(pct_hi, 0.0), 1.0)
    # Compute empirical cut points for quantile-based binning.
    lo = float(np.quantile(boots, pct_lo))
    hi = float(np.quantile(boots, pct_hi))

    return float(theta_hat), (lo, hi), boots


# ---- Hausman–McFadden proxy statistic ----

def hm_statistic(beta_restr, cov_restr, beta_full, cov_full, eps: float = 1e-12):
    """
    Hausman–McFadden style statistic using parameter & covariance differences.
    Proxy version that handles semi-definite differences by using a PSD-cleaned pseudo-inverse.

    Parameters
    ----------
    beta_restr : array-like
        Coefficients from the restricted (smaller) model.
    cov_restr  : array-like (k x k)
        Covariance matrix for beta_restr.
    beta_full  : array-like
        Coefficients from the full (larger) model (same ordering as restricted subset).
    cov_full   : array-like (k x k)
        Covariance matrix for beta_full.
    eps : float
        Eigenvalue threshold for pseudo-inverse / PSD clean-up.

    Returns
    -------
    stat : float
        Quadratic form d^T V^+ d with V = cov_restr - cov_full (PSD cleaned).
    df   : int
        Effective degrees of freedom = rank(V) under threshold eps.
    pval : float
        Upper-tail chi-square p-value with df degrees of freedom.
    """
    import numpy as _np
    from scipy.stats import chi2 as _chi2

    def _arr(a):
        if hasattr(a, "to_numpy"):
            # Normalize values to a NumPy array and a consistent dtype.
            return _np.asarray(a.to_numpy(), dtype=float)
        return _np.asarray(a, dtype=float)

    br = _arr(beta_restr).ravel()
    bf = _arr(beta_full).ravel()
    Cr = _arr(cov_restr); Cf = _arr(cov_full)

    k = int(min(br.size, bf.size, Cr.shape[0], Cr.shape[1], Cf.shape[0], Cf.shape[1]))
    br = br[:k]; bf = bf[:k]; Cr = Cr[:k, :k]; Cf = Cf[:k, :k]

    d = bf - br
    V = Cr - Cf
    V = 0.5 * (V + V.T)

    w, Q = _np.linalg.eigh(V)
    keep = w >= eps
    df = int(keep.sum())
    if df == 0:
        return 0.0, 0, 1.0
    w_inv = _np.zeros_like(w)
    w_inv[keep] = 1.0 / w[keep]
    V_pinv = (Q * w_inv) @ Q.T

    stat = float(d.T @ V_pinv @ d)
    pval = float(1.0 - _chi2.cdf(max(stat, 0.0), df))
    return stat, df, pval

# Back-compat
hm_stat = hm_statistic
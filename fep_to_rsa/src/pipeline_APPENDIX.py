# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================

# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import time
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
# Prepare a ROC-style view relating false positive and true positive rates.
from sklearn.metrics import roc_curve, auc, log_loss, brier_score_loss

import statsmodels.api as sm

from .stats_helpers import bic_llf, lr_test, wilson_ci, ece_mce_bins, hm_statistic

import matplotlib
from matplotlib import cycler
import matplotlib.pyplot as plt
matplotlib.rcParams['image.cmap'] = 'Greys'
matplotlib.rcParams['axes.prop_cycle'] = cycler(color=['0.25'])
matplotlib.rcParams['text.color'] = '0.0'
matplotlib.rcParams['axes.labelcolor'] = '0.0'
matplotlib.rcParams['xtick.color'] = '0.0'
matplotlib.rcParams['ytick.color'] = '0.0'
matplotlib.rcParams['grid.color'] = '0.5'
matplotlib.rcParams['patch.edgecolor'] = '0.5'

# ----------------------- small utilities -----------------------

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")

def _log_start(test_no: int, name: str):
    # Emit a simple progress or status message for the user.
    print(f"{_now()} [START] Test {test_no}: {name}", flush=True)

def _log_end(test_no: int, name: str, t0: float):
    dt = time.time() - t0
    # Emit a simple progress or status message for the user.
    print(f"{_now()} [END] Test {test_no}: {name} ({dt:.3f}s)", flush=True)

def _log_error(test_no: int, name: str, e: Exception):
    # Emit a simple progress or status message for the user.
    print(f"{_now()} [ERROR] Test {test_no}: {name} {type(e).__name__}: {e}", flush=True)

# Build a canonical figure path labeled by number and name.
def _fig_base(fig_dir: str, num: int, name: str) -> str:
    # Apply the global figure skip & compact renumbering policy consistent with utils.fig_base.
    _skip = [5, 23, 29]
    if num in _skip:
        return None
    shift = sum(1 for s in _skip if s < num)
    renum = num - shift
    os.makedirs(fig_dir, exist_ok=True)
    return os.path.join(fig_dir, f"Fig_{renum:02d}_{name}")
def _tab_base(tab_dir: str, num: int, name: str) -> str:
    # Ensure the target directory exists before writing files.
    os.makedirs(tab_dir, exist_ok=True)
    # Combine columns from another table using its index alignment.
    return os.path.join(tab_dir, f"Table_{num:02d}_{name}.csv")

def _save_fig(fig: plt.Figure, base: str):
    # If base indicates a skipped figure, bypass disk writes entirely.
    if base is None:
        plt.close(fig); return
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
# Release figure resources to avoid memory build-up.
    plt.close(fig)

def _worker_col(df: pd.DataFrame) -> str:
    for c in ["worker", "workerid_uniq", "workerid", "worker_id"]:
        if c in df.columns:
            return c
    # fallback: create a dummy single cluster
    return None

def _ensure_columns(df: pd.DataFrame, want: List[str]) -> List[str]:
    return [c for c in want if c in df.columns]

# ----------------------- plotting helpers (minimal) -----------------------

def _bar(x: List[str], y: np.ndarray, xlabel: str, ylabel: str, base: str,
         yerr: Optional[np.ndarray] = None, rotate_xticks: bool = False):
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(5,4))
    idx = np.arange(len(y))
    # Render a bar chart to compare discrete categories.
    ax.bar(idx, y, yerr=yerr, capsize=3)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel)
    # Label the vertical axis for clarity.
    ax.set_ylabel(ylabel)
    ax.set_xticks(idx)
    ax.set_xticklabels(x, rotation=45 if rotate_xticks else 0, ha="right" if rotate_xticks else "center")
    # Light grid for readability; does not affect data.
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, base)

def _line(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, base: str,
          yerr: Optional[np.ndarray] = None, use_markers: bool = True, linewidth: float = 1.2):
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(5,4))
    if yerr is not None:
        # Overlay per-point uncertainty as black error bars (caps and line only).
        ax.errorbar(x, y, yerr=yerr, fmt="-o" if use_markers else "-", markersize=4, capsize=3, linewidth=linewidth)
    else:
        # Draw a line series to visualize the central tendency.
        ax.plot(x, y, "-o" if use_markers else "-", markersize=3 if use_markers else 0, linewidth=linewidth)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel)
    # Label the vertical axis for clarity.
    ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(alpha=0.3)
    _save_fig(fig, base)

def _hist(data: np.ndarray, bins: int, xlabel: str, ylabel: str, base: str):
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(5,4))
    # Render a histogram to inspect the distribution of values.
    ax.hist(data, bins=bins, edgecolor="black", linewidth=0.6)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel)
    # Label the vertical axis for clarity.
    ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, base)

def _scatter(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, base: str):
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(5,4))
    # Scatter individual observations for a point-wise view.
    ax.scatter(x, y, s=14, alpha=0.9)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel)
    # Label the vertical axis for clarity.
    ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(alpha=0.3)
    _save_fig(fig, base)

# ----------------------- core: appendix tests -----------------------

def run_appendix(
    dirs: Dict[str, str],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_unused,
    res_full_unused,
    rob_full_unused,
    names_full_unused,
    y_test: np.ndarray,
    p_test: np.ndarray,
    # Control randomness to make results reproducible across runs.
    seed: int = 0,
    n_jobs: int = 1,
    prog=None,
):
    out_fig = dirs.get("fig", ".")
    out_tab = dirs.get("tables", dirs.get("tab", "./tables"))  # tolerate 'tab' legacy key

    # Control randomness to make results reproducible across runs.
    rng = np.random.default_rng(seed)

    # ---------- Test 12: Histograms (z_disc) ----------
    tno, name = 12, "Appendix — Histograms (z_disc)"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 12, "hist_z_disc")
        col = "z_disc" if "z_disc" in train_df.columns else "disc"
        vals = train_df[col].to_numpy(dtype=float)
        _hist(vals, bins=30, xlabel="z_disc", ylabel="Count (samples)", base=base)

        counts, edges = np.histogram(vals, bins=30)
        df_tab = pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "count": counts})
        # Save a tabular dataset to disk in CSV format.
        df_tab.to_csv(_tab_base(out_tab, 12, "hist_z_disc"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 13: Histograms (z_clarity) ----------
    tno, name = 13, "Appendix — Histograms (z_clarity)"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 13, "hist_z_clarity")
        col = "z_clarity" if "z_clarity" in train_df.columns else "clarity"
        vals = train_df[col].to_numpy(dtype=float)
        _hist(vals, bins=30, xlabel="z_clarity", ylabel="Count (samples)", base=base)

        counts, edges = np.histogram(vals, bins=30)
        df_tab = pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "count": counts})
        # Save a tabular dataset to disk in CSV format.
        df_tab.to_csv(_tab_base(out_tab, 13, "hist_z_clarity"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 14: Histograms (z_len_tokens) ----------
    tno, name = 14, "Appendix — Histograms (z_len_tokens)"
    try:
        if "z_len_tokens" in train_df.columns:
            t0 = time.time(); _log_start(tno, name)
            # Build a canonical figure path labeled by number and name.
            base = _fig_base(out_fig, 14, "hist_z_len_tokens")
            vals = train_df["z_len_tokens"].to_numpy(dtype=float)
            _hist(vals, bins=30, xlabel="z_len_tokens", ylabel="Count (samples)", base=base)
            counts, edges = np.histogram(vals, bins=30)
            pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "count": counts}) \
              .to_csv(_tab_base(out_tab, 14, "hist_z_len_tokens"), index=False)
            _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 15: VIF (z_disc, z_clarity, z_len_tokens, z_len_chars) ----------
    tno, name = 15, "Appendix — VIF"
    try:
        t0 = time.time(); _log_start(tno, name)
        feats = _ensure_columns(train_df, ["z_disc","z_clarity","z_len_tokens","z_len_chars"])
        # Normalize values to a NumPy array and a consistent dtype.
        X = train_df[feats].astype(float).to_numpy()
        # Add intercept for VIF computation convention
        Xw = np.column_stack([np.ones(X.shape[0]), X])
        # Use statistical helpers to compute derived quantities.
        from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
        vif_vals = []
        for j in range(1, Xw.shape[1]):  # skip intercept
            vif_vals.append(vif(Xw, j))
        tab = pd.DataFrame({"feature": feats, "vif": vif_vals})
        # Save a tabular dataset to disk in CSV format.
        tab.to_csv(_tab_base(out_tab, 15, "vif"), index=False)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 15, "vif")
        _bar(tab["feature"].tolist(), tab["vif"].to_numpy(), xlabel="Feature", ylabel="VIF", base=base, rotate_xticks=True)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 16: Bootstrap unique counts (workers) ----------
    tno, name = 16, "Appendix — Bootstrap unique workers"
    try:
        t0 = time.time(); _log_start(tno, name)
        wcol = _worker_col(train_df)
        if wcol is None:
            # construct single cluster id to avoid failure
            w_ser = pd.Series(np.zeros(len(train_df), dtype=int))
        else:
            # Normalize values to a NumPy array and a consistent dtype.
            w_ser = train_df[wcol].astype("string")
        groups = w_ser.astype("category").cat.codes.to_numpy()
        uniq_groups = np.unique(groups)
        # Control randomness to make results reproducible across runs.
        B = 400  # moderate for speed; reproducible via seed
        uniq_oob = []
        for b in range(B):
            take = rng.choice(uniq_groups, size=uniq_groups.size, replace=True)
            take_set = set(take.tolist())
            oob = [g for g in uniq_groups if g not in take_set]
            uniq_oob.append(len(oob))
        # Prepare repeated evaluations to quantify variability (details abstracted).
        base = _fig_base(out_fig, 16, "bootstrap_unique")
        # Normalize values to a NumPy array and a consistent dtype.
        _line(np.arange(1, B+1), np.asarray(uniq_oob, dtype=float), xlabel="bootstrap", ylabel="OOB unique workers", base=base, use_markers=False, linewidth=0.8)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"replicate": np.arange(1, B+1), "uniq_oob": uniq_oob}).to_csv(_tab_base(out_tab, 16, "bootstrap_unique"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 17: Clarity/cost weighting sensitivity (BIC vs w_clarity) ----------
    tno, name = 17, "Appendix — Weight sensitivity (BIC vs w_clarity)"
    try:
        t0 = time.time(); _log_start(tno, name)
        feats_base = _ensure_columns(train_df, ["z_disc"])
        has_clarity = "z_clarity" in train_df.columns
        if not has_clarity:
            raise RuntimeError("z_clarity not found in train_df")
        ytr = train_df["y"].to_numpy(dtype=float)
        # Generate evenly spaced coordinates for plotting or bin edges.
        ws = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, ..., 1.0
        bics = []
        for w in ws:
            # Normalize values to a NumPy array and a consistent dtype.
            Xdf = pd.DataFrame({"const": 1.0, "z_disc": train_df["z_disc"].astype(float).to_numpy(),
                                "z_clarity_w": (w * train_df["z_clarity"].astype(float).to_numpy())})
            res = sm.GLM(ytr, Xdf, family=sm.families.Binomial()).fit()
            bics.append(bic_llf(res))
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 17, "weight_sensitivity")
        # Normalize values to a NumPy array and a consistent dtype.
        _line(ws, np.asarray(bics), xlabel="w_clarity", ylabel="BIC (LLF-based)", base=base, use_markers=True)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"w_clarity": ws, "bic": bics}).to_csv(_tab_base(out_tab, 17, "weight_sensitivity"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 18: Model competition (logit vs probit) ----------
    tno, name = 18, "Appendix — Model competition (logit vs probit)"
    try:
        t0 = time.time(); _log_start(tno, name)
        feats = _ensure_columns(train_df, ["z_disc","z_clarity","z_len_tokens","z_len_chars"])
        if not feats:
            # Prepare or derive feature columns for subsequent steps.
            raise RuntimeError("No features found for model competition")
        # Normalize values to a NumPy array and a consistent dtype.
        Xtr = sm.add_constant(train_df[feats].astype(float))
        ytr = train_df["y"].to_numpy(dtype=float)
        # Normalize values to a NumPy array and a consistent dtype.
        Xte = sm.add_constant(test_df[feats].astype(float), has_constant='add')
        yte = test_df["y"].to_numpy(dtype=int)

        # logit
        res_logit = sm.GLM(ytr, Xtr, family=sm.families.Binomial(link=sm.families.links.Logit())).fit()
        p_logit = res_logit.predict(Xte)
        ll_logit = float(log_loss(yte, p_logit, labels=[0,1]))
        br_logit = float(brier_score_loss(yte, p_logit))
        # Prepare a ROC-style view relating false positive and true positive rates.
        fpr, tpr, _ = roc_curve(yte, p_logit); auc_logit = float(auc(fpr, tpr))

        # probit
        res_probit = sm.GLM(ytr, Xtr, family=sm.families.Binomial(link=sm.families.links.Probit())).fit()
        p_probit = res_probit.predict(Xte)
        ll_probit = float(log_loss(yte, p_probit, labels=[0,1]))
        br_probit = float(brier_score_loss(yte, p_probit))
        # Prepare a ROC-style view relating false positive and true positive rates.
        fpr2, tpr2, _ = roc_curve(yte, p_probit); auc_probit = float(auc(fpr2, tpr2))

        tab = pd.DataFrame({
            "model": ["logit","probit"],
            "log_loss": [ll_logit, ll_probit],
            "brier": [br_logit, br_probit],
            "auc": [auc_logit, auc_probit],
        })
        # Save a tabular dataset to disk in CSV format.
        tab.to_csv(_tab_base(out_tab, 18, "model_competition"), index=False)

        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 18, "model_competition")
        _bar(["logit","probit"], np.array([auc_logit, auc_probit]), xlabel="Link", ylabel="AUC", base=base, rotate_xticks=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 19: ROC curve (use provided y_test, p_test) ----------
    tno, name = 19, "Appendix — ROC curve & AUC"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Normalize values to a NumPy array and a consistent dtype.
        fpr, tpr, _ = roc_curve(y_test.astype(int), p_test.astype(float))
        A = float(auc(fpr, tpr))
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 19, "roc_curve")
        # Set up a fresh figure and axes for plotting (no style assumptions).
        fig, ax = plt.subplots(figsize=(5,4))
        # Draw a line series to visualize the central tendency.
        ax.plot(fpr, tpr, "-", linewidth=1.6)
        ax.plot([0,1],[0,1],"--", linewidth=1.0)
        # Label the horizontal axis for clarity.
        ax.set_xlabel("FPR")
        # Label the vertical axis for clarity.
        ax.set_ylabel("TPR")
        # Light grid for readability; does not affect data.
        ax.grid(alpha=0.3)
        _save_fig(fig, base)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(_tab_base(out_tab, 19, "roc_auc"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 20: Predicted probability histogram ----------
    tno, name = 20, "Appendix — Predicted probability histogram"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 20, "predprob_hist")
        # Normalize values to a NumPy array and a consistent dtype.
        _hist(p_test.astype(float), bins=20, xlabel="Predicted probability", ylabel="Count (samples)", base=base)
        counts, edges = np.histogram(p_test.astype(float), bins=20)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "count": counts}).to_csv(_tab_base(out_tab, 20, "predprob_hist"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 21: Calibration by bins (equal-width) ----------
    tno, name = 21, "Appendix — Calibration by bins (equal-width)"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Generate evenly spaced coordinates for plotting or bin edges.
        bins = np.linspace(0.0, 1.0, 11)
        # Normalize values to a NumPy array and a consistent dtype.
        ece, mce, recs = ece_mce_bins(p_test.astype(float), y_test.astype(int), bins)
        df = pd.DataFrame(recs, columns=["bin","n","conf","acc","gap"])
        df["center"] = 0.5*(bins[df["bin"].values-1] + bins[df["bin"].values])
        # Save a tabular dataset to disk in CSV format.
        df.to_csv(_tab_base(out_tab, 21, "calibration_bins_equal_width"), index=False)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 21, "conf_hist_bins")
        _bar([str(int(b)) for b in df["bin"].to_numpy()], df["n"].to_numpy(dtype=float),
             xlabel="Bin", ylabel="Count (samples)", base=base)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 22: Calibration gap by bins (equal-width) ----------
    tno, name = 22, "Appendix — Calibration gap (equal-width)"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Generate evenly spaced coordinates for plotting or bin edges.
        bins = np.linspace(0.0, 1.0, 11)
        # Normalize values to a NumPy array and a consistent dtype.
        ece, mce, recs = ece_mce_bins(p_test.astype(float), y_test.astype(int), bins)
        df = pd.DataFrame(recs, columns=["bin","n","conf","acc","gap"])
        df["center"] = 0.5*(bins[df["bin"].values-1] + bins[df["bin"].values])
        # Save a tabular dataset to disk in CSV format.
        df.to_csv(_tab_base(out_tab, 22, "calibration_gap_equal_width"), index=False)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 22, "calib_gap_by_bin")
        _line(df["center"].to_numpy(dtype=float), df["gap"].to_numpy(dtype=float),
              xlabel="Bin", ylabel="[confidence - accuracy]", base=base, use_markers=True)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 23: Hausman–McFadden proxy (restricted vs full) ----------
    tno, name = 23, "Appendix — HM proxy (restricted vs full)"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Restricted: const + z_disc
        ytr = train_df["y"].to_numpy(dtype=float)
        # Normalize values to a NumPy array and a consistent dtype.
        Xr = sm.add_constant(train_df[_ensure_columns(train_df, ["z_disc"])].astype(float))
        resR = sm.GLM(ytr, Xr, family=sm.families.Binomial()).fit()

        # Full: const + z_disc + z_clarity + (optionally) lengths
        featsF = _ensure_columns(train_df, ["z_disc","z_clarity","z_len_tokens","z_len_chars"])
        # Normalize values to a NumPy array and a consistent dtype.
        Xf = sm.add_constant(train_df[featsF].astype(float))
        resF = sm.GLM(ytr, Xf, family=sm.families.Binomial()).fit()

        # Align by names
        idx = list(resR.params.index)  # order in restricted
        beta_r = resR.params.loc[idx].to_numpy()
        cov_r  = resR.cov_params().loc[idx, idx].to_numpy()

        # Some names (like "const") may be "const" or "const" already; ensure present
        beta_f = resF.params.loc[idx].to_numpy()
        cov_f  = resF.cov_params().loc[idx, idx].to_numpy()

        hm_stat, hm_df, hm_p = hm_statistic(beta_r, cov_r, beta_f, cov_f)

        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 23, "hm_stat")
        _bar(["HM_stat"], np.array([hm_stat], dtype=float), xlabel="", ylabel="Statistic", base=base)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"stat":[hm_stat], "df":[hm_df], "p":[hm_p]}).to_csv(_tab_base(out_tab, 23, "hm_stat"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 24: Parameter recovery (synthetic; logit DGP) ----------
    tno, name = 24, "Appendix — Parameter recovery (synthetic)"
    try:
        t0 = time.time(); _log_start(tno, name)
        n = 300
        Xsm = sm.add_constant(rng.normal(size=(n, 3)))
        beta_true = np.array([0.5, -0.8, 1.2, -0.3])  # const, x1, x2, x3
        z = Xsm @ beta_true
        p = 1.0 / (1.0 + np.exp(-z))
        # Normalize values to a NumPy array and a consistent dtype.
        y = (rng.random(n) < p).astype(float)
        res = sm.GLM(y, Xsm, family=sm.families.Binomial()).fit()
        # Normalize values to a NumPy array and a consistent dtype.
        est = np.asarray(res.params, dtype=float)
        # Bound values to stay within a numerically safe interval.
        se  = np.sqrt(np.clip(np.diag(res.cov_params()), 0.0, np.inf))
        df = pd.DataFrame({"term": ["const","x1","x2","x3"],
                           "true": beta_true, "est": est, "se": se})
        # Save a tabular dataset to disk in CSV format.
        df.to_csv(_tab_base(out_tab, 24, "param_recovery"), index=False)
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 24, "param_recovery")
        _line(np.arange(len(est)), est, xlabel="Parameter index", ylabel="Estimated coefficient", base=base, use_markers=True)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 25: Model recovery counts (synthetic; logit vs probit) ----------
    tno, name = 25, "Appendix — Model recovery counts (synthetic)"
    try:
        t0 = time.time(); _log_start(tno, name)
        R = 50
        n = 200
        wins = {"L|L":0, "P|L":0, "L|P":0, "P|P":0}  # fit|true
        for r in range(R):
            Xsm = sm.add_constant(rng.normal(size=(n, 3)))
            beta = np.array([0.5, -0.6, 1.0, -0.2])
            # choose DGP
            if r % 2 == 0:  # logit DGP
                # Normalize values to a NumPy array and a consistent dtype.
                z = Xsm @ beta; p = 1/(1+np.exp(-z)); y = (rng.random(n) < p).astype(float); dgp = "L"
            else:           # probit DGP
                from scipy.stats import norm
                # Normalize values to a NumPy array and a consistent dtype.
                z = Xsm @ beta; p = norm.cdf(z); y = (rng.random(n) < p).astype(float); dgp = "P"
            # fit both
            resL = sm.GLM(y, Xsm, family=sm.families.Binomial(link=sm.families.links.Logit())).fit()
            resP = sm.GLM(y, Xsm, family=sm.families.Binomial(link=sm.families.links.Probit())).fit()
            llL = -resL.deviance/2.0; llP = -resP.deviance/2.0  # GLM binomial LLF proxy
            if llL >= llP: wins[f"L|{dgp}"] += 1
            else:          wins[f"P|{dgp}"] += 1
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 25, "model_recovery_counts")
        _bar(list(wins.keys()), np.array(list(wins.values()), dtype=float), xlabel="fit|true", ylabel="Count", base=base, rotate_xticks=False)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"pair": list(wins.keys()), "count": list(wins.values())}).to_csv(_tab_base(out_tab, 25, "model_recovery_counts"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 26: Split-half stability (disc coefficient) ----------
    tno, name = 26, "Appendix — Split-half stability"
    try:
        t0 = time.time(); _log_start(tno, name)
        feats = _ensure_columns(train_df, ["z_disc","z_clarity","z_len_tokens","z_len_chars"])
        if "z_disc" not in feats:
            feats = ["z_disc"]
        ytr = train_df["y"].to_numpy(dtype=float)
        # Normalize values to a NumPy array and a consistent dtype.
        Xfull = sm.add_constant(train_df[feats].astype(float))
        n = len(train_df)
        K = 10
        bA = []; bB = []
        for k in range(K):
            idx = rng.permutation(n)
            A, B = idx[:n//2], idx[n//2:]
            resA = sm.GLM(ytr[A], Xfull.iloc[A], family=sm.families.Binomial()).fit()
            resB = sm.GLM(ytr[B], Xfull.iloc[B], family=sm.families.Binomial()).fit()
            # take disc coefficient if present, else const
            term = "z_disc" if "z_disc" in Xfull.columns else Xfull.columns[1]
            bA.append(float(resA.params[term]))
            bB.append(float(resB.params[term]))
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 26, "split_half_stability")
        _scatter(np.array(bA, dtype=float), np.array(bB, dtype=float), xlabel="bA", ylabel="bB", base=base)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"bA": bA, "bB": bB}).to_csv(_tab_base(out_tab, 26, "split_half_stability"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 27: Condition intercepts (with disc control) ----------
    tno, name = 27, "Appendix — Condition intercepts"
    try:
        if "condition" in train_df.columns:
            t0 = time.time(); _log_start(tno, name)
            # Build design: const + z_disc + dummies for condition (drop first)
            ytr = train_df["y"].to_numpy(dtype=float)
            disc_col = "z_disc" if "z_disc" in train_df.columns else "disc"
            X = pd.get_dummies(train_df[["condition"]], drop_first=True)
            # Normalize values to a NumPy array and a consistent dtype.
            X.insert(0, disc_col, train_df[disc_col].astype(float))
            X = sm.add_constant(X.astype(float))
            res = sm.GLM(ytr, X, family=sm.families.Binomial()).fit()
            # build tidy
            est = res.params.drop(index=[c for c in res.params.index if c.startswith("const")], errors="ignore")
            terms = est.index.tolist(); vals = est.to_numpy(dtype=float)
            # Build a canonical figure path labeled by number and name.
            base = _fig_base(out_fig, 27, "condition_intercepts")
            _bar(terms, vals, xlabel="Term", ylabel="Coefficient (log-odds)", base=base, rotate_xticks=True)
            # full table
            # Save a tabular dataset to disk in CSV format.
            pd.DataFrame({"term": res.params.index, "coef": res.params.values}).to_csv(_tab_base(out_tab, 27, "condition_intercepts"), index=False)
            _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 28: Toy mapping alpha→slope ----------
    tno, name = 28, "Appendix — Toy mapping (alpha→slope)"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Generate evenly spaced coordinates for plotting or bin edges.
        alpha = np.linspace(0.1, 5.0, 30)
        slope = alpha.copy()  # identity in this toy
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 28, "alpha_slope_toy")
        _line(alpha, slope, xlabel="alpha", ylabel="slope", base=base, use_markers=True)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"alpha": alpha, "slope": slope}).to_csv(_tab_base(out_tab, 28, "alpha_slope_toy"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

    # ---------- Test 29: A1 correlation detail ----------
    tno, name = 29, "Appendix — A1 correlation detail"
    try:
        t0 = time.time(); _log_start(tno, name)
        # Combine train+test
        col = "z_disc" if "z_disc" in train_df.columns else "disc"
        # Stack or combine multiple tables along rows or columns.
        z_all = pd.concat([train_df[col], test_df[col]], axis=0).to_numpy(dtype=float)
        y_all = pd.concat([train_df["y"], test_df["y"]], axis=0).to_numpy(dtype=float)
        r = float(np.corrcoef(np.abs(z_all), y_all)[0,1])
        # Build a canonical figure path labeled by number and name.
        base = _fig_base(out_fig, 29, "a1_corr_detail")
        _bar(["|r|"], np.array([abs(r)], dtype=float), xlabel="|r|", ylabel="Value", base=base)
        # Save a tabular dataset to disk in CSV format.
        pd.DataFrame({"r_abs":[abs(r)]}).to_csv(_tab_base(out_tab, 29, "a1_corr_detail"), index=False)
        _log_end(tno, name, t0)
    except Exception as e:
        _log_error(tno, name, e)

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
from sklearn.preprocessing import StandardScaler

COLUMNS = ["gameid","clkTime","roundNum","condition","clickStatus",
           "clickColH","clickColS","clickColL","clickLocS","clickLocL",
           "alt1Status","alt1ColH","alt1ColS","alt1ColL","alt1LocS","alt1LocL",
           "alt2Status","alt2ColH","alt2ColS","alt2ColL","alt2LocS","alt2LocL",
           "targetD1Diff","targetD2Diff","D1D2Diff","outcome","msgTime","role","contents",
           "workerid_uniq","numOutcome","numRawWords","numRawChars","numCleanChars","numCleanWords","source"]

def load_csv(path: str) -> pd.DataFrame:
    # Load a tabular dataset from disk into a DataFrame.
    df = pd.read_csv(path, low_memory=False)
    # Keep only known columns (if file has extra)
    for c in COLUMNS:
        if c not in df.columns:
            # tolerates missing ones; many tests use a subset
            pass
    return df

# Prepare or derive feature columns for subsequent steps.
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Outcome y
    if "outcome" in out.columns:
        # Normalize values to a NumPy array and a consistent dtype.
        y = pd.to_numeric(out["outcome"], errors="coerce").fillna(0.0).astype(float)
        # Many CiC rows are speaker messages; outcome recorded on listener
        # Clip to {0,1}
        # Normalize values to a NumPy array and a consistent dtype.
        y = (y > 0).astype(int)
        out["y"] = y
    elif "clickStatus" in out.columns:
        # Normalize values to a NumPy array and a consistent dtype.
        out["y"] = pd.to_numeric(out["clickStatus"], errors="coerce").fillna(0.0).astype(int)
    else:
        raise ValueError("Neither 'outcome' nor 'clickStatus' is present to form labels.")

    # Worker and condition
    if "workerid_uniq" in out.columns:
        # Normalize values to a NumPy array and a consistent dtype.
        out["workerid_uniq"] = out["workerid_uniq"].astype(str)
    else:
        out["workerid_uniq"] = "unknown"

    if "condition" in out.columns:
        # Normalize values to a NumPy array and a consistent dtype.
        out["condition"] = out["condition"].astype(str)
    else:
        out["condition"] = "unknown"

    # Discriminability
    d1d2 = pd.to_numeric(out.get("D1D2Diff", np.nan), errors="coerce")
    t1 = pd.to_numeric(out.get("targetD1Diff", np.nan), errors="coerce")
    t2 = pd.to_numeric(out.get("targetD2Diff", np.nan), errors="coerce")
    disc = d1d2.copy()
    # If D1D2Diff missing, fallback
    disc = disc.where(~disc.isna(), t1 - t2)
    out["disc"] = pd.to_numeric(disc, errors="coerce")

    # Clarity aggregate (larger = more clear)
    clarity = 0.5*(np.abs(pd.to_numeric(out.get("targetD1Diff", np.nan), errors="coerce")) +
               np.abs(pd.to_numeric(out.get("targetD2Diff", np.nan), errors="coerce")))
    out["clarity"] = pd.to_numeric(clarity, errors="coerce")

    # Length proxies
    out["len_tokens"] = pd.to_numeric(out.get("numCleanWords", np.nan), errors="coerce")
    out["len_chars"]  = pd.to_numeric(out.get("numCleanChars", np.nan), errors="coerce")

    return out

def clean_nonfinite(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for c in cols:
        arr = pd.to_numeric(df[c], errors="coerce")
        mask &= np.isfinite(arr.to_numpy())
    # Flatten the index back into columns for a clean result.
    return df.loc[mask].reset_index(drop=True)

# Control randomness to make results reproducible across runs.
def worker_disjoint_split(df: pd.DataFrame, test_size: float = 0.20, seed: int = 0):
    rng = np.random.default_rng(int(seed))
    # Normalize values to a NumPy array and a consistent dtype.
    workers = np.array(sorted(df["workerid_uniq"].astype(str).unique()))
    W = workers.size
    perm = rng.permutation(W)
    test_W = max(1, int(round(W * test_size)))
    test_workers = set(workers[perm[:test_W]])
    # Normalize values to a NumPy array and a consistent dtype.
    test_mask = df["workerid_uniq"].astype(str).isin(test_workers).to_numpy()
    train_mask = ~test_mask
    return train_mask, test_mask

def standardize_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]):
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train = scaler.fit_transform(train_df[cols].to_numpy(dtype=float))
    X_test  = scaler.transform(test_df[cols].to_numpy(dtype=float))
    # attach z_*
    train_out = train_df.copy()
    test_out = test_df.copy()
    for j, c in enumerate(cols):
        train_out[f"z_{c}"] = X_train[:, j]
        test_out[f"z_{c}"]  = X_test[:, j]
    return train_out, test_out, scaler
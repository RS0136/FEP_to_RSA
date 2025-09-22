# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================

import os, numpy as np, pandas as pd

# Ensure the target directory exists before writing files.
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# Build a canonical figure path labeled by number and name.
def fig_base(out_dir: str, num: int, name: str) -> str:
    # Figure numbering policy:
    # - Certain original numbers are skipped and not emitted.
    # - Remaining figures are compactly renumbered (no gaps) for filenames.
    _skip = [5, 23, 29]
    if num in _skip:
        return None
    # Compute compact index by subtracting count of skipped numbers smaller than `num`.
    shift = sum(1 for s in _skip if s < num)
    renum = num - shift
    ensure_dir(out_dir)
    return os.path.join(out_dir, f"Fig_{renum:02d}_{name}")
# Build a canonical table path labeled by number and name.
def tab_path(out_dir: str, num: int, name: str) -> str:
    # Combine columns from another table using its index alignment.
    ensure_dir(out_dir); return os.path.join(out_dir, f"Table_{num:02d}_{name}.csv")

# Save a tabular dataset to disk in CSV format.
def save_df(df: pd.DataFrame, path: str):
    # Ensure the target directory exists before writing files.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Save a tabular dataset to disk in CSV format.
    df.to_csv(path, index=False)

def coerce_numeric(s):
    return pd.to_numeric(s, errors="coerce")
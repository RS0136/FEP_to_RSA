# fep_to_rsa

*A small, reproducible analysis pipeline that connects FEP‑inspired features to RSA‑style choice predictions, with calibration and a confirm‑then‑commit (two‑stage) policy evaluation.*

## Repository layout

```
fep_to_rsa/
  src/
    main.py                # CLI entry point (`python -m fep_to_rsa.src.main`)
    pipeline.py            # Main end-to-end pipeline (core figures & tables)
    pipeline_APPENDIX.py   # Additional / appendix-style analyses
    features.py            # Feature engineering, group split, z-scoring
    plotting.py            # Minimal Matplotlib helpers (PNG/PDF)
    stats_helpers.py       # GLM, cluster-robust SE, LR tests, BCa bootstrap
    stats.py, progress.py, utils.py  # Utilities
  output/
    fig/                   # Fig_01 ... Fig_26 (PNG/PDF)
    tables/                # Table_01 ... Table_29 (CSV)
```

---

## Installation

Tested with Python 3.10+.

```bash
# (Recommended) use a fresh virtual environment
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scriptsctivate

# Install dependencies
pip install -U pip
pip install numpy pandas scipy scikit-learn statsmodels matplotlib
```

> Matplotlib runs headless via `Agg`. No GUI backend is required.

---

## Quick start

The pipeline auto‑resolves `filteredCorpus.csv` if placed in the project (or provide `--input`):

```bash
# From the repository root
python -m fep_to_rsa.src.main   --input /path/to/filteredCorpus.csv   --output ./output   --seed 0   --n_jobs 1
```

- `--seed`: full‑run reproducibility (also used to deterministically seed bootstrap).
- `--n_jobs`: parallelism for bootstrap steps (uses standard libraries / process pools).

Outputs are written to:

- Figures: `output/fig/Fig_##_*.png` (and `.pdf`)
- Tables:  `output/tables/Table_##_*.csv`

---

## Input data schema (minimum)

The pipeline expects a flat CSV (commonly named `filteredCorpus.csv`). Full column lists are documented in `src/features.py`, but the *essential* fields are:

- **Outcome (binary)**: one of `numOutcome` or `outcome` (numeric or convertible to {0,1} / {False,True} / {no,yes} / {incorrect,correct}, etc.).  
  The code is robust to common boolean string variants.
- **Grouping key**: `workerid_uniq` (string) — used for group‑wise train/test split and cluster‑robust SE.
- **Condition label**: `condition` (e.g., `close`, `far`, `split`).
- **Feature sources**:
  - Discriminability: columns such as `D1D2Diff`, `targetD1Diff`, `targetD2Diff`.
  - Length features: `numCleanWords` / `numCleanChars` (falls back to raw counts if clean counts are unavailable).

> The pipeline constructs standardized features `z_disc`, `z_clarity`, `z_len_tokens`, `z_len_chars` and masks non‑finite values before modeling.

---

## What gets produced

**Core (main pipeline):**

- **Condition overview:** `Fig_01_condition_overview.png`, `Table_01_condition_overview.csv`
- **Stepwise BIC:** `Fig_02_stepwise_bic.png`, `Table_02_stepwise_bic.csv`
- **Cluster‑robust GLM coefficients:** `Fig_03_glm_coefficients_clustered.png`, `Table_03_glm_coeffs_clustered.csv`
- **Assumption checks (A1–A5 summary):** `Fig_04_assumption_tests.png`, `Table_04_assumption_tests.csv`
- **Hold‑out metrics (+BCa CI):** `Fig_05_holdout_metrics.png`, `Table_06_holdout_metrics*.csv`
- **Calibration (equal‑width / equal‑freq):** `Figs_06–07`, `Tables_07–08`
- **Two‑stage policy (q):** `Figs_08–10`, `Tables_09–11`

**Diagnostics & appendix‑style:**

- Feature distributions & VIF: `Figs_11–15`, `Tables_12–15`
- Bootstrap uniqueness / weighting sensitivity: `Figs_15–16`, `Tables_16–17`
- Model competition (logit vs probit): `Fig_17`, `Table_18`
- ROC / conf / calibration bins & gaps: `Figs_18–21`, `Tables_19–22`
- Recovery & stability: `Figs_22–24`, `Tables_24–26`
- Condition intercepts, α–slope toy, A1 correlation: `Figs_25–26`, `Tables_27–29`

All artifacts live under `output/fig/` and `output/tables/`.

---

## Methods (short notes)

- **Modeling:** Logistic GLM with cluster‑robust SE at the worker level. A probit variant is included for comparison.
- **Selection:** Stepwise BIC across nested feature sets: `disc` → `+clarity` → `+len_tokens` → `+len_chars`.
- **Split:** GroupShuffleSplit by `workerid_uniq` (i.e., all rows of a worker go to either train or test).
- **Calibration:** ECE/MCE via equal‑width and equal‑frequency bins; visualizations saved to `output/fig`.
- **Uncertainty:** **Bias‑corrected and accelerated (BCa)** bootstrap (e.g., B=400) for key metrics.
- **Two‑stage policy:** Threshold *q* over predictive confidence to produce (i) accept rate, (ii) log‑loss on accepted set, and (iii) coverage‑weighted net gain (nats). This supports a “confirm → commit” workflow.

---

## Reproducibility

- Use `--seed` (default 0) for deterministic data splitting and bootstrap seeding.
- Numeric processing is based on NumPy/Pandas; plotting uses a fixed, minimal Matplotlib configuration (`Agg` backend).
- The repository includes **frozen outputs** so results can be inspected without re‑running.

---

## Known notes & tips

- **AUC vs ROC artifacts:** The hold‑out AUC reported in `Table_06` (~0.694) may differ from the AUC implied by `Table_19`/`Fig_18` because they operate on different slices (e.g., aggregation levels or evaluation sets). When comparing, ensure both use the **same split/aggregation**.
- **Multicollinearity:** `len_tokens` vs `len_chars` are highly collinear (VIF ~10). Prefer one of them. BIC supports including `len_tokens` and excluding `len_chars`.

---

## References

- Monroe, W., Hawkins, R. X. D., Goodman, N. D., & Potts, C. (2017). *Colors in Context: A pragmatic neural model for grounded language understanding.* **TACL**.  
- Colors in Context (CiC) dataset/homepage (for data background).  

> Please adapt or expand this section to match your manuscript/preprint.

---

### Acknowledgements

This codebase uses NumPy, Pandas, SciPy, scikit‑learn, statsmodels, and Matplotlib.

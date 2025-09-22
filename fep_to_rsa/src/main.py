# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================

# Define and parse command-line options for reproducible runs.
import argparse
from .pipeline import run_all

def main():
    # Define and parse command-line options for reproducible runs.
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, default=None, help="Path to filteredCorpus.csv (default: auto-resolve)")
    p.add_argument("--output", type=str, default="./output", help="Output directory (default: ./output)")
    # Control randomness to make results reproducible across runs.
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_jobs", type=int, default=1)
    args = p.parse_args()
    # Control randomness to make results reproducible across runs.
    run_all(args.input, args.output, seed=args.seed, n_jobs=args.n_jobs)

# Script entry point: enable running this module directly.
if __name__ == "__main__":
    main()
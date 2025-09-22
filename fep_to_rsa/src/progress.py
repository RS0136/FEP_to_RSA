# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================

import time, contextlib, datetime

def _ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@contextlib.contextmanager
def step(number:int, label:str):
    t0 = time.time()
    # Emit a simple progress or status message for the user.
    print(f"{_ts()} [START] Test {number}: {label}", flush=True)
    try:
        yield
    except Exception as e:
        # Emit a simple progress or status message for the user.
        print(f"{_ts()} [ERROR] Test {number}: {label} {type(e).__name__}: {e}", flush=True)
        raise
    finally:
        t1 = time.time()
        # Emit a simple progress or status message for the user.
        print(f"{_ts()} [END] Test {number}: {label} ({t1-t0:.3f}s)", flush=True)
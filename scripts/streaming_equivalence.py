"""Component-level stream-vs-batch equivalence harness (per external
review): compares a streaming (incremental, .update(x)-per-point)
implementation's output against the frozen golden traces
(frozen_oracle/golden_traces_s1.parquet) column-by-column and
step-by-step, not just the final score -- so a discrepancy is
localizable to a specific feature/stage rather than "something, somewhere
in the pipeline, disagrees."

Every component's streaming port should get its own `check_<name>`
function here, called against the same golden series, before being wired
into model/structural_break.py's real train()/infer().
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GOLDEN_PATH = Path("frozen_oracle/golden_traces_s1.parquet")
# 1e-9/1e-6 is the aspirational (bit-exact-ish) default; some columns carry
# an irreducible ~1e-7 floating-point noise floor from AR coefficient
# arithmetic (Python sum() vs lstsq's internal summation order for the
# frozen oracle -- traced and confirmed genuine numerical noise, not a
# logic bug, in scripts/verify_whitening.py). Pass a looser atol per call
# for a column known to carry that noise; do not loosen the global default,
# since 1e-9/1e-6 is what actually caught the two real bugs found so far
# (CUSUM seeding, dtype promotion).
ATOL = 1e-9
RTOL = 1e-6


def load_golden() -> pd.DataFrame:
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"{GOLDEN_PATH} missing -- run scripts/freeze_oracle.py first")
    return pd.read_parquet(GOLDEN_PATH)


def compare_column(streaming_values: np.ndarray, golden_values: np.ndarray, name: str,
                    sid, atol: float = ATOL, rtol: float = RTOL) -> dict:
    """Returns a report dict; does not raise, so a full sweep can collect
    every discrepancy instead of stopping at the first one."""
    diff = np.abs(streaming_values - golden_values)
    tol = atol + rtol * np.abs(golden_values)
    bad = diff > tol
    n_bad = int(bad.sum())
    first_bad_idx = int(np.argmax(bad)) if n_bad else None
    return {
        "series": sid,
        "column": name,
        "n_points": len(golden_values),
        "n_mismatched": n_bad,
        "first_mismatch_step": first_bad_idx,
        "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
        "ok": n_bad == 0,
    }


def run_check(streaming_fn, column_names: list[str], golden: pd.DataFrame | None = None,
              series_ids: list | None = None, verbose: bool = True,
              tolerances: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """`streaming_fn(sid)` must return a DataFrame indexed by `time` with
    (at least) `column_names` columns, built by actually driving a
    streaming/incremental implementation one point at a time -- not by
    calling the batch/research function again (that would trivially
    "pass" without testing anything). `tolerances` optionally overrides
    (atol, rtol) per column, for a column with a known, traced, bounded
    floating-point noise floor -- never as a blanket way to silence an
    unexplained mismatch."""
    golden = golden if golden is not None else load_golden()
    ids = series_ids if series_ids is not None else golden.index.get_level_values("id").unique()
    tolerances = tolerances or {}

    reports = []
    for sid in ids:
        golden_s = golden.xs(sid, level="id")
        streaming_s = streaming_fn(sid)
        streaming_s = streaming_s.reindex(golden_s.index)  # align on time index

        for col in column_names:
            atol, rtol = tolerances.get(col, (ATOL, RTOL))
            report = compare_column(streaming_s[col].values, golden_s[col].values, col, sid, atol=atol, rtol=rtol)
            reports.append(report)
            if verbose and not report["ok"]:
                print(f"  MISMATCH series={sid} col={col}: {report['n_mismatched']}/{report['n_points']} "
                      f"pts differ, first at step {report['first_mismatch_step']}, "
                      f"max_abs_diff={report['max_abs_diff']:.2e}")

    report_df = pd.DataFrame(reports)
    n_fail = (~report_df["ok"]).sum()
    print(f"\n{'PASS' if n_fail == 0 else 'FAIL'}: {len(report_df) - n_fail}/{len(report_df)} "
          f"(series x column) checks passed")
    return report_df

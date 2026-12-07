"""Phase 0 -- generic feature-matrix safety assertions. Added directly
in response to the Stage 1.5 incident (docs/preprocessing_results.md):
a silent indexing bug produced an all-zeros feature matrix across
5,036,517 rows and 30 columns with no error, no warning -- caught only
because a human happened to print .describe() by hand. This module
makes that class of failure impossible to miss again: run
check_feature_matrix() on every generated matrix BEFORE any model
training.
"""
import numpy as np
import pandas as pd


class FeatureMatrixError(Exception):
    pass


def check_feature_matrix(df: pd.DataFrame, name: str = "matrix", raise_on_fail: bool = True,
                          fillna_mask: pd.DataFrame | None = None) -> dict:
    """fillna_mask: optional boolean DataFrame (same shape as df) marking
    which cells were filled by an upstream .fillna() call -- lets this
    check flag "suspiciously high fillna replacement" specifically,
    rather than conflating filled zeros with genuine zeros."""
    report = {}
    n_rows, n_cols = df.shape
    report["n_rows"], report["n_cols"] = n_rows, n_cols

    numeric = df.select_dtypes(include=[np.number])
    finite = np.isfinite(numeric.values)
    report["finite_fraction"] = float(finite.mean()) if numeric.size else float("nan")
    report["nonzero_fraction"] = float((numeric.values != 0).mean()) if numeric.size else float("nan")

    col_std = numeric.std()
    col_nunique = numeric.nunique()
    report["per_col_std"] = col_std
    report["per_col_nunique"] = col_nunique
    report["per_col_min"] = numeric.min()
    report["per_col_max"] = numeric.max()

    n_constant_cols = int((col_std.fillna(0) < 1e-12).sum())
    report["n_constant_cols"] = n_constant_cols
    report["frac_constant_cols"] = n_constant_cols / max(n_cols, 1)

    report["all_rows_zero"] = bool((numeric.values == 0).all()) if numeric.size else False
    report["all_variance_zero"] = bool((col_std.fillna(0) < 1e-12).all()) if n_cols else False

    if fillna_mask is not None:
        report["fillna_fraction"] = float(fillna_mask.values.mean())
    else:
        report["fillna_fraction"] = None

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(n_rows, size=min(5, n_rows), replace=False) if n_rows else []
    report["sample_rows"] = df.iloc[sample_idx] if len(sample_idx) else df.iloc[:0]

    failures = []
    if report["all_rows_zero"]:
        failures.append("ALL rows/values are exactly zero")
    if report["all_variance_zero"]:
        failures.append("ALL columns have ~zero variance (every column constant)")
    if report["frac_constant_cols"] > 0.9:
        failures.append(f"{report['frac_constant_cols']:.0%} of columns are constant (>90% threshold)")
    if report["finite_fraction"] < 0.5:
        failures.append(f"only {report['finite_fraction']:.1%} of values are finite")
    if fillna_mask is not None and report["fillna_fraction"] > 0.5:
        failures.append(f"{report['fillna_fraction']:.1%} of values were fillna-replaced (>50% threshold)")

    report["failures"] = failures
    report["passed"] = len(failures) == 0

    print(f"[safety check: {name}] shape={df.shape}  finite={report['finite_fraction']:.3f}  "
          f"nonzero={report['nonzero_fraction']:.3f}  constant_cols={n_constant_cols}/{n_cols}"
          + (f"  fillna={report['fillna_fraction']:.3f}" if fillna_mask is not None else ""))
    if not report["passed"]:
        print(f"[safety check: {name}] *** FAILED ***")
        for f in failures:
            print(f"    - {f}")
        print(f"    sample rows:\n{report['sample_rows']}")
        if raise_on_fail:
            raise FeatureMatrixError(f"{name}: " + "; ".join(failures))

    return report

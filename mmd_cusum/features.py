"""Derived features from the two MMD^2 streams (mmd_cusum/model.py):
current value, running max, and a CUSUM of evidence above a self-adapting
(expanding-median) baseline -- kept deliberately compact per the external
review's advice ("keep the experiment small... incremental ensemble/tree
value matters more than standalone AUC", echoing the BOCPD lesson)."""
import numpy as np
import pandas as pd

FEATURE_COLS = (
    ["mmd_marg", "mmd_marg_running_max", "mmd_marg_cusum"]
    + ["mmd_dep", "mmd_dep_running_max", "mmd_dep_cusum"]
)


def _derive(mmd2: np.ndarray, index, prefix: str) -> dict:
    s = pd.Series(mmd2, index=index)
    baseline = s.expanding(min_periods=1).median()
    excess = s - baseline
    acc = 0.0
    cusum_vals = np.empty(len(s))
    for i, v in enumerate(excess.values):
        acc = max(0.0, acc + v)
        cusum_vals[i] = acc
    return {
        prefix: s.values,
        f"{prefix}_running_max": s.expanding(min_periods=1).max().values,
        f"{prefix}_cusum": cusum_vals,
    }


def build_mmd_features(marg_mmd2: np.ndarray, dep_mmd2: np.ndarray, index) -> pd.DataFrame:
    feats = {}
    feats.update(_derive(marg_mmd2, index, "mmd_marg"))
    feats.update(_derive(dep_mmd2, index, "mmd_dep"))
    return pd.DataFrame(feats, index=index)[list(FEATURE_COLS)]

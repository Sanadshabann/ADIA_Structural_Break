"""Explicit scale-process features from the EWMA conditional-variance
model (whitening/ablation.py's `sigma_hat`), per an external review's
point: PIT-based normalization could be erasing genuine variance-break
evidence by construction (a scale change gets "absorbed" into the
whitened stream rather than showing up as an anomaly), so the tree should
also see the scale process itself, not just its whitened residual.

`scale_running_max_abs_log_diff` is tested separately and flagged as a
known risk: a MMD-CUSUM experiment on this same project found that a
running-max feature can be confounded with elapsed online length via pure
order statistics (a max over more observed points tends to be larger
regardless of whether a break occurred), actively hurting rather than
just adding noise. Drop it if it repeats that pattern here.
"""
import numpy as np
import pandas as pd

FEATURE_COLS = ["scale_ratio", "scale_log_diff", "scale_running_max_abs_log_diff"]
CORE_FEATURE_COLS = ["scale_ratio", "scale_log_diff"]  # excludes the flagged-risk feature


def build_scale_features(sigma_hat: np.ndarray, sigma_hist_ref: float, index) -> pd.DataFrame:
    s = pd.Series(sigma_hat, index=index)
    ratio = s / sigma_hist_ref

    log_sigma = np.log(np.maximum(sigma_hat, 1e-8))
    log_sigma_prev = np.concatenate([[np.log(max(sigma_hist_ref, 1e-8))], log_sigma[:-1]])
    log_diff = log_sigma - log_sigma_prev

    running_max_abs = pd.Series(np.abs(log_diff), index=index).expanding(min_periods=1).max()

    return pd.DataFrame(
        {
            "scale_ratio": ratio.values,
            "scale_log_diff": log_diff,
            "scale_running_max_abs_log_diff": running_max_abs.values,
        },
        index=index,
    )[FEATURE_COLS]

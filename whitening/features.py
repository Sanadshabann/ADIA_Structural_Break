"""Derived features from the whitened/PIT-transformed residual stream
(whitening/model.py). Once whitened, z_pit is approximately N(0,1) under
the null regardless of the original process's shape -- so plain
Gaussian-calibrated CUSUM/tail-count logic is now properly calibrated
across heterogeneous series, unlike applying the same logic to raw values.
"""
import numpy as np
import pandas as pd

CUSUM_SLACK = 0.5
TAIL_THRESHOLDS = (2.0, 3.0)
ROLL_WINDOWS = (32, 128)

FEATURE_COLS = (
    ["whiten_cusum"]
    + [f"whiten_tail_diff_{int(k)}sigma" for k in TAIL_THRESHOLDS]
    + [f"whiten_roll_mean_{w}" for w in ROLL_WINDOWS]
    + [f"whiten_roll_var_{w}" for w in ROLL_WINDOWS]
    + ["scale_ratio", "scale_log_diff"]
)

# Theoretical null tail probabilities for a standard normal, since z_pit is
# constructed to be N(0,1) under the null by design (no need to estimate
# from history separately).
from scipy.stats import norm  # noqa: E402
_NULL_TAIL_RATE = {k: float(2 * norm.sf(k)) for k in TAIL_THRESHOLDS}


def build_whitening_features(z_pit: np.ndarray, index, sigma_hat: np.ndarray | None = None,
                              sigma_hist_ref: float | None = None) -> pd.DataFrame:
    """`sigma_hat`/`sigma_hist_ref` are optional so ablation code
    (whitening/ablation.py) can still call this for stages that don't
    have a meaningful scale-process reference; production callers
    (whitening/build_cache.py) always pass them."""
    z = pd.Series(z_pit, index=index)
    n = np.arange(1, len(z) + 1)
    feats = {}

    c_pos = (z - CUSUM_SLACK).cumsum()
    c_neg = (-z - CUSUM_SLACK).cumsum()
    s_pos = c_pos - c_pos.cummin()
    s_neg = c_neg - c_neg.cummin()
    feats["whiten_cusum"] = pd.concat([s_pos, s_neg], axis=1).max(axis=1) / np.sqrt(n)

    for k in TAIL_THRESHOLDS:
        exceed = (z.abs() > k).astype(np.float64)
        feats[f"whiten_tail_diff_{int(k)}sigma"] = exceed.expanding().mean() - _NULL_TAIL_RATE[k]

    for w in ROLL_WINDOWS:
        feats[f"whiten_roll_mean_{w}"] = z.rolling(w, min_periods=5).mean()
        feats[f"whiten_roll_var_{w}"] = z.rolling(w, min_periods=5).var(ddof=0) - 1.0

    if sigma_hat is not None:
        feats["scale_ratio"] = sigma_hat / sigma_hist_ref
        log_sigma = np.log(np.maximum(sigma_hat, 1e-8))
        log_sigma_prev = np.concatenate([[np.log(max(sigma_hist_ref, 1e-8))], log_sigma[:-1]])
        feats["scale_log_diff"] = log_sigma - log_sigma_prev
        cols = FEATURE_COLS
    else:
        cols = [c for c in FEATURE_COLS if c not in ("scale_ratio", "scale_log_diff")]

    return pd.DataFrame(feats, index=index).fillna(0.0)[list(cols)]

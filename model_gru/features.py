"""Feature vectors for Solution 2 (docs/modeling_approaches.md), ablation S2-A:
explicit historical stats (context, computed once per series) + a lighter
multiscale online feature vector fed into a causal GRU one step at a time.

Two implementations of the online features are provided and must stay in
exact agreement:
- `batch_online_features`: vectorized (pandas), used only for *training*,
  where the full online segment is legitimately known in advance.
- `OnlineFeatureState`: incremental, O(1)/O(window) per update, used for
  streaming-compliant inference (mirrors model/features.py's
  IncrementalFeaturizer pattern). See scripts/check_gru_features.py for the
  parity test between the two.
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream_full  # noqa: E402

WINDOWS = (4, 8, 16, 32, 64)
MAX_WINDOW = max(WINDOWS)
HIST_ACF_LAGS = (1, 2, 3, 5, 10, 20)
HIST_QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

HIST_STAT_NAMES = (
    ["median", "iqr", "skew", "kurtosis"]
    + [f"acf_{lag}" for lag in HIST_ACF_LAGS]
    + ["diff_var", "diff_mean_abs"]
    + [f"q{int(q * 100):02d}" for q in HIST_QUANTILES]
)
HIST_STAT_DIM = len(HIST_STAT_NAMES)

ONLINE_FEATURE_NAMES = (
    ["x", "abs_x", "diff", "abs_diff", "expanding_mean", "expanding_var"]
    + [f"w{w}_mean" for w in WINDOWS]
    + [f"w{w}_var" for w in WINDOWS]
)
ONLINE_FEATURE_DIM = len(ONLINE_FEATURE_NAMES)


def _acf(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag:
        return 0.0
    a, b = arr[:-lag], arr[lag:]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def historical_stats(x_historical) -> np.ndarray:
    """Explicit s_H, computed once per series from the full historical segment
    (legitimate to use non-causally within the historical segment itself --
    it's all given up front before online monitoring starts)."""
    arr = np.asarray(x_historical, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25, 75])
    median = float(np.median(arr))
    iqr = float(q75 - q25)
    sk = float(skew(arr)) if len(arr) >= 8 else 0.0
    ku = float(kurtosis(arr)) if len(arr) >= 8 else 0.0
    acfs = [_acf(arr, lag) for lag in HIST_ACF_LAGS]
    d = np.diff(arr)
    diff_var = float(d.var()) if len(d) >= 2 else 0.0
    diff_mean_abs = float(np.mean(np.abs(d))) if len(d) >= 1 else 0.0
    quantiles = np.quantile(arr, HIST_QUANTILES).tolist()
    return np.array(
        [median, iqr, sk, ku, *acfs, diff_var, diff_mean_abs, *quantiles],
        dtype=np.float64,
    )


def batch_online_features(x_online) -> np.ndarray:
    """Vectorized, training-only. Every column is causal (expanding/rolling),
    so this matches what OnlineFeatureState would produce at each t -- see
    scripts/check_gru_features.py."""
    s = pd.Series(np.asarray(x_online, dtype=np.float64))
    x = s.values
    abs_x = np.abs(x)
    diff = s.diff().fillna(0.0).values
    abs_diff = np.abs(diff)
    expanding_mean = s.expanding().mean().values
    expanding_var = s.expanding().var(ddof=0).fillna(0.0).values

    cols = [x, abs_x, diff, abs_diff, expanding_mean, expanding_var]
    for w in WINDOWS:
        cols.append(s.rolling(w, min_periods=1).mean().values)
    for w in WINDOWS:
        cols.append(s.rolling(w, min_periods=2).var(ddof=0).fillna(0.0).values)
    return np.stack(cols, axis=1).astype(np.float32)


WHITENING_ONLINE_FEATURE_NAMES = ["whiten_z_pit", "whiten_scale_log_diff"]
WHITENING_ONLINE_FEATURE_DIM = len(WHITENING_ONLINE_FEATURE_NAMES)


def whitening_online_features(hist: np.ndarray, online: np.ndarray) -> np.ndarray:
    """Optional extra GRU input channels: the AR+EWMA+PIT whitened stream
    and the scale-process log-difference (whitening/), the same
    supplementary-feature recipe found to help S1's XGBoost
    (docs/preprocessing_results.md, +0.018 TS-AUC confirmed at full scale)
    -- testing whether it also helps the GRU learn less of its own
    per-series nuisance normalization from scratch. Training-only
    (batch/vectorized via whitening/model.py); a streaming-compliant
    incremental version would be needed before a real submission."""
    fit = historical_whitening_fit(hist)
    z_pit, sigma_hat = build_whitening_stream_full(online, fit)
    sigma_hist_ref = np.sqrt(fit["last_var"])
    log_sigma = np.log(np.maximum(sigma_hat, 1e-8))
    log_sigma_prev = np.concatenate([[np.log(max(sigma_hist_ref, 1e-8))], log_sigma[:-1]])
    scale_log_diff = log_sigma - log_sigma_prev
    return np.stack([z_pit, scale_log_diff], axis=1).astype(np.float32)


class OnlineFeatureState:
    """Streaming-safe incremental counterpart to batch_online_features."""

    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.last_x = 0.0
        self.buffer = deque(maxlen=MAX_WINDOW)

    def update(self, x: float) -> np.ndarray:
        diff = (x - self.last_x) if self.n > 0 else 0.0
        self.last_x = x
        self.n += 1
        self.sum += x
        self.sumsq += x * x
        self.buffer.append(x)

        expanding_mean = self.sum / self.n
        expanding_var = max(self.sumsq / self.n - expanding_mean**2, 0.0)

        buf = np.asarray(self.buffer, dtype=np.float64)
        feats = [x, abs(x), diff, abs(diff), expanding_mean, expanding_var]
        for w in WINDOWS:
            window = buf[-w:] if len(buf) > w else buf
            feats.append(float(window.mean()))
        for w in WINDOWS:
            window = buf[-w:] if len(buf) > w else buf
            feats.append(float(window.var(ddof=0)) if len(window) >= 2 else 0.0)
        return np.asarray(feats, dtype=np.float32)

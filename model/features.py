"""Incremental (streaming-safe) feature computation for the online segment.

Every step-varying feature here is a function only of the historical segment
(available in full up front, see HistoricalContext) and the online points
consumed so far -- never of future points, so train() and infer() compute
identically. v1 features (expanding/rolling mean & variance) are unchanged;
v2 adds features targeting the "known limitations" from docs/pipeline_v1.md:
distribution-shape drift, dependence-structure drift, a KS-style distributional
comparison against the historical segment, tail-exceedance rate, and a CUSUM
statistic for mean shifts that doesn't get diluted by an expanding window.
"""
from collections import deque

import numpy as np
from scipy.stats import kurtosis

FEATURE_NAMES = [
    # v1: expanding/rolling moment features
    "abs_z_mean",
    "abs_z_var",
    "cumvar",
    "roll_mean_20",
    "roll_var_20",
    "roll_mean_50",
    "roll_var_50",
    "n",
    # v2.1: kept after permutation importance showed hist_skew/hist_acf1/
    # roll_skew_50/roll_kurtosis_50 were net-zero-or-negative (see
    # docs/pipeline_v1.md "v2 feature pass" for the full comparison).
    # hist_acf1 itself is dropped as an output feature but still computed
    # internally (HistoricalContext.acf1) as the reference for acf1_drift.
    "hist_kurtosis",
    "acf1_drift",
    "ks_stat",
    "cusum_stat",
    "tail_rate",
]

ROLL_WINDOWS = (20, 50)
MAX_WINDOW = max(ROLL_WINDOWS)
MIN_PERIODS = 5
MIN_PERIODS_SHAPE = 8  # skew/kurtosis/acf/KS need a few more points to be meaningful
CUSUM_SLACK = 0.5  # in units of historical std (=1 by construction)


class HistoricalContext:
    """Computed once per series from x_historical (available in full up front,
    unlike x_online). Cheap: O(H log H) for the sort, done once per series."""

    def __init__(self, x_historical):
        arr = np.asarray(x_historical, dtype=np.float64)
        self.sorted = np.sort(arr)
        self.h = len(arr)
        self.kurtosis = float(kurtosis(arr)) if self.h >= 8 else 0.0
        self.acf1 = (
            float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if self.h >= 2 else 0.0
        )
        self.q05, self.q95 = np.quantile(arr, [0.05, 0.95]) if self.h >= 2 else (0.0, 0.0)

    def cdf(self, values: np.ndarray) -> np.ndarray:
        """Empirical CDF of the historical segment evaluated at `values`."""
        return np.searchsorted(self.sorted, values, side="right") / self.h


class IncrementalFeaturizer:
    """Maintains O(1)-update running sums plus a bounded ring buffer, and emits
    one feature vector per consumed point -- causal by construction."""

    def __init__(self, context: HistoricalContext):
        self.ctx = context
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.buffer = deque(maxlen=MAX_WINDOW)
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        self.sum += x
        self.sumsq += x * x
        self.buffer.append(x)
        self.cusum_pos = max(0.0, self.cusum_pos + (x - CUSUM_SLACK))
        self.cusum_neg = max(0.0, self.cusum_neg + (-x - CUSUM_SLACK))

    def _window(self, window: int) -> np.ndarray:
        buf = self.buffer
        w = list(buf)[-window:] if len(buf) > window else list(buf)
        return np.asarray(w, dtype=np.float64)

    def _roll_stats(self, window: int):
        arr = self._window(window)
        if len(arr) < MIN_PERIODS:
            return 0.0, 0.0
        mean = arr.mean()
        var = arr.var(ddof=1) if len(arr) >= 2 else 0.0
        return abs(mean), abs(var - 1)

    def _shape_features(self):
        """acf1-drift/KS-stat/tail-rate over the last-50 window, compared
        against the historical distribution. (roll skew/kurtosis dropped --
        permutation importance showed ~zero contribution, see FEATURE_NAMES.)"""
        arr = self._window(50)
        if len(arr) < MIN_PERIODS_SHAPE:
            return 0.0, 0.0, 0.0

        roll_acf1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if len(arr) >= 2 else 0.0
        acf1_drift = roll_acf1 - self.ctx.acf1

        sorted_w = np.sort(arr)
        w_len = len(sorted_w)
        f_hist = self.ctx.cdf(sorted_w)
        f_emp = np.arange(1, w_len + 1) / w_len
        ks_stat = float(np.max(np.abs(f_emp - f_hist)))

        tail_rate = float(np.mean((arr < self.ctx.q05) | (arr > self.ctx.q95)))

        return acf1_drift, ks_stat, tail_rate

    def features(self) -> np.ndarray:
        n = self.n
        mean = self.sum / n
        var = max(self.sumsq / n - mean * mean, 1e-6)
        z_mean = mean * np.sqrt(n)
        z_var = (var - 1) * np.sqrt(n) / np.sqrt(2)

        rm20, rv20 = self._roll_stats(20)
        rm50, rv50 = self._roll_stats(50)
        acf1_drift, ks_stat, tail_rate = self._shape_features()
        cusum_stat = max(self.cusum_pos, self.cusum_neg)

        return np.array(
            [
                abs(z_mean), abs(z_var), var, rm20, rv20, rm50, rv50, n,
                self.ctx.kurtosis,
                acf1_drift, ks_stat, cusum_stat, tail_rate,
            ],
            dtype=np.float64,
        )

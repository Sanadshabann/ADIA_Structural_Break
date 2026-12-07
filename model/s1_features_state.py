"""Incremental version of s1/features.py::build_features -- all 27 S1
feature columns, computed one point at a time from the expanding_rescale-
preprocessed online stream (model/expanding_rescale_state.py's output).

Update-before-score throughout, matching every `.expanding()`/`.rolling()`
call in the batch reference (which includes the current row by pandas
convention).

CUSUM running-minimum seeding uses +infinity (not 0.0), per the real bug
found and fixed in the whitening port -- pandas' `.cummin()` seeds from
the first actual value, not an external floor.
"""
from collections import deque

import numpy as np

WINDOWS = (8, 32, 128)
MAX_WINDOW = max(WINDOWS)
QUANTILE_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
DIST_WINDOWS = (32, 128)
DEP_WINDOWS = (32, 128)
ACF_LAGS = (1, 2, 3)
CUSUM_SLACK = 0.5
RESIDUAL_WINDOW = 32
TAIL_THRESHOLDS = (2.0, 3.0)
MAX_DIST_DEP_WINDOW = max(DIST_WINDOWS + DEP_WINDOWS + (RESIDUAL_WINDOW,))


def _acf_at_lag(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag:
        return 0.0
    a, b = arr[:-lag], arr[lag:]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def historical_stats(x_historical_rescaled: np.ndarray) -> dict:
    """Identical formula to s1/features.py::historical_stats, called on
    the *rescaled* history (ExpandingRescaleState.hist_rescaled)."""
    arr = np.asarray(x_historical_rescaled, dtype=np.float64)
    acfs = {lag: _acf_at_lag(arr, lag) for lag in ACF_LAGS}
    diffs = np.diff(arr)
    tail_rates = {k: float(np.mean(np.abs(arr) > k)) for k in TAIL_THRESHOLDS}
    return {
        "quantiles": np.quantile(arr, QUANTILE_LEVELS),
        "acf1": acfs[1],
        "acfs": acfs,
        "diff_std": float(diffs.std()) if len(diffs) >= 2 else 1.0,
        "tail_rates": tail_rates,
    }


class _RunningCusum:
    """Two-sided CUSUM with slack, matching s1/features.py's
    cumsum/cummin-based construction exactly."""

    def __init__(self, slack: float = CUSUM_SLACK):
        self.slack = slack
        self.c_pos = 0.0
        self.c_neg = 0.0
        self.c_pos_min = float("inf")
        self.c_neg_min = float("inf")

    def update(self, value: float) -> float:
        self.c_pos += value - self.slack
        self.c_neg += -value - self.slack
        self.c_pos_min = min(self.c_pos_min, self.c_pos)
        self.c_neg_min = min(self.c_neg_min, self.c_neg)
        s_pos = self.c_pos - self.c_pos_min
        s_neg = self.c_neg - self.c_neg_min
        return max(s_pos, s_neg)


class S1FeaturesState:
    def __init__(self, hist_stats: dict):
        self.hs = hist_stats
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.buffer = deque(maxlen=MAX_DIST_DEP_WINDOW)  # holds x, largest window needed
        self.diff_buffer = deque(maxlen=MAX_DIST_DEP_WINDOW)  # holds x_t - x_{t-1}
        self.last_x = 0.0

        self.seq_cusum = _RunningCusum()

        phi = float(np.clip(hist_stats["acf1"], -0.99, 0.99))
        self.phi = phi
        self.resid_std = max(float(np.sqrt(max(1 - phi**2, 1e-6))), 1e-3)
        self.resid_buffer = deque(maxlen=RESIDUAL_WINDOW)
        self.resid_cusum = _RunningCusum()
        self.last_x_for_resid = 0.0

        self.tail_exceed_count = {k: 0 for k in TAIL_THRESHOLDS}

    def _window_arr(self, buf: deque, w: int) -> np.ndarray:
        if len(buf) > w:
            return np.array(list(buf)[-w:])
        return np.array(buf)

    def update(self, x: float) -> dict:
        self.n += 1
        n = self.n
        feats = {}

        # --- expanding location/scale ---
        self.sum += x
        self.sumsq += x * x
        exp_mean = self.sum / n
        exp_var = max(self.sumsq / n - exp_mean * exp_mean, 0.0) if n > 1 else 0.0
        feats["loc_z_mean_exp"] = exp_mean * np.sqrt(n)
        feats["scale_z_var_exp"] = (exp_var - 1) * np.sqrt(n) / np.sqrt(2)

        # --- multiscale rolling location/scale (min_periods=3) ---
        # x.diff()'s first element is NaN in pandas (no fillna, unlike the
        # AR-residual's explicit .fillna(0.0) below) -- excluded from the
        # rolling window entirely, not a real "0.0" data point.
        if n > 1:
            self.diff_buffer.append(x - self.last_x)
        self.last_x = x
        self.buffer.append(x)

        for w in WINDOWS:
            window = self._window_arr(self.buffer, w)
            if len(window) < 3:
                feats[f"loc_roll_mean_{w}"] = 0.0
                feats[f"scale_roll_var_{w}"] = 0.0
            else:
                feats[f"loc_roll_mean_{w}"] = float(window.mean())
                feats[f"scale_roll_var_{w}"] = float(window.var(ddof=0))

        # --- distribution shape (rolling quantile displacement, min_periods=5) ---
        hist_q = self.hs["quantiles"]
        for w in DIST_WINDOWS:
            window = self._window_arr(self.buffer, w)
            if len(window) < 5:
                feats[f"dist_meandisp_{w}"] = 0.0
                feats[f"dist_maxdisp_{w}"] = 0.0
            else:
                rq = np.quantile(window, QUANTILE_LEVELS)
                disp = np.abs(rq - hist_q)
                feats[f"dist_meandisp_{w}"] = float(disp.mean())
                feats[f"dist_maxdisp_{w}"] = float(disp.max())

        # --- dependence drift (multi-lag ACF, min_periods=5+lag; diffstd, min_periods=5) ---
        for w in DEP_WINDOWS:
            window = self._window_arr(self.buffer, w)
            for lag in ACF_LAGS:
                if len(window) < 5 + lag:
                    feats[f"dep_acf{lag}_drift_{w}"] = 0.0
                else:
                    feats[f"dep_acf{lag}_drift_{w}"] = _acf_at_lag(window, lag) - self.hs["acfs"][lag]
            diff_window = self._window_arr(self.diff_buffer, w)
            if len(diff_window) < 5:
                feats[f"dep_diffstd_ratio_{w}"] = 0.0
            else:
                roll_diff_std = float(diff_window.std(ddof=1)) if len(diff_window) >= 2 else 0.0
                feats[f"dep_diffstd_ratio_{w}"] = roll_diff_std / (self.hs["diff_std"] + 1e-6)

        # --- sequential CUSUM ---
        seq_cusum_max = self.seq_cusum.update(x)
        feats["seq_cusum_max"] = seq_cusum_max
        feats["seq_cusum_norm"] = seq_cusum_max / np.sqrt(n)

        # --- AR(1) residual features ---
        resid = x - self.phi * self.last_x_for_resid
        self.last_x_for_resid = x
        self.resid_buffer.append(resid)
        if len(self.resid_buffer) < 5:
            feats["resid_roll_mean"] = 0.0
            feats["resid_roll_var"] = 0.0
        else:
            resid_arr = np.array(self.resid_buffer)
            feats["resid_roll_mean"] = float(resid_arr.mean())
            feats["resid_roll_var"] = float(resid_arr.var(ddof=0))
        resid_z = resid / self.resid_std
        feats["resid_cusum"] = self.resid_cusum.update(resid_z)

        # --- tail mass ---
        for k in TAIL_THRESHOLDS:
            if abs(x) > k:
                self.tail_exceed_count[k] += 1
            feats[f"tail_diff_{int(k)}sigma"] = self.tail_exceed_count[k] / n - self.hs["tail_rates"][k]

        return feats

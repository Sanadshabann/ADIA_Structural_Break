"""Batch (vectorized, causal) feature computation for the Solution 1 ablation
ladder (docs/modeling_approaches.md, S1-A..G). Separate from model/features.py
(the streaming-compliant incremental version used for the actual submission)
-- this module is for fast research/ablation over the full known online
segment; once a winning feature combination is found, port it into an
IncrementalFeaturizer for the real train()/infer() pipeline.

Every column here is causal (expanding/rolling only), matching the same
discipline as model/features.py.
"""
import numpy as np
import pandas as pd

WINDOWS = (8, 32, 128)
QUANTILE_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
DIST_WINDOWS = (32, 128)  # quantile-based features are pricier; fewer windows
DEP_WINDOWS = (32, 128)
ACF_LAGS = (1, 2, 3)  # per Kaggle-forum suggestion: "a few lags", not just lag-1
CUSUM_SLACK = 0.5
RESIDUAL_WINDOW = 32
TAIL_THRESHOLDS = (2.0, 3.0)  # in units of historical std (=1 by construction)

# Feature -> ablation family, statically defined (deterministic given the
# fixed configs above) so the ablation runner can select subsets matching
# S1-A..F without depending on build_features() having run first.
FAMILIES = {
    "location_basic": ["loc_z_mean_exp"],
    "scale_basic": ["scale_z_var_exp"],
    "location_multiscale": [f"loc_roll_mean_{w}" for w in WINDOWS],
    "scale_multiscale": [f"scale_roll_var_{w}" for w in WINDOWS],
    "distribution": [
        f"dist_{stat}_{w}" for w in DIST_WINDOWS for stat in ("meandisp", "maxdisp")
    ],
    "dependence": [
        f"dep_acf{lag}_drift_{w}" for w in DEP_WINDOWS for lag in ACF_LAGS
    ] + [f"dep_diffstd_ratio_{w}" for w in DEP_WINDOWS],
    "sequential": ["seq_cusum_max", "seq_cusum_norm"],
    "residual": ["resid_roll_mean", "resid_roll_var", "resid_cusum"],
    "tail_mass": [f"tail_diff_{int(k)}sigma" for k in TAIL_THRESHOLDS],
}

# Ablation stage -> cumulative family list (each stage adds one family; S1-G
# operates on these same families at the model-training stage, not via new
# features -- see s1/run_ablation.py).
_FAMILY_ORDER = [
    "location_basic", "scale_basic", "location_multiscale", "scale_multiscale",
    "distribution", "dependence", "sequential", "residual",
]
ABLATION_STAGES = {
    stage: _FAMILY_ORDER[: i + 2]  # S1-A starts with the first 2 (loc+scale basic)
    for i, stage in enumerate(["S1-A", "S1-B", "S1-C", "S1-D", "S1-E", "S1-F"])
}


def get_all_columns() -> list[str]:
    cols = []
    for fam in FAMILIES.values():
        cols += fam
    return cols


def _acf_at_lag(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag:
        return 0.0
    a, b = arr[:-lag], arr[lag:]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def historical_stats(x_historical: np.ndarray) -> dict:
    arr = np.asarray(x_historical, dtype=np.float64)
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


def build_features(online: pd.Series, hist_stats: dict) -> pd.DataFrame:
    """`online` is a single series' online values, indexed by absolute time.
    Returns a DataFrame of causal features (columns = get_all_columns()),
    same index as `online`."""
    x = online
    n = np.arange(1, len(x) + 1)
    feats = {}

    # --- S1-A: basic expanding location/scale ---
    exp_mean = x.expanding().mean()
    exp_var = x.expanding().var(ddof=0).fillna(0.0)
    feats["loc_z_mean_exp"] = exp_mean * np.sqrt(n)
    feats["scale_z_var_exp"] = (exp_var - 1) * np.sqrt(n) / np.sqrt(2)

    # --- S1-B: multiscale rolling location/scale ---
    for w in WINDOWS:
        feats[f"loc_roll_mean_{w}"] = x.rolling(w, min_periods=3).mean()
        feats[f"scale_roll_var_{w}"] = x.rolling(w, min_periods=3).var(ddof=0)

    # --- S1-C: distribution shape via rolling quantile displacement
    # (mean/max abs displacement approximates Wasserstein-1 / a KS-like stat) ---
    hist_q = hist_stats["quantiles"]
    for w in DIST_WINDOWS:
        disp = []
        for qi, ql in enumerate(QUANTILE_LEVELS):
            rq = x.rolling(w, min_periods=5).quantile(ql)
            disp.append((rq - hist_q[qi]).abs())
        disp_arr = pd.concat(disp, axis=1)
        feats[f"dist_meandisp_{w}"] = disp_arr.mean(axis=1)
        feats[f"dist_maxdisp_{w}"] = disp_arr.max(axis=1)

    # --- S1-D: dependence drift, multiple lags (Kaggle-forum suggestion: "a
    # few lags", not just lag-1) ---
    for w in DEP_WINDOWS:
        for lag in ACF_LAGS:
            roll_acf = x.rolling(w, min_periods=5 + lag).apply(
                lambda a, _lag=lag: _acf_at_lag(a, _lag), raw=True,
            )
            feats[f"dep_acf{lag}_drift_{w}"] = roll_acf - hist_stats["acfs"][lag]
        roll_diff_std = x.diff().rolling(w, min_periods=5).std()
        feats[f"dep_diffstd_ratio_{w}"] = roll_diff_std / (hist_stats["diff_std"] + 1e-6)

    # --- S1-E: sequential CUSUM (vectorized via cumsum - running min trick) ---
    c_pos = (x - CUSUM_SLACK).cumsum()
    c_neg = (-x - CUSUM_SLACK).cumsum()
    s_pos = c_pos - c_pos.cummin()
    s_neg = c_neg - c_neg.cummin()
    feats["seq_cusum_max"] = pd.concat([s_pos, s_neg], axis=1).max(axis=1)
    feats["seq_cusum_norm"] = feats["seq_cusum_max"] / np.sqrt(n)

    # --- S1-F: AR(1) residual features, incl. a likelihood-ratio CUSUM (Kaggle-
    # forum suggestion) accumulating evidence of a mean-shift in the residual
    # stream, rather than just windowed residual moments ---
    phi = np.clip(hist_stats["acf1"], -0.99, 0.99)
    x_prev = x.shift(1).fillna(0.0)
    resid = x - phi * x_prev
    feats["resid_roll_mean"] = resid.rolling(RESIDUAL_WINDOW, min_periods=5).mean()
    feats["resid_roll_var"] = resid.rolling(RESIDUAL_WINDOW, min_periods=5).var(ddof=0)

    resid_std = max(float(np.sqrt(max(1 - phi**2, 1e-6))), 1e-3)  # AR(1) theoretical residual std
    resid_z = resid / resid_std
    rc_pos = (resid_z - CUSUM_SLACK).cumsum()
    rc_neg = (-resid_z - CUSUM_SLACK).cumsum()
    rs_pos = rc_pos - rc_pos.cummin()
    rs_neg = rc_neg - rc_neg.cummin()
    feats["resid_cusum"] = pd.concat([rs_pos, rs_neg], axis=1).max(axis=1)

    # --- tail mass: fraction of points beyond +/-k*sigma_hist, vs. the
    # series' own historical tail rate at that threshold (avoids flagging
    # naturally heavy-tailed series that haven't actually changed) ---
    for k in TAIL_THRESHOLDS:
        exceed = (x.abs() > k).astype(np.float64)
        online_rate = exceed.expanding().mean()
        feats[f"tail_diff_{int(k)}sigma"] = online_rate - hist_stats["tail_rates"][k]

    df = pd.DataFrame(feats, index=online.index).fillna(0.0)
    return df[get_all_columns()]

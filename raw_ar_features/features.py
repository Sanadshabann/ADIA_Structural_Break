"""Research Stage 1.5 -- compact raw-AR-residual feature block. Follows
up on the one narrow lead from Stage 1 (docs/intrinsic_detectability.md):
raw (pre-EWMA, pre-PIT) AR-residual statistics correlated with ranking
error more strongly than their whitened counterparts, hinting PIT
normalization may discard a small amount of real signal for a minority
of series. This does NOT replace whitening -- it's a compact PARALLEL
feature block to test alongside it.

INPUT: residuals after the existing BIC-selected AR model (whitening.
model.fit_ar_bic / _ar_residuals) but BEFORE EWMA scale normalization or
PIT. Fully causal: AR order/coefficients are fit on history only; the
residual at each online step uses only information up to that step.

WINDOWS: reuses S1's own multiscale window convention (8, 32, 128;
s1/features.py's location_multiscale/scale_multiscale/distribution
families) and causal semantics (pandas .rolling(w, min_periods=k),
NaN-filled with 0.0 at the end -- s1/features.py:160's exact pattern),
for consistency and compatibility with tree models that don't natively
handle NaN (ExtraTrees/RandomForest).

Kept COMPACT (30 columns total) per the explicit instruction not to
recreate the existing ~100+ column detectability battery:
  - location/scale at w in (8,32,128): mean, std, MAD, RMS, median-abs (15)
  - distribution at w in (32,128): skew, kurtosis, tail exceedance (6)
  - dependence at w=128 only (needs more points to be stable):
    ACF lag 1/2/5, abs-ACF lag1, sq-ACF lag1 (5)
  - reference comparisons at w=128 vs the FIXED historical AR-residual
    baseline: standardized mean shift, log variance ratio, tail-rate
    diff, ACF-lag1 displacement (4)
"""
import numpy as np
import pandas as pd

from whitening.model import fit_ar_bic, _ar_residuals

WINDOWS = (8, 32, 128)
DIST_WINDOWS = (32, 128)
DEP_WINDOW = 128


def _acf(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag:
        return 0.0
    x = x - np.nanmean(x)
    denom = np.nansum(x**2)
    if denom <= 0:
        return 0.0
    return float(np.nansum(x[:-lag] * x[lag:]) / denom)


def raw_ar_residual_stream(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Returns (hist_resid, online_resid, order, coeffs) -- the causal AR
    residual streams, matching whitening.model's own AR fit exactly (same
    order/coeffs the production whitening pipeline uses)."""
    order, coeffs = fit_ar_bic(hist)
    hist_resid = _ar_residuals(hist, order, coeffs, start=order) if order > 0 else hist.copy()
    full = np.concatenate([hist, online]) if order > 0 else online
    start = len(hist) if order > 0 else 0
    online_resid = _ar_residuals(full, order, coeffs, start=start)
    return hist_resid, online_resid, order, coeffs


def build_raw_ar_features(hist: np.ndarray, online: np.ndarray, index) -> pd.DataFrame:
    hist_resid, online_resid, _, _ = raw_ar_residual_stream(hist, online)
    # index MUST be set here (not left as a default 0..n-1 RangeIndex) --
    # pd.DataFrame(feats, index=index) below performs label-based
    # alignment, and a mismatched index silently produces all-NaN columns
    # that fillna(0.0) then masks into all-ZEROS with no error at all.
    x = pd.Series(online_resid, index=index)
    feats = {}

    for w in WINDOWS:
        r = x.rolling(w, min_periods=3)
        feats[f"raw_ar_mean_{w}"] = r.mean()
        feats[f"raw_ar_std_{w}"] = r.std(ddof=0)
        feats[f"raw_ar_mad_{w}"] = x.rolling(w, min_periods=3).apply(
            lambda v: np.mean(np.abs(v - v.mean())), raw=True)
        feats[f"raw_ar_rms_{w}"] = x.rolling(w, min_periods=3).apply(
            lambda v: np.sqrt(np.mean(v**2)), raw=True)
        feats[f"raw_ar_median_abs_{w}"] = x.abs().rolling(w, min_periods=3).median()

    for w in DIST_WINDOWS:
        r = x.rolling(w, min_periods=5)
        feats[f"raw_ar_skew_{w}"] = r.skew()
        feats[f"raw_ar_kurt_{w}"] = r.kurt()
        std_w = x.rolling(w, min_periods=5).std(ddof=0)
        feats[f"raw_ar_tail_rate_{w}"] = x.rolling(w, min_periods=5).apply(
            lambda v: np.mean(np.abs(v - v.mean()) > 2 * (v.std() + 1e-8)), raw=True)

    w = DEP_WINDOW
    for lag in (1, 2, 5):
        feats[f"raw_ar_acf_lag{lag}_{w}"] = x.rolling(w, min_periods=5 + lag).apply(
            lambda v, lag=lag: _acf(v, lag), raw=True)
    feats[f"raw_ar_absacf_lag1_{w}"] = x.abs().rolling(w, min_periods=6).apply(
        lambda v: _acf(v, 1), raw=True)
    feats[f"raw_ar_sqacf_lag1_{w}"] = (x**2).rolling(w, min_periods=6).apply(
        lambda v: _acf(v, 1), raw=True)

    # --- reference comparisons vs FIXED historical AR-residual baseline ---
    hist_mean = float(np.mean(hist_resid))
    hist_std = float(np.std(hist_resid)) + 1e-8
    hist_tail_rate = float(np.mean(np.abs(hist_resid - hist_mean) > 2 * hist_std))
    hist_acf1 = _acf(hist_resid, 1)

    w = DEP_WINDOW
    cur_mean = x.rolling(w, min_periods=5).mean()
    cur_std = x.rolling(w, min_periods=5).std(ddof=0)
    feats[f"raw_ar_ref_mean_shift_z_{w}"] = (cur_mean - hist_mean) / hist_std
    feats[f"raw_ar_ref_log_var_ratio_{w}"] = np.log((cur_std**2 + 1e-10) / (hist_std**2))
    feats[f"raw_ar_ref_tail_rate_diff_{w}"] = feats[f"raw_ar_tail_rate_{w}"] - hist_tail_rate
    feats[f"raw_ar_ref_acf_disp_{w}"] = feats[f"raw_ar_acf_lag1_{w}"] - hist_acf1

    df = pd.DataFrame(feats, index=index).fillna(0.0)
    return df

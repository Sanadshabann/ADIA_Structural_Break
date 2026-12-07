"""Preprocessing variants applied to the raw (id, time, value) series before
feature extraction -- same model/features downstream, different input
scaling. First entry in the post-model-search phase: explore preprocessing
choices rather than new architectures (see docs/prediction_analysis.md
Finding 3's "heavy-tailedness mimicking a break" hypothesis).

Each series arrives already roughly standardized by its own historical
mean/std (confirmed empirically: series 0's historical mean=-0.0000,
std=1.0004) -- but mean/std is itself outlier-sensitive: a historical
segment with a few large spikes gets an inflated std, which changes how
"surprising" future spikes of similar size look, and may relate to Finding
3's false-alarm creep on long, volatile series.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata


def robust_rescale(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-center/re-scale using the historical segment's median/IQR instead
    of trusting the incoming mean/std standardization. IQR/1.349 is the
    normal-consistent scale estimator (matches std under Gaussianity, but
    far less sensitive to a handful of extreme points)."""
    median = float(np.median(hist))
    q75, q25 = np.percentile(hist, [75, 25])
    scale = max(float(q75 - q25) / 1.349, 1e-6)
    return (hist - median) / scale, (online - median) / scale


def winsorize(hist: np.ndarray, online: np.ndarray, k: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Clip extreme points (beyond +/-k, in the incoming mean/std-standardized
    units) before feature computation, instead of rescaling everything.
    Targets Finding 3 directly: a handful of extreme spikes shouldn't be
    allowed to dominate rolling mean/var/quantile estimates for an otherwise
    stationary-but-heavy-tailed series."""
    return np.clip(hist, -k, k), np.clip(online, -k, k)


def log_transform(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sign-preserving log compression: sign(x)*log1p(|x|). Compresses the
    heavy tail's dynamic range (a value of 50 and a value of 15 become far
    less distinguishable from a value of 5 in relative terms) without
    discarding extreme points outright like winsorize does."""
    def f(x):
        return np.sign(x) * np.log1p(np.abs(x))
    return f(hist), f(online)


def rank_gaussian(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map every point through the historical segment's own empirical CDF,
    then through the inverse normal CDF (probit) -- a full distributional
    normalization ("Gaussianization") rather than just matching mean/scale.
    Tests whether normalizing *shape* (not just location/scale) reduces the
    cross-sectional baseline noise BOCPD's standalone diagnosis found
    (series-to-series differences in distribution shape swamping the
    within-series before/after-break signal)."""
    n = len(hist)
    sorted_hist = np.sort(hist)

    def to_uniform(x):
        # rank of x within the historical sample, interpolated; clipped away
        # from 0/1 so the probit doesn't blow up.
        u = np.searchsorted(sorted_hist, x, side="left") / (n + 1)
        return np.clip(u, 1.0 / (n + 1), n / (n + 1))

    hist_ranks = rankdata(hist, method="average") / (n + 1)
    hist_g = ndtri(np.clip(hist_ranks, 1.0 / (n + 1), n / (n + 1)))
    online_g = ndtri(to_uniform(online))
    return hist_g, online_g


def ewm_rescale(hist: np.ndarray, online: np.ndarray, halflife_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Re-center/re-scale using a recency-weighted (EWM) mean/std of the
    historical segment instead of a flat one -- adapts to a historical
    segment whose volatility itself drifted over its own span, rather than
    treating the whole history as one stationary reference. halflife is a
    fraction of the historical length (10% by default)."""
    halflife = max(len(hist) * halflife_frac, 2.0)
    s = pd.Series(hist)
    mean = float(s.ewm(halflife=halflife).mean().iloc[-1])
    var = float(s.ewm(halflife=halflife).var(bias=False).iloc[-1])
    scale = max(np.sqrt(var) if np.isfinite(var) and var > 0 else 1.0, 1e-6)
    return (hist - mean) / scale, (online - mean) / scale


def trimmed_rescale(hist: np.ndarray, online: np.ndarray, trim: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std computed after trimming the top/bottom `trim` fraction of
    historical values -- a milder version of robust_rescale's median/IQR:
    still an outlier-*sensitive* moment estimator, but on a distribution
    with the most extreme points removed rather than switching to
    order-statistics entirely. Tests whether robust_rescale's win comes
    from "any outlier-robustness" or specifically from median/IQR's
    particular form."""
    lo, hi = np.percentile(hist, [100 * trim, 100 * (1 - trim)])
    trimmed = hist[(hist >= lo) & (hist <= hi)]
    mean = float(trimmed.mean())
    scale = max(float(trimmed.std()), 1e-6)
    return (hist - mean) / scale, (online - mean) / scale


def robust_winsorize(hist: np.ndarray, online: np.ndarray, k: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Combination: robust_rescale first (median/IQR re-centering/scaling,
    the clear individual winner), then clip the *result* at +/-k -- tests
    whether winsorize's individual failure was really about clipping being
    a bad idea, or just about clipping in the wrong (mean/std-inflated)
    units where a real spike and a std-inflation artifact aren't yet
    distinguishable."""
    hist_r, online_r = robust_rescale(hist, online)
    return np.clip(hist_r, -k, k), np.clip(online_r, -k, k)


def rolling_vol_normalize(hist: np.ndarray, online: np.ndarray, window: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Normalize every point by a trailing rolling (causal) std, not one
    static scale for the whole series -- explicitly models volatility
    clustering (calm periods vs. turbulent periods within the same series)
    rather than assuming one global scale applies throughout. The rolling
    std itself is seeded from the historical segment so the first online
    points aren't left unscaled."""
    full = np.concatenate([hist, online])
    s = pd.Series(full)
    roll_std = s.rolling(window, min_periods=8).std().bfill().values
    roll_std = np.maximum(roll_std, 1e-6)
    scaled = full / roll_std
    return scaled[: len(hist)], scaled[len(hist):]


def yeo_johnson(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yeo-Johnson power transform (Box-Cox generalized to negative values),
    lambda fit by MLE on the historical segment, then applied to both
    historical and online values and re-standardized. A principled,
    data-driven variance-stabilizing transform, vs. log_transform's fixed
    (untuned) shape."""
    from sklearn.preprocessing import PowerTransformer

    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    pt.fit(hist.reshape(-1, 1))
    hist_t = pt.transform(hist.reshape(-1, 1)).ravel()
    online_t = pt.transform(online.reshape(-1, 1)).ravel()
    return hist_t, online_t


def quantile_winsorize(hist: np.ndarray, online: np.ndarray, tail: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Clip beyond the historical segment's own (tail, 1-tail) percentile,
    not a fixed sigma multiple -- adapts the clip point to each series' own
    tail shape (a naturally heavy-tailed series gets a wider clip band than
    a naturally light-tailed one), unlike winsorize's fixed +/-5 for every
    series regardless of shape."""
    lo, hi = np.percentile(hist, [100 * tail, 100 * (1 - tail)])
    return np.clip(hist, lo, hi), np.clip(online, lo, hi)


def expanding_rescale(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every other variant freezes its center/scale reference from the
    historical segment alone. This one lets the reference keep adapting as
    online data streams in: at each online step t, re-center/re-scale using
    median/IQR of (history + online[:t]) rather than history alone --
    online remains causal (only uses online[:t]), but the "what counts as
    normal" reference itself evolves rather than being frozen at t=0. A
    genuinely different philosophy: is this dataset's history a permanent
    reference, or does robustness improve by keeping it current?"""
    n_hist = len(hist)
    full = np.concatenate([hist, online])
    out = np.empty_like(full, dtype=np.float64)
    # historical points: reference is the historical segment itself.
    median0 = float(np.median(hist))
    q75_0, q25_0 = np.percentile(hist, [75, 25])
    scale0 = max(float(q75_0 - q25_0) / 1.349, 1e-6)
    out[:n_hist] = (hist - median0) / scale0
    # online points: reference is (history + online[:t]), recomputed at a
    # handful of checkpoints and forward-filled in between (recomputing at
    # every single step is unnecessary -- the reference barely moves
    # between adjacent steps once history already anchors it).
    checkpoints = sorted(set([n_hist] + [n_hist + c for c in (8, 16, 32, 64, 128, 256, 512, 750) if c < len(online)] + [len(full)]))
    for i in range(len(checkpoints) - 1):
        end = checkpoints[i]
        seg = full[:end]
        median = float(np.median(seg))
        q75, q25 = np.percentile(seg, [75, 25])
        scale = max(float(q75 - q25) / 1.349, 1e-6)
        start, stop = checkpoints[i], checkpoints[i + 1]
        out[start:stop] = (full[start:stop] - median) / scale
    return out[:n_hist], out[n_hist:]


def median_center_only(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ablation of robust_rescale: median recentering, but *std*-based
    scale (not IQR) -- isolates whether robust_rescale's win comes from the
    center choice (median vs. mean) alone."""
    median = float(np.median(hist))
    scale = max(float(hist.std()), 1e-6)
    return (hist - median) / scale, (online - median) / scale


def iqr_scale_only(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ablation of robust_rescale: mean recentering (as delivered), but
    IQR-based scale (not std) -- isolates whether robust_rescale's win
    comes from the scale choice (IQR vs. std) alone."""
    mean = float(hist.mean())
    q75, q25 = np.percentile(hist, [75, 25])
    scale = max(float(q75 - q25) / 1.349, 1e-6)
    return (hist - mean) / scale, (online - mean) / scale


def robust_detrend(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combination of the two individually-best variants so far: remove
    the historical linear trend first, then robust (median/IQR) rescale
    the residual -- tests whether their gains stack."""
    hist_dt, online_dt = detrend(hist, online)
    return robust_rescale(hist_dt, online_dt)


def expanding_ewm_rescale(hist: np.ndarray, online: np.ndarray, halflife_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """expanding_rescale won by letting the center/scale reference adapt
    online rather than freezing it at the historical segment
    (docs/preprocessing_results.md). This tests whether combining that
    "adapt online" property with recency-weighting (EWM, like ewm_rescale)
    rather than a flat median/IQR over the whole growing window does even
    better -- adaptive *and* recency-weighted, vs. expanding_rescale's
    adaptive-but-uniformly-robust reference."""
    n_hist = len(hist)
    full = np.concatenate([hist, online])
    halflife = max(n_hist * halflife_frac, 2.0)
    out = np.empty_like(full, dtype=np.float64)

    # historical points: reference is the historical segment's own EWM stats.
    hist_s = pd.Series(hist)
    mean0 = float(hist_s.ewm(halflife=halflife).mean().iloc[-1])
    var0 = float(hist_s.ewm(halflife=halflife).var(bias=False).iloc[-1])
    scale0 = max(np.sqrt(var0) if np.isfinite(var0) and var0 > 0 else 1.0, 1e-6)
    out[:n_hist] = (hist - mean0) / scale0

    checkpoints = sorted(set(
        [n_hist] + [n_hist + c for c in (8, 16, 32, 64, 128, 256, 512, 750) if c < len(online)] + [len(full)]
    ))
    for i in range(len(checkpoints) - 1):
        end = checkpoints[i]
        seg = pd.Series(full[:end])
        mean = float(seg.ewm(halflife=halflife).mean().iloc[-1])
        var = float(seg.ewm(halflife=halflife).var(bias=False).iloc[-1])
        scale = max(np.sqrt(var) if np.isfinite(var) and var > 0 else 1.0, 1e-6)
        start, stop = checkpoints[i], checkpoints[i + 1]
        out[start:stop] = (full[start:stop] - mean) / scale
    return out[:n_hist], out[n_hist:]


def diff_transform(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First-differencing: work on innovations (x_t - x_{t-1}) instead of
    levels, re-standardized by the historical diff's own std. Classic
    stationarity-inducing preprocessing in change-point literature -- but
    note the risk: if this dataset's breaks are level shifts, differencing
    could destroy that persistent signature, turning it into a single-point
    spike instead. Worth testing empirically rather than assuming either
    way."""
    full = np.concatenate([hist, online])
    d = np.diff(full, prepend=full[0])
    hist_d, online_d = d[: len(hist)], d[len(hist):]
    diff_std = max(float(hist_d[1:].std()), 1e-6)  # skip the artificial prepend-0 diff
    return hist_d / diff_std, online_d / diff_std


def detrend(hist: np.ndarray, online: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove a linear trend fit on the historical segment (least squares)
    from both history and online, before any other feature computation.
    Tests whether a slowly drifting (but not truly "broken") series is
    being misread as anomalous by location-based features that don't
    account for an ongoing, pre-existing trend."""
    n = len(hist)
    t_hist = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(t_hist, hist, 1)
    t_online = np.arange(n, n + len(online), dtype=np.float64)
    hist_dt = hist - (slope * t_hist + intercept)
    online_dt = online - (slope * t_online + intercept)
    return hist_dt, online_dt

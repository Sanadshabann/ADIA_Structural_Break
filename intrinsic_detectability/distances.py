"""Offline (oracle, non-causal) pre/post distance battery for the
Intrinsic Break Detectability study (docs/intrinsic_detectability.md).
DIAGNOSTIC ONLY -- uses true tau and full post-break data. These
quantities must NEVER become inference features (see that doc + the
module-level warning repeated in build_matrix.py).

Two families:
  MARGINAL: differences in the pre/post marginal distributions.
  DEPENDENCE: differences in pre/post temporal/dependence structure.

Sample-size normalization: post-break runway varies from a handful of
points to hundreds, so raw statistics are not comparable across series
without care.
  - KS/CvM: multiplied by the standard sqrt(n1*n2/(n1+n2)) asymptotic
    scaling, so the normalized value is approximately n-invariant under
    the null (matches the scaling that makes the KS statistic converge
    to the n-free Kolmogorov distribution).
  - ACF differences: divided by sqrt(1/n1+1/n2), the standard-error
    scaling for a difference of two autocorrelation estimates under the
    null of no dependence -- turns each into an approximate z-score.
  - Ljung-Box: computed as an aggregate chi-square-style statistic on
    each segment separately (already approximately n-invariant under
    the null for reasonable n), difference reported directly.
  - mean/skew/kurtosis differences: reported as pooled-std-normalized
    effect sizes (Cohen's-d style) -- already scale-free; noisier at
    small n but not biased by n the way a raw test statistic would be.
  - Wasserstein/energy/JS: divided by pooled scale to keep them
    dimensionless and comparable across representations with different
    natural units (raw values vs. already-unit-scale PIT residuals).
"""
import math

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon

MIN_N = 5  # below this, a stat can't be computed meaningfully; return NaN
ACF_LAGS = (1, 2, 3, 5, 10, 20)


def _safe(fn, *args, **kwargs):
    try:
        v = fn(*args, **kwargs)
        return float(v) if np.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def _pooled_std(pre, post):
    n1, n2 = len(pre), len(post)
    if n1 < 2 or n2 < 2:
        return float(np.std(np.concatenate([pre, post])) + 1e-8)
    v = ((n1 - 1) * np.var(pre, ddof=1) + (n2 - 1) * np.var(post, ddof=1)) / max(n1 + n2 - 2, 1)
    return float(np.sqrt(max(v, 1e-12)))


def _acf(x, lag):
    if len(x) <= lag + 1:
        return float("nan")
    x = x - x.mean()
    denom = np.sum(x**2)
    if denom <= 0:
        return 0.0
    return float(np.sum(x[:-lag] * x[lag:]) / denom)


def _fit_ar_small(x, order=2):
    n = len(x)
    if n < order + 5:
        return None
    design = np.column_stack([x[order - lag: n - lag] for lag in range(1, order + 1)])
    target = x[order:]
    coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coeffs


def _ljung_box_stat(x, max_lag=10):
    n = len(x)
    max_lag = min(max_lag, max(n // 5, 1))
    if n <= max_lag + 2:
        return float("nan")
    acfs = np.array([_acf(x, lag) for lag in range(1, max_lag + 1)])
    acfs = np.nan_to_num(acfs)
    k = np.arange(1, max_lag + 1)
    stat = n * (n + 2) * np.sum(acfs**2 / (n - k))
    return float(stat)


def _histogram_js(pre, post, n_bins=15):
    combined = np.concatenate([pre, post])
    lo, hi = np.quantile(combined, [0.01, 0.99])
    if hi <= lo:
        return float("nan")
    edges = np.linspace(lo, hi, n_bins + 1)
    p, _ = np.histogram(pre, bins=edges, density=False)
    q, _ = np.histogram(post, bins=edges, density=False)
    p = p.astype(float) + 1e-6
    q = q.astype(float) + 1e-6
    p /= p.sum()
    q /= q.sum()
    return _safe(jensenshannon, p, q)


def _tail_prob_diff(pre, post, k=2.0):
    ref_std = np.std(pre) + 1e-8
    pre_tail = float(np.mean(np.abs(pre - np.mean(pre)) > k * ref_std))
    post_tail = float(np.mean(np.abs(post - np.mean(pre)) > k * ref_std))
    return post_tail - pre_tail


def _periodogram_density(x):
    n = len(x)
    if n < 8:
        return None
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[1:]  # drop DC
    if p.sum() <= 0:
        return None
    return p / p.sum()


def _spectral_entropy(x):
    p = _periodogram_density(x)
    if p is None:
        return float("nan")
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(p)))  # normalized to [0,1]


def _ordinal_pattern_dist(x, m=3):
    n = len(x)
    if n < m + 5:
        return None
    from itertools import permutations
    perms = {p: i for i, p in enumerate(permutations(range(m)))}
    counts = np.zeros(len(perms))
    for i in range(n - m + 1):
        window = x[i:i + m]
        pattern = tuple(np.argsort(window))
        counts[perms[pattern]] += 1
    if counts.sum() == 0:
        return None
    return counts / counts.sum()


def _permutation_entropy(x, m=3):
    p = _ordinal_pattern_dist(x, m)
    if p is None:
        return float("nan")
    p_nonzero = p[p > 0]
    max_h = np.log(math.factorial(m))
    if max_h <= 0:
        return float("nan")
    return float(-np.sum(p_nonzero * np.log(p_nonzero)) / max_h)


def compute_distances(pre: np.ndarray, post: np.ndarray) -> dict:
    """pre, post: 1D float arrays for ONE representation of ONE series,
    split at the true tau. Returns a flat dict of named distance stats."""
    out = {}
    n1, n2 = len(pre), len(post)
    out["n_pre"] = n1
    out["n_post"] = n2
    if n1 < MIN_N or n2 < MIN_N:
        return out  # leave everything else NaN/missing -- too short to say anything

    pooled_std = _pooled_std(pre, post)
    n_harm = n1 * n2 / (n1 + n2)

    # --- MARGINAL ---
    out["mean_diff_std"] = float((post.mean() - pre.mean()) / (pooled_std + 1e-8))
    out["log_var_ratio"] = float(np.log((np.var(post) + 1e-10) / (np.var(pre) + 1e-10)))
    out["skew_diff"] = _safe(lambda: stats.skew(post) - stats.skew(pre))
    out["kurtosis_diff"] = _safe(lambda: stats.kurtosis(post) - stats.kurtosis(pre))
    out["ks_stat_norm"] = _safe(lambda: stats.ks_2samp(pre, post).statistic * np.sqrt(n_harm))
    out["cvm_stat_norm"] = _safe(lambda: stats.cramervonmises_2samp(pre, post).statistic / (n1 + n2))
    out["wasserstein_norm"] = _safe(lambda: stats.wasserstein_distance(pre, post) / (pooled_std + 1e-8))
    out["energy_dist_norm"] = _safe(lambda: stats.energy_distance(pre, post) / (pooled_std + 1e-8))
    out["hist_js"] = _histogram_js(pre, post)
    out["tail_prob_diff_2sigma"] = _tail_prob_diff(pre, post, k=2.0)
    out["tail_prob_diff_3sigma"] = _tail_prob_diff(pre, post, k=3.0)

    # --- DEPENDENCE ---
    se = np.sqrt(1.0 / n1 + 1.0 / n2)
    for lag in ACF_LAGS:
        d = _acf(post, lag) - _acf(pre, lag)
        out[f"acf_diff_z_lag{lag}"] = d / se if np.isfinite(d) else float("nan")
    for lag in (1, 2, 3, 5):
        d_sq = _acf(post**2, lag) - _acf(pre**2, lag)
        d_abs = _acf(np.abs(post), lag) - _acf(np.abs(pre), lag)
        out[f"acf_sq_diff_z_lag{lag}"] = d_sq / se if np.isfinite(d_sq) else float("nan")
        out[f"acf_abs_diff_z_lag{lag}"] = d_abs / se if np.isfinite(d_abs) else float("nan")

    ar_pre, ar_post = _fit_ar_small(pre, order=2), _fit_ar_small(post, order=2)
    out["ar_coef_diff_l2"] = float(np.linalg.norm(ar_post - ar_pre)) if (ar_pre is not None and ar_post is not None) else float("nan")

    lb_pre, lb_post = _ljung_box_stat(pre), _ljung_box_stat(post)
    out["ljung_box_diff"] = (lb_post - lb_pre) if (np.isfinite(lb_pre) and np.isfinite(lb_post)) else float("nan")

    spec_pre, spec_post = _periodogram_density(pre), _periodogram_density(post)
    if spec_pre is not None and spec_post is not None:
        m = min(len(spec_pre), len(spec_post))
        out["spectral_js"] = _safe(jensenshannon, spec_pre[:m], spec_post[:m])
    else:
        out["spectral_js"] = float("nan")

    # --- OPTIONAL ---
    pe_pre, pe_post = _permutation_entropy(pre), _permutation_entropy(post)
    out["perm_entropy_diff"] = (pe_post - pe_pre) if (np.isfinite(pe_pre) and np.isfinite(pe_post)) else float("nan")
    op_pre, op_post = _ordinal_pattern_dist(pre), _ordinal_pattern_dist(post)
    out["ordinal_pattern_js"] = _safe(jensenshannon, op_pre, op_post) if (op_pre is not None and op_post is not None) else float("nan")
    se_pre, se_post = _spectral_entropy(pre), _spectral_entropy(post)
    out["spectral_entropy_diff"] = (se_post - se_pre) if (np.isfinite(se_pre) and np.isfinite(se_post)) else float("nan")

    return out

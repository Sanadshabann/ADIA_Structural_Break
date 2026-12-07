"""Research Stage 3 -- Part A: history-only process representations.
NEVER uses online observations. Reuses existing infrastructure heavily:
representation A's base stats already exist in artifacts/
historical_phenotype_full.parquet (hist_length, ar_order, ar_r2, acf_1-10,
ljung_box, acf1_abs_resid, acf1_sq_resid, kurtosis, skew, tail_2/3sigma,
spectral_entropy, trend_strength_r2); this module adds what's missing
(AR coefficient vector, robust scale/MAD, quantiles, frequency-band
energy ratios, dominant frequency) plus representation B (whitened-
process descriptor) in one combined pass per series (both need the same
AR/whitening fit, so sharing the computation avoids redoing it twice).

Representation C (spectral PCA) and D (MiniROCKET-style) are deferred --
per instructions, Part B (the cheap ever-break gate) on A/B decides
whether building them is warranted at all.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from whitening.model import fit_ar_bic, _ar_residuals, _ewma_variance, EWMA_HALFLIFE_FRAC, historical_whitening_fit

MAX_AR_ORDER = 8


def _acf(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag:
        return 0.0
    x = x - np.nanmean(x)
    denom = np.nansum(x**2)
    return float(np.nansum(x[:-lag] * x[lag:]) / denom) if denom > 0 else 0.0


def _periodogram_density(x: np.ndarray):
    n = len(x)
    if n < 8:
        return None
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[1:]
    if p.sum() <= 0:
        return None
    return p / p.sum()


def representation_A_extra(hist: np.ndarray) -> dict:
    """Adds what's missing from the existing historical_phenotype table."""
    order, coeffs = fit_ar_bic(hist, max_order=MAX_AR_ORDER)
    coeffs_padded = np.zeros(MAX_AR_ORDER)
    if order > 0:
        coeffs_padded[:len(coeffs)] = coeffs

    resid = _ar_residuals(hist, order, coeffs, start=order) if order > 0 else hist.copy()
    innovation_scale = float(np.std(resid))

    mad = float(np.median(np.abs(hist - np.median(hist))))
    q10, q25, q75, q90 = np.quantile(hist, [0.10, 0.25, 0.75, 0.90])

    p = _periodogram_density(hist)
    feats = {f"ar_coef_{i}": coeffs_padded[i] for i in range(MAX_AR_ORDER)}
    feats.update({
        "innovation_scale": innovation_scale,
        "mad": mad, "q10": q10, "q25": q25, "q75": q75, "q90": q90,
    })
    if p is not None:
        n = len(p)
        i1, i2 = n // 3, 2 * n // 3
        feats["freq_low_energy"] = float(p[:i1].sum())
        feats["freq_mid_energy"] = float(p[i1:i2].sum())
        feats["freq_high_energy"] = float(p[i2:].sum())
        feats["dominant_freq"] = float(np.argmax(p) / n)
        feats["dominant_freq_power"] = float(p.max())
    else:
        feats.update({"freq_low_energy": 0.0, "freq_mid_energy": 0.0, "freq_high_energy": 0.0,
                       "dominant_freq": 0.0, "dominant_freq_power": 0.0})
    return feats


def representation_B(hist: np.ndarray) -> dict:
    """Whitened-process descriptor: AR residual ACF, abs/sq residual ACF,
    EWMA scale persistence, scale quantiles, PIT histogram deviations,
    PIT tail rates."""
    order, coeffs = fit_ar_bic(hist, max_order=MAX_AR_ORDER)
    resid = _ar_residuals(hist, order, coeffs, start=order) if order > 0 else hist.copy()

    halflife = max(len(resid) * EWMA_HALFLIFE_FRAC, 5.0)
    initial_var = (float(np.var(resid[: max(len(resid) // 10, 5)]))
                   if len(resid) >= 10 else float(np.var(resid) + 1e-6))
    var_ewma = _ewma_variance(resid, halflife, initial_var)
    scale_ewma = np.sqrt(var_ewma)
    z = resid / scale_ewma

    feats = {}
    for lag in (1, 2, 3, 5):
        feats[f"wb_acf_lag{lag}"] = _acf(z, lag)
        feats[f"wb_absacf_lag{lag}"] = _acf(np.abs(z), lag)
        feats[f"wb_sqacf_lag{lag}"] = _acf(z**2, lag)

    feats["wb_scale_persistence"] = _acf(scale_ewma, 1)
    sq10, sq25, sq75, sq90 = np.quantile(scale_ewma, [0.10, 0.25, 0.75, 0.90])
    feats["wb_scale_q10"] = sq10
    feats["wb_scale_q75"] = sq75
    feats["wb_scale_q90"] = sq90
    feats["wb_scale_iqr"] = sq75 - sq25

    # PIT via z's own empirical CDF against itself (in-sample, matching
    # historical_whitening_fit's own convention) -- histogram deviation
    # from uniform + tail rates
    z_sorted = np.sort(z)
    n_z = len(z_sorted)
    u = np.searchsorted(z_sorted, z, side="left") / (n_z + 1)
    hist_counts, _ = np.histogram(u, bins=10, range=(0, 1))
    expected = n_z / 10
    feats["pit_hist_chi2"] = float(np.sum((hist_counts - expected) ** 2 / expected))
    feats["pit_tail_rate_low"] = float(np.mean(u < 0.05))
    feats["pit_tail_rate_high"] = float(np.mean(u > 0.95))

    return feats


def build_all_representations(hist: np.ndarray) -> dict:
    out = {}
    out.update(representation_A_extra(hist))
    out.update(representation_B(hist))
    return out

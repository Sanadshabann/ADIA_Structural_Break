"""Ablates the whitening pipeline (whitening/model.py) into its three
stages -- AR only, AR+EWMA, AR+EWMA+PIT (the full pipeline) -- to see
which stage(s) carry distinct incremental value, per an external review's
suggestion. Also exposes the EWMA scale process itself as explicit
features (scale ratio vs. history, log-scale differencing), since
conditional-scale normalization could be erasing genuine variance-break
evidence that the tree should see directly.

Reuses whitening/model.py's fitting primitives rather than duplicating
them, to guarantee the three stages are apples-to-apples (same AR order,
same EWMA state) and differ only in the final standardization step.
"""
import numpy as np

from whitening.model import fit_ar_bic, _ar_residuals, _ewma_variance, _pit_normal_score, EWMA_HALFLIFE_FRAC


def historical_ablation_fit(hist: np.ndarray) -> dict:
    order, coeffs = fit_ar_bic(hist)
    resid = _ar_residuals(hist, order, coeffs, start=order)
    halflife = max(len(resid) * EWMA_HALFLIFE_FRAC, 5.0)
    initial_var = float(np.var(resid[: max(len(resid) // 10, 5)])) if len(resid) >= 10 else float(np.var(resid) + 1e-6)
    var_ewma = _ewma_variance(resid, halflife, initial_var)

    fixed_var = float(np.var(resid)) if len(resid) else initial_var  # stage 1 reference: single historical constant
    z_ar_only_hist = resid / np.sqrt(max(fixed_var, 1e-8))
    z_ar_ewma_hist = resid / np.sqrt(var_ewma)
    z_pit_hist = _pit_normal_score(z_ar_ewma_hist, np.sort(z_ar_ewma_hist))

    return {
        "order": order,
        "coeffs": coeffs,
        "halflife": halflife,
        "last_var": float(var_ewma[-1]) if len(var_ewma) else initial_var,
        "fixed_var": max(fixed_var, 1e-8),
        "hist_tail": hist[-max(order, 1):] if order > 0 else np.array([]),
        "z_ar_ewma_sorted": np.sort(z_ar_ewma_hist),
        "z_pit_hist": z_pit_hist,
    }


def build_ablation_streams(online: np.ndarray, fit: dict) -> dict:
    """Returns the three ablation z-streams plus the raw EWMA scale
    process (sigma_hat), all causal, same length as `online`."""
    order, coeffs = fit["order"], fit["coeffs"]
    full = np.concatenate([fit["hist_tail"], online]) if order > 0 else online
    start = len(fit["hist_tail"]) if order > 0 else 0
    resid = _ar_residuals(full, order, coeffs, start=start)

    var_ewma = _ewma_variance(resid, fit["halflife"], fit["last_var"])
    sigma_hat = np.sqrt(var_ewma)

    z_ar_only = resid / np.sqrt(fit["fixed_var"])
    z_ar_ewma = resid / sigma_hat
    z_ar_ewma_pit = _pit_normal_score(z_ar_ewma, fit["z_ar_ewma_sorted"])

    return {
        "z_ar_only": z_ar_only,
        "z_ar_ewma": z_ar_ewma,
        "z_ar_ewma_pit": z_ar_ewma_pit,
        "sigma_hat": sigma_hat,
    }

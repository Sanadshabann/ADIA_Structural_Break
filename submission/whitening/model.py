"""AR(p, BIC-selected) whitening -> conditional (EWMA) scale -> empirical
PIT, per an external review's suggestion: this dataset's series come from
heterogeneous underlying processes (different AR structure, tail shape,
heteroskedasticity), which is exactly the kind of cross-sectional
incomparability that TS-AUC punishes and that BOCPD's own standalone
weakness was diagnosed as ("model fit quality, heavy-tailedness etc. vary
a lot across series", docs/different_approaches_results.md). Transforming
each series into an approximately-N(0,1) "PIT residual" stream, calibrated
to *that series' own* historical null, should make different series far
more comparable at a fixed online step -- which is exactly what
cross-sectional AUC needs.

This upgrades the existing resid_cusum feature (s1/features.py) in three
ways: (1) AR order chosen by BIC instead of fixed at 1, (2) an EWMA
conditional-variance model instead of a single theoretical constant,
(3) an actual empirical-CDF PIT step instead of assuming Gaussian
residuals.

Everything here fits from the historical segment only (mu0-style setup,
legitimate non-causal use *within* history) and is applied causally to the
online segment (recursion only uses each point once it's observed).
"""
import numpy as np
from scipy.special import ndtri

MAX_AR_ORDER = 8
EWMA_HALFLIFE_FRAC = 0.1
SCALE_MODES = ("fixed", "ewma", "garch", "ecdf_only")


def fit_ar_bic(hist: np.ndarray, max_order: int = MAX_AR_ORDER) -> tuple[int, np.ndarray]:
    """Fit AR(p) for p=0..max_order via OLS, pick the order minimizing BIC.
    Returns (order, coeffs) -- coeffs is empty for order 0 (no AR structure
    detected; residuals are just the raw series)."""
    n = len(hist)
    max_order = min(max_order, max(n // 10, 0))
    if max_order == 0:
        return 0, np.array([])

    best_order, best_coeffs, best_bic = 0, np.array([]), None
    for p in range(0, max_order + 1):
        if p == 0:
            resid = hist
            k = 0
        else:
            n_eff = n - p
            if n_eff < p + 5:
                break
            design = np.column_stack([hist[p - lag: n - lag] for lag in range(1, p + 1)])
            target = hist[p:]
            coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
            resid = target - design @ coeffs
            k = p
        rss = float(np.sum(resid**2))
        n_eff = len(resid)
        if rss <= 0:
            continue
        bic = n_eff * np.log(rss / n_eff) + k * np.log(n_eff)
        if best_bic is None or bic < best_bic:
            best_bic = bic
            best_order = p
            best_coeffs = coeffs if p > 0 else np.array([])

    return best_order, best_coeffs


def _ar_residuals(full: np.ndarray, order: int, coeffs: np.ndarray, start: int) -> np.ndarray:
    """Residuals for full[start:], given AR(order) coefficients, using
    lags from `full` (which may extend before `start`, e.g. into history)."""
    if order == 0:
        return full[start:].copy()
    n = len(full)
    resid = np.empty(n - start)
    for i, t in enumerate(range(start, n)):
        pred = sum(coeffs[lag - 1] * full[t - lag] for lag in range(1, order + 1))
        resid[i] = full[t] - pred
    return resid


def _ewma_variance(resid: np.ndarray, halflife: float, initial_var: float) -> np.ndarray:
    """Causal running EWMA of squared residuals -- var[t] uses resid[t]
    itself (available once resid[t] is observed) plus everything before."""
    alpha = 1 - 0.5 ** (1.0 / max(halflife, 1e-6))
    var = np.empty(len(resid))
    v = initial_var
    for i, r in enumerate(resid):
        v = alpha * r**2 + (1 - alpha) * v
        var[i] = max(v, 1e-8)
    return var


def _fit_garch11(resid: np.ndarray) -> tuple[float | None, float | None, float | None, np.ndarray]:
    """Fit GARCH(1,1) on the historical AR residuals via the `arch` package.
    Returns (omega, alpha, beta, cond_var_hist) in the ORIGINAL residual
    scale, where cond_var_hist[t] is the standard GARCH one-step-ahead
    forecast (built from info before t, matching sigma_t^2 = omega +
    alpha*e_{t-1}^2 + beta*sigma_{t-1}^2 -- causal by construction, unlike
    the EWMA variant which folds resid[t] itself into var[t]). Falls back
    to a fixed historical variance (omega=None sentinel) if the series is
    too short or the fit is non-stationary/degenerate -- GARCH silently
    erasing a post-break variance jump is a known failure mode, but a
    degenerate/non-converged fit is worse, so we fail safe to `fixed`
    rather than risk garbage variance forecasts."""
    n = len(resid)
    fixed_var = float(np.var(resid)) if n > 1 else 1.0
    if n < 50 or fixed_var <= 0:
        return None, None, None, np.full(n, max(fixed_var, 1e-8))

    import warnings

    from arch import arch_model
    from arch.utility.exceptions import DataScaleWarning

    warnings.filterwarnings("ignore", category=DataScaleWarning)

    scale = 100.0 / (np.sqrt(fixed_var) + 1e-8)
    scaled = resid * scale
    try:
        am = arch_model(scaled, mean="Zero", vol="Garch", p=1, q=1, dist="normal")
        res = am.fit(disp="off", show_warning=False)
        omega_s = float(res.params["omega"])
        alpha_s = float(res.params["alpha[1]"])
        beta_s = float(res.params["beta[1]"])
        if alpha_s < 0 or beta_s < 0 or omega_s <= 0 or alpha_s + beta_s >= 0.999:
            raise ValueError("non-stationary or invalid GARCH fit")
        cond_var = (res.conditional_volatility ** 2) / (scale**2)
        omega = omega_s / (scale**2)
        return omega, alpha_s, beta_s, cond_var
    except Exception:
        return None, None, None, np.full(n, max(fixed_var, 1e-8))


def _garch_variance_online(resid: np.ndarray, omega, alpha, beta, last_var: float, last_resid2: float) -> np.ndarray:
    if omega is None:
        return np.full(len(resid), max(last_var, 1e-8))
    var = np.empty(len(resid))
    v_prev, r2_prev = last_var, last_resid2
    for i, r in enumerate(resid):
        v = omega + alpha * r2_prev + beta * v_prev
        v = max(v, 1e-8)
        var[i] = v
        v_prev = v
        r2_prev = r * r
    return var


def _pit_normal_score(z: np.ndarray, z_hist_sorted: np.ndarray) -> np.ndarray:
    n_hist_z = len(z_hist_sorted)
    u = np.searchsorted(z_hist_sorted, z, side="left") / (n_hist_z + 1)
    u = np.clip(u, 1.0 / (n_hist_z + 1), n_hist_z / (n_hist_z + 1))
    return ndtri(u)


def historical_whitening_fit(hist: np.ndarray, scale_mode: str = "ewma") -> dict:
    """scale_mode selects the conditional-scale null model (preprocessing-
    selection experiment, docs/preprocessing_results.md): 'fixed' (AR +
    single historical variance, no adaptation), 'ewma' (production
    default), 'garch' (GARCH(1,1) one-step-ahead forecast variance), or
    'ecdf_only' (no AR, no scale model -- empirical PIT of the raw series,
    appropriate for near-iid histories)."""
    assert scale_mode in SCALE_MODES, scale_mode
    if scale_mode == "ecdf_only":
        order, coeffs = 0, np.array([])
    else:
        order, coeffs = fit_ar_bic(hist)
    resid = _ar_residuals(hist, order, coeffs, start=order)

    extra: dict = {}
    if scale_mode == "ecdf_only":
        var_hist = np.ones(len(resid))
    elif scale_mode == "fixed":
        fixed_var = float(np.var(resid)) if len(resid) > 1 else 1.0
        var_hist = np.full(len(resid), max(fixed_var, 1e-8))
        extra["fixed_var"] = float(var_hist[0])
    elif scale_mode == "ewma":
        halflife = max(len(resid) * EWMA_HALFLIFE_FRAC, 5.0)
        initial_var = (
            float(np.var(resid[: max(len(resid) // 10, 5)])) if len(resid) >= 10 else float(np.var(resid) + 1e-6)
        )
        var_hist = _ewma_variance(resid, halflife, initial_var)
        extra["halflife"] = halflife
    else:  # garch
        omega, alpha, beta, var_hist = _fit_garch11(resid)
        extra.update(omega=omega, alpha=alpha, beta=beta,
                      last_resid2=float(resid[-1] ** 2) if len(resid) else 0.0)

    z_hist = resid / np.sqrt(var_hist)
    z_hist_sorted = np.sort(z_hist)
    # in-sample PIT of the historical residuals against themselves -- gives
    # a chronologically-ordered, approximately-N(0,1) historical reference
    # stream in the same units as the online z_pit, for building lag-vector
    # reference samples (mmd_cusum/).
    z_pit_hist = _pit_normal_score(z_hist, z_hist_sorted)
    return {
        "scale_mode": scale_mode,
        "order": order,
        "coeffs": coeffs,
        "last_var": float(var_hist[-1]) if len(var_hist) else 1.0,
        "hist_tail": hist[-max(order, 1):] if order > 0 else np.array([]),
        "z_hist_sorted": z_hist_sorted,
        "z_pit_hist": z_pit_hist,
        **extra,
    }


def build_whitening_stream_full(online: np.ndarray, fit: dict) -> tuple[np.ndarray, np.ndarray]:
    """Causal PIT-transformed ("z_pit") stream for the online segment:
    AR residual -> EWMA-standardized -> empirical PIT vs. the historical
    z-distribution -> normal-score transform. Approximately N(0,1) under
    the null of "this series' process hasn't changed", regardless of the
    original process's shape/dependence/tail structure. Also returns the
    EWMA scale process (`sigma_hat`) itself -- ablation
    (docs/preprocessing_results.md) found PIT normalization erases some
    genuine scale-change evidence that's worth exposing explicitly."""
    order, coeffs = fit["order"], fit["coeffs"]
    full = np.concatenate([fit["hist_tail"], online]) if order > 0 else online
    start = len(fit["hist_tail"]) if order > 0 else 0
    resid = _ar_residuals(full, order, coeffs, start=start)

    scale_mode = fit.get("scale_mode", "ewma")
    if scale_mode == "ecdf_only":
        var_online = np.ones(len(resid))
    elif scale_mode == "fixed":
        var_online = np.full(len(resid), fit["fixed_var"])
    elif scale_mode == "garch":
        var_online = _garch_variance_online(
            resid, fit["omega"], fit["alpha"], fit["beta"], fit["last_var"], fit["last_resid2"]
        )
    else:  # ewma
        var_online = _ewma_variance(resid, fit["halflife"], fit["last_var"])
    sigma_hat = np.sqrt(var_online)
    z = resid / sigma_hat

    return _pit_normal_score(z, fit["z_hist_sorted"]), sigma_hat


def build_whitening_stream(online: np.ndarray, fit: dict) -> np.ndarray:
    """Backward-compatible wrapper returning just z_pit (mmd_cusum/ and
    earlier callers depend on this exact signature)."""
    z_pit, _ = build_whitening_stream_full(online, fit)
    return z_pit

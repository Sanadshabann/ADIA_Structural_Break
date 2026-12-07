"""Online kernel MMD (Maximum Mean Discrepancy) change detector on the
whitened/PIT stream (whitening/), per an external review's suggestion: a
nonparametric two-sample test comparing a rolling window of recent
whitened observations against the historical reference, should catch
distributional changes the AR+EWMA+PIT model itself doesn't already
remove (marginal shape) or that the fixed AR order doesn't capture
(higher-order/nonlinear dependence).

Made tractable at 10k-series x ~500-step scale via Random Fourier
Features (RFF): approximate the RBF kernel by a finite-dimensional
explicit feature map so that MMD^2(A, B) reduces to a squared distance
between *mean* feature vectors, which is then a simple, fully causal,
fully vectorized *rolling mean* computation (no per-timestep kernel-matrix
loop) -- the same practical trick behind the recursive/constant-compute
streaming kernel-CUSUM formulations cited in the review.

Two detectors, both operating on the already-whitened z_pit stream
(whitening/model.py), not raw values:
  - marginal: scalar z_pit_t, RFF over R^1 -- catches shape/tail changes
    the AR+EWMA+PIT model doesn't already explain.
  - dependence: lag-vector [z_t, z_{t-1}, z_{t-2}, z_{t-4}], RFF over R^4
    -- catches higher-order dependence structure the fixed AR order
    doesn't capture.
"""
import numpy as np
import pandas as pd

N_RFF = 64
WINDOW = 64
LAGS = (0, 1, 2, 4)
SEED = 0


def median_heuristic_bandwidth(samples: np.ndarray) -> float:
    """samples: (n, d). Median pairwise-distance heuristic, standard
    practice for RBF kernel bandwidth selection."""
    n = min(len(samples), 200)
    if n < 2:
        return 1.0
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(samples), size=n, replace=False)
    sub = samples[idx]
    diffs = sub[:, None, :] - sub[None, :, :]
    dists = np.sqrt((diffs**2).sum(-1))
    nonzero = dists[dists > 0]
    return float(np.median(nonzero)) if len(nonzero) else 1.0


def fit_rff(d: int, bandwidth: float, n_features: int = N_RFF, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    freqs = rng.normal(0, 1.0 / max(bandwidth, 1e-6), size=(d, n_features))
    phases = rng.uniform(0, 2 * np.pi, size=n_features)
    return freqs, phases


def rff_map(X: np.ndarray, freqs: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """X: (n, d) -> (n, n_features)."""
    proj = X @ freqs + phases
    return np.sqrt(2.0 / freqs.shape[1]) * np.cos(proj)


def lag_vectors(z: np.ndarray, lags: tuple[int, ...] = LAGS) -> np.ndarray:
    """z: 1D chronological array. Returns (len(z), len(lags)), each row
    [z_t, z_{t-lag1}, ...]; the first max(lags) rows use whatever history
    is available in `z` itself (caller must prepend enough historical
    context for these to be real values, not padding)."""
    max_lag = max(lags)
    n = len(z) - max_lag
    return np.column_stack([z[max_lag - lag: max_lag - lag + n] for lag in lags])


def mmd2_rolling(ref_phi_mean: np.ndarray, online_X: np.ndarray, freqs: np.ndarray,
                  phases: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Causal rolling-window MMD^2 between `ref_phi_mean` (fixed historical
    reference, in RFF space) and a trailing window of `online_X` (also
    mapped through the same RFF), at every step."""
    phi = rff_map(online_X, freqs, phases)
    roll_mean = pd.DataFrame(phi).rolling(window, min_periods=max(window // 4, 4)).mean().values
    diff = roll_mean - ref_phi_mean[None, :]
    mmd2 = np.nansum(diff**2, axis=1)
    mmd2[np.isnan(roll_mean).any(axis=1)] = 0.0  # no evidence yet before min_periods
    return mmd2


def historical_mmd_fit(z_pit_hist: np.ndarray) -> dict:
    """Fits both detectors' RFF banks + historical reference mean vectors
    from the (chronological) in-sample historical PIT stream."""
    # marginal (scalar)
    marg_samples = z_pit_hist.reshape(-1, 1)
    marg_bw = median_heuristic_bandwidth(marg_samples)
    marg_freqs, marg_phases = fit_rff(d=1, bandwidth=marg_bw, seed=SEED)
    marg_ref_mean = rff_map(marg_samples, marg_freqs, marg_phases).mean(axis=0)

    # dependence (lag-vector)
    dep_samples = lag_vectors(z_pit_hist, LAGS)
    dep_bw = median_heuristic_bandwidth(dep_samples) if len(dep_samples) >= 2 else 1.0
    dep_freqs, dep_phases = fit_rff(d=len(LAGS), bandwidth=dep_bw, seed=SEED + 1)
    dep_ref_mean = rff_map(dep_samples, dep_freqs, dep_phases).mean(axis=0) if len(dep_samples) else np.zeros(N_RFF)

    return {
        "marg_freqs": marg_freqs, "marg_phases": marg_phases, "marg_ref_mean": marg_ref_mean,
        "dep_freqs": dep_freqs, "dep_phases": dep_phases, "dep_ref_mean": dep_ref_mean,
        "hist_tail_for_lags": _fixed_length_tail(z_pit_hist, max(LAGS)),
    }


def _fixed_length_tail(z: np.ndarray, length: int) -> np.ndarray:
    """Exactly `length` elements: the true tail if history is long enough,
    otherwise the tail padded (by repeating the earliest available value)
    so lag-vector construction always has a well-defined starting point."""
    if len(z) >= length:
        return z[-length:]
    if len(z) == 0:
        return np.zeros(length)
    return np.concatenate([np.full(length - len(z), z[0]), z])


def build_mmd_streams(z_pit_online: np.ndarray, fit: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns (marginal_mmd2, dependence_mmd2), both causal, same length
    as z_pit_online."""
    marg_mmd2 = mmd2_rolling(
        fit["marg_ref_mean"], z_pit_online.reshape(-1, 1), fit["marg_freqs"], fit["marg_phases"]
    )

    # tail is exactly max(LAGS) long, so lag_vectors(padded) has exactly
    # len(z_pit_online) rows -- no alignment arithmetic needed.
    padded = np.concatenate([fit["hist_tail_for_lags"], z_pit_online])
    dep_X = lag_vectors(padded, LAGS)
    assert len(dep_X) == len(z_pit_online)
    dep_mmd2 = mmd2_rolling(fit["dep_ref_mean"], dep_X, fit["dep_freqs"], fit["dep_phases"])

    return marg_mmd2, dep_mmd2

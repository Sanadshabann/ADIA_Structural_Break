"""PIT-orthogonal score-test features (per external review): the whitening
PIT stream u_t = Phi(z_pit_t) should be approximately Uniform(0,1) under
the null of "this series' process hasn't changed". Rather than another
collection of ad-hoc skew/kurtosis/tail statistics, exploit the null
directly via normalized (shifted) Legendre polynomials phi_1..phi_K on
[0,1], orthonormal under U~Uniform(0,1): E[phi_k(U)]=0, E[phi_j phi_k]=
delta_jk. Windowed sums of phi_k(u_t) are then standardized score
statistics -- different distributional changes (location/scale/tail/etc.)
should load onto different basis directions, and lagged cross-products
phi_j(u_t)*phi_k(u_{t-l}) target copula/dependence changes even when the
marginal PIT stays uniform.

Causal throughout: all window sums use only points up to and including t,
and are exactly 0 before the window is fully populated (no partial-window
bias, matching the two_sample/ convention). No running maxima.
"""
import numpy as np
import pandas as pd

MARGINAL_WINDOWS = (5, 10, 20, 40, 80, 160)
K_MARGINAL = 6

DEP_WINDOW = 40
DEP_LAGS = (1, 2, 5)
DEP_MAX_DEGREE = 3


def legendre_phi(u: np.ndarray, K: int) -> np.ndarray:
    """Normalized shifted Legendre polynomials phi_1(u)..phi_K(u), u in
    [0,1]. phi_k(u) = sqrt(2k+1) * P_k(2u-1) where P_k is the standard
    Legendre polynomial -- orthonormal under U~Uniform(0,1) since
    integral_0^1 P_j(2u-1) P_k(2u-1) du = delta_jk / (2k+1).
    Returns shape [K, len(u)]."""
    x = 2.0 * u - 1.0
    n = len(u)
    P = np.empty((K + 1, n))
    P[0] = 1.0
    if K >= 1:
        P[1] = x
    for k in range(2, K + 1):
        P[k] = ((2 * k - 1) * x * P[k - 1] - (k - 1) * P[k - 2]) / k
    return np.stack([np.sqrt(2 * k + 1) * P[k] for k in range(1, K + 1)])


def _causal_window_sum(cum: np.ndarray, n: int, w: int) -> np.ndarray:
    """cum: [.., n+1] inclusive-prefix-sum (cum[..., 0]=0). Returns the
    trailing window-w sum ending at each t, zero before the window is
    fully populated (t < w-1)."""
    idx = np.arange(n)
    start = np.maximum(idx - w + 1, 0)
    out = cum[..., idx + 1] - cum[..., start]
    valid = idx >= w - 1
    out = out * valid  # broadcasts over leading dims
    return out


def build_pit_marginal_features(u: np.ndarray, index, windows=MARGINAL_WINDOWS, K: int = K_MARGINAL) -> pd.DataFrame:
    """Variant A: Z_{k,w}(t) = (1/sqrt(w)) * sum_{j=t-w+1}^t phi_k(u_j),
    plus the omnibus energy Q_w(t) = sum_k Z_{k,w}(t)^2."""
    n = len(u)
    phi = legendre_phi(u, K)  # [K, n]
    cum = np.concatenate([np.zeros((K, 1)), np.cumsum(phi, axis=1)], axis=1)  # [K, n+1]

    feats = {}
    for w in windows:
        z = _causal_window_sum(cum, n, w) / np.sqrt(w)  # [K, n]
        for k in range(K):
            feats[f"pit_z{k + 1}_w{w}"] = z[k]
        feats[f"pit_Q_w{w}"] = np.sum(z**2, axis=0)
    return pd.DataFrame(feats, index=index)


def build_pit_dependence_features(u: np.ndarray, index, lags=DEP_LAGS, max_degree: int = DEP_MAX_DEGREE,
                                   window: int = DEP_WINDOW) -> pd.DataFrame:
    """Variant B: C_{jk,l}(t) = (1/sqrt(w)) * sum phi_j(u_t) phi_k(u_{t-l})
    over the trailing window -- targets copula/dependence changes even
    when the marginal PIT stays uniform."""
    n = len(u)
    phi = legendre_phi(u, max_degree)  # [D, n]

    feats = {}
    for l in lags:
        prod = np.zeros((max_degree, max_degree, n))
        if n > l:
            # prod[j, k, t] = phi[j, t] * phi[k, t-l], for t >= l
            prod[:, :, l:] = phi[:, None, l:] * phi[None, :, :n - l]
        cum = np.concatenate([np.zeros((max_degree, max_degree, 1)), np.cumsum(prod, axis=2)], axis=2)
        s = _causal_window_sum(cum, n, window) / np.sqrt(window)  # [D, D, n]
        # also zero out the first `l` points where the lag itself isn't defined yet
        s[:, :, :l] = 0.0
        for j in range(max_degree):
            for k in range(max_degree):
                feats[f"pit_dep_j{j + 1}k{k + 1}_l{l}"] = s[j, k]
    return pd.DataFrame(feats, index=index)

"""Low-dimensional evidence-vector construction for the meta-GRU temporal-
integration experiment: inputs are EXISTING detector outputs (S1, S2,
BOCPD, whitening scale-change), not raw series -- the hypothesis under
test is evidence integration over time, not another feature extractor.
~14 dims, matching the requested 8-15 range."""
import numpy as np

FEATURE_NAMES = [
    "s1", "s2", "s1_minus_s2",
    "delta_s1", "delta_s2",
    "bocpd_score", "scale_log_diff",
    "log_rel_t",
    "ewma_s1_5", "ewma_s1_20", "ewma_s2_5", "ewma_s2_20",
    "logit_s1", "logit_s2",
]


def _clipped_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _ewma(x: np.ndarray, halflife: float) -> np.ndarray:
    alpha = 1 - 0.5 ** (1.0 / max(halflife, 1e-6))
    out = np.empty_like(x, dtype=np.float64)
    v = float(x[0])
    for i, xi in enumerate(x):
        v = alpha * xi + (1 - alpha) * v
        out[i] = v
    return out


def build_evidence_features(s1: np.ndarray, s2: np.ndarray, bocpd_score: np.ndarray,
                             scale_log_diff: np.ndarray, rel_t: np.ndarray) -> np.ndarray:
    """All inputs 1D arrays of equal length (one series' online segment,
    chronological order). Returns [T, len(FEATURE_NAMES)] float32."""
    delta_s1 = np.diff(s1, prepend=s1[0])
    delta_s2 = np.diff(s2, prepend=s2[0])
    log_rel_t = np.log1p(rel_t)  # causal -- uses only elapsed time so far, never the eventual series length

    feats = np.stack([
        s1, s2, s1 - s2,
        delta_s1, delta_s2,
        bocpd_score, scale_log_diff,
        log_rel_t,
        _ewma(s1, 5), _ewma(s1, 20), _ewma(s2, 5), _ewma(s2, 20),
        _clipped_logit(s1), _clipped_logit(s2),
    ], axis=1)
    return feats.astype(np.float32)

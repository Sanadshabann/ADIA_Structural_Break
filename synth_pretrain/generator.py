"""Synthetic controlled-change generator (moonshot #2, per external
review): manufactures pseudo-breaks from clean historical segments with
KNOWN change type, location, and magnitude -- for pretraining an encoder
to recognize "what structural change looks like" before any real labels
are involved. Different from the earlier two-sample model (trained
directly on weak real tau labels, which failed) and from generic row-
augmentation (the forum's own synthetic-augmentation attempt returned
only +0.0013)."""
import numpy as np

TRANSFORM_TYPES = ["mean_shift", "scale_shift", "tail_inflate", "ar_change", "vol_cluster", "nonlinear_warp"]


def apply_transform(segment: np.ndarray, transform_type: str, magnitude: float, rng: np.random.Generator) -> np.ndarray:
    std = float(segment.std()) + 1e-8
    if transform_type == "mean_shift":
        return segment + magnitude * std
    if transform_type == "scale_shift":
        return segment * (1.0 + magnitude)
    if transform_type == "tail_inflate":
        n = len(segment)
        shock_mask = rng.random(n) < 0.08
        shocks = rng.standard_t(df=2.5, size=n) * std * abs(magnitude)
        out = segment.copy()
        out[shock_mask] = out[shock_mask] + shocks[shock_mask]
        return out
    if transform_type == "ar_change":
        phi = float(np.clip(magnitude, -0.9, 0.9))
        out = segment.copy()
        for t in range(1, len(out)):
            out[t] = phi * out[t - 1] + (1 - abs(phi)) * segment[t]
        return out
    if transform_type == "vol_cluster":
        n = len(segment)
        z = segment / std
        var = 1.0
        out_var = np.empty(n)
        for t in range(n):
            var = 0.05 + 0.9 * var + 0.25 * abs(magnitude) * z[t] ** 2
            out_var[t] = var
        return segment * np.sqrt(np.clip(out_var, 0.1, 20.0))
    if transform_type == "nonlinear_warp":
        z = segment / std
        warped = np.sign(z) * (np.abs(z) ** (1.0 + abs(magnitude)))
        return warped * std
    raise ValueError(transform_type)


def sample_synthetic_example(hist: np.ndarray, rng: np.random.Generator, min_len: int = 40, max_len: int = 300):
    """Returns (window, has_change, type_idx, c) or None if hist too short.
    type_idx is -1 when has_change=0. c is the change location within the
    returned window (only meaningful when has_change=1)."""
    n = len(hist)
    if n < 2 * min_len:
        return None
    total_len = int(rng.integers(min_len, min(n, max_len) + 1))
    start = int(rng.integers(0, n - total_len + 1))
    window = hist[start:start + total_len].copy()

    has_change = rng.random() < 0.5
    if not has_change:
        return window, 0, -1, total_len

    c = int(rng.integers(int(total_len * 0.2), int(total_len * 0.8) + 1))
    type_idx = int(rng.integers(0, len(TRANSFORM_TYPES)))
    ttype = TRANSFORM_TYPES[type_idx]
    sign = rng.choice([-1.0, 1.0]) if ttype in ("mean_shift", "scale_shift") else 1.0
    magnitude = float(rng.uniform(0.4, 1.6)) * sign
    post = apply_transform(window[c:], ttype, magnitude, rng)
    window = np.concatenate([window[:c], post])
    return window, 1, type_idx, c

"""Compact 2D time x quantile-bin occupancy image (moonshot #1, per
external review) -- exposes distribution shape and how it evolves over
time as a spatial pattern, without hand-picking statistics. Quantile
edges are calibrated from the HISTORICAL segment (causal: history is
fully known before online starts), matching the whitening PIT
convention used throughout this project."""
import numpy as np


def build_time_quantile_image(values: np.ndarray, hist_quantile_edges: np.ndarray,
                               n_time_bins: int = 32) -> np.ndarray:
    """values: 1D array (the window to encode). hist_quantile_edges: sorted
    edges from historical quantiles (len = n_quantile_bins - 1). Returns
    [n_time_bins, n_quantile_bins] occupancy-density image."""
    n = len(values)
    n_quantile_bins = len(hist_quantile_edges) + 1
    bin_idx = np.searchsorted(hist_quantile_edges, values)  # 0..n_quantile_bins-1

    time_bin_edges = np.linspace(0, n, n_time_bins + 1).astype(int)
    image = np.zeros((n_time_bins, n_quantile_bins), dtype=np.float32)
    for i in range(n_time_bins):
        lo, hi = time_bin_edges[i], time_bin_edges[i + 1]
        if hi <= lo:
            continue
        chunk = bin_idx[lo:hi]
        counts = np.bincount(chunk, minlength=n_quantile_bins).astype(np.float32)
        image[i] = counts / max(len(chunk), 1)
    return image


def historical_quantile_edges(hist: np.ndarray, n_quantile_bins: int = 16) -> np.ndarray:
    qs = np.linspace(0, 1, n_quantile_bins + 1)[1:-1]
    return np.quantile(hist, qs)

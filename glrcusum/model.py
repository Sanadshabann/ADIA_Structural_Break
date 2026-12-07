"""GLR-CUSUM: likelihood-ratio CUSUM using a real historical density model
(KDE, capturing distribution *shape* -- skew, multimodality, heavy tails --
which a Gaussian-only model like bocpd/model.py cannot see) rather than
hand-picked moments.

At each online step, compare the point's likelihood under the fixed
historical KDE vs. a KDE fit to a trailing window of recent online points
(the "recent" model implements the GLR test's MLE-in-place-of-unknown-
post-change-parameters idea, non-parametrically). Accumulate the
log-likelihood-ratio via one-sided CUSUM (Page's test).

Causality: the recent-window KDE used to score x_t is built from points
strictly BEFORE x_t (buffer updated only after scoring) -- scoring x_t under
a density that already includes x_t would be circular/overfit.
"""
from collections import deque

import numpy as np

MIN_WINDOW_POINTS = 10
BW_FLOOR = 0.1


def kde_logpdf(x: float, data: np.ndarray, bandwidth: float) -> float:
    diffs = (x - data) / bandwidth
    log_kernel = -0.5 * diffs**2 - 0.5 * np.log(2 * np.pi) - np.log(bandwidth)
    m = log_kernel.max()
    return float(m + np.log(np.sum(np.exp(log_kernel - m))) - np.log(len(data)))


def silverman_bw(data: np.ndarray) -> float:
    std = data.std()
    n = len(data)
    return max(1.06 * std * n ** (-1 / 5), BW_FLOOR) if std > 1e-6 else BW_FLOOR


class GLRCUSUM:
    def __init__(self, hist: np.ndarray, window: int = 50, hist_subsample: int = 500, slack: float = 0.0):
        rng = np.random.default_rng(0)
        self.hist_data = (
            rng.choice(hist, size=hist_subsample, replace=False) if len(hist) > hist_subsample else hist
        )
        self.hist_bw = silverman_bw(self.hist_data)
        self.window = window
        self.buffer = deque(maxlen=window)
        self.cusum = 0.0
        self.slack = slack

    def update(self, x: float) -> float:
        log_p_hist = kde_logpdf(x, self.hist_data, self.hist_bw)

        if len(self.buffer) >= MIN_WINDOW_POINTS:
            buf = np.asarray(self.buffer, dtype=np.float64)
            bw = silverman_bw(buf)
            log_p_recent = kde_logpdf(x, buf, bw)
        else:
            log_p_recent = log_p_hist

        llr = log_p_recent - log_p_hist - self.slack
        self.cusum = max(0.0, self.cusum + llr)
        self.buffer.append(x)
        return self.cusum

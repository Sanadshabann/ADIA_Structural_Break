"""Incremental version of s1/preprocessing.py::expanding_rescale -- the
winning preprocessing choice all of S1's features are built on top of.

The batch version only recomputes median/IQR at a sparse fixed checkpoint
schedule (8, 16, 32, 64, 128, 256, 512, 750 online steps), not every step,
and forward-fills the reference in between -- so an *exact* streaming port
is genuinely cheap (per the external review's "exact first, optimize
second" guidance): maintain the full growing buffer of every value seen
so far and recompute exact median/IQR order statistics at the same sparse
checkpoints, rather than reaching for an approximate streaming quantile
estimator that isn't needed at this data scale (at most a few thousand
points per series).

Update-before-score semantics: the checkpoint at online step count t=c
(0-indexed steps 0..c-1 already processed) refreshes the reference used
starting with the *next* point (step index c) -- exactly matching the
batch version's checkpoint boundaries (`out[start:stop]` where
`start=n_hist+c`). No knowledge of the eventual total online length is
required (checkpoints simply stop firing once the list is exhausted).
"""
import numpy as np

CHECKPOINTS = (8, 16, 32, 64, 128, 256, 512, 750)


def _median_iqr_scale(values) -> tuple[float, float]:
    arr = np.asarray(values)
    median = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    scale = max(float(q75 - q25) / 1.349, 1e-6)
    return median, scale


class ExpandingRescaleState:
    def __init__(self, x_historical):
        # buffer holds every value seen so far (history, then online) in
        # its original dtype -- no forced cast, matching the whitening
        # port's lesson about silent float32->float64 promotion (though
        # expanding_rescale's *output* is float64 by explicit construction
        # in the batch reference, `np.empty_like(full, dtype=np.float64)`,
        # so the risk here is lower -- kept anyway for consistency).
        self.buffer = list(x_historical)
        self.median, self.scale = _median_iqr_scale(self.buffer)
        self.t = 0  # count of online points already processed
        self._checkpoints_remaining = list(CHECKPOINTS)

        # s1/build_cache_preprocessed.py calls historical_stats() on the
        # *rescaled* history (expanding_rescale's own first output), not
        # raw -- expose it so callers can build that reference the same way.
        hist_arr = np.asarray(x_historical, dtype=np.float64)
        self.hist_rescaled = (hist_arr - self.median) / self.scale

    def update(self, x) -> float:
        if self._checkpoints_remaining and self.t == self._checkpoints_remaining[0]:
            self.median, self.scale = _median_iqr_scale(self.buffer)
            self._checkpoints_remaining.pop(0)

        x_scaled = (x - self.median) / self.scale

        self.buffer.append(x)
        self.t += 1
        return float(x_scaled)

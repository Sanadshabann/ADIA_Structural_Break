"""Incremental AR+EWMA+PIT whitening state for the streaming port.

whitening/model.py's `build_whitening_stream_full` computes the same
recursion but takes the *entire* online array at once (a batch/vectorized
research convenience, legitimate there since training sees the whole
online segment). This reimplements the identical math as a true
`.update(x)`-per-point state object -- the AR prediction, EWMA variance
update, and PIT lookup are unchanged; only the control flow changes from
"loop over a numpy array" to "one call per observed point, with state
persisted between calls."

Update-before-score semantics: `.update(x_t)` returns the whitened
quantities *including* x_t (the residual IS "how surprising was x_t"),
matching whitening/model.py's construction and the frozen golden traces.

Equivalence with whitening/model.py verified by scripts/verify_whitening.py
against frozen_oracle/golden_traces_s1.parquet.
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit  # noqa: E402


class WhiteningState:
    def __init__(self, x_historical):
        # Deliberately NOT forcing dtype=float64: X_train.parquet's "value"
        # column is float32, and the research pipeline
        # (whitening/build_cache.py) never casts it either -- historical_
        # whitening_fit's internal arithmetic then runs in float32 (or
        # whatever numpy's automatic promotion gives), and that incidental
        # precision is baked into the frozen golden traces. Casting here
        # would silently diverge from the oracle after enough EWMA-
        # recursion steps (confirmed empirically: max diff without this
        # comment's fix was ~2e-3 in z_pit, entirely from this).
        hist = np.asarray(x_historical)
        fit = historical_whitening_fit(hist)

        self.order = fit["order"]
        self.coeffs = fit["coeffs"]
        self.halflife = fit["halflife"]
        self.alpha = 1 - 0.5 ** (1.0 / max(self.halflife, 1e-6))
        self.z_hist_sorted = fit["z_hist_sorted"]
        self.n_hist_z = len(self.z_hist_sorted)

        self.var = fit["last_var"]
        self.sigma_hist_ref = float(np.sqrt(fit["last_var"]))
        self.prev_log_sigma = float(np.log(max(self.sigma_hist_ref, 1e-8)))

        # buffer of the last `order` raw values, seeded from history, in
        # chronological order (buffer[-1] = most recent) -- matches
        # whitening/model.py's `hist_tail` exactly. Deliberately NOT
        # `.tolist()`: that converts float32 array elements to Python
        # floats, the same silent precision-promotion bug as the order=0
        # `resid` fix above, just for AR order>0's `pred` computation
        # instead.
        self.buffer = deque(fit["hist_tail"], maxlen=max(self.order, 1))

    def update(self, x: float) -> dict:
        if self.order == 0:
            # No arithmetic at all here (not "x - 0.0"): the batch
            # reference's resid for order=0 is `full[start:].copy()`, a
            # pure copy with no subtraction, which stays in the input's
            # native dtype (float32, since X_train.parquet stores values
            # as float32). Computing `x - 0.0` instead silently promotes
            # to float64 via the Python-float operand, giving a measurably
            # different (if tiny per-step) rounding path that compounds
            # over a long EWMA recursion -- confirmed empirically as the
            # source of a ~2e-3 z_pit divergence before this fix.
            resid = x
        else:
            # The batch reference's order>0 path stores residuals via
            # `np.empty(n - start)` (whitening/model.py::_ar_residuals),
            # which defaults to float64 -- a silent promotion the order=0
            # path above does NOT get (there it's a same-dtype `.copy()`).
            # That accidental float64 upgrade means all subsequent EWMA
            # arithmetic runs at true float64 precision for order>0
            # series specifically. Replicating it exactly (not "fixing"
            # it) since the goal is matching the frozen oracle, not
            # improving on it.
            pred = sum(self.coeffs[lag - 1] * self.buffer[-lag] for lag in range(1, self.order + 1))
            resid = np.float64(x - pred)

        self.var = max(self.alpha * resid**2 + (1 - self.alpha) * self.var, 1e-8)
        sigma_hat = float(np.sqrt(self.var))
        z = resid / sigma_hat

        u = np.searchsorted(self.z_hist_sorted, z, side="left") / (self.n_hist_z + 1)
        u = np.clip(u, 1.0 / (self.n_hist_z + 1), self.n_hist_z / (self.n_hist_z + 1))
        z_pit = float(ndtri(u))

        scale_ratio = sigma_hat / self.sigma_hist_ref
        log_sigma = float(np.log(max(sigma_hat, 1e-8)))
        scale_log_diff = log_sigma - self.prev_log_sigma
        self.prev_log_sigma = log_sigma

        if self.order > 0:
            self.buffer.append(x)

        return {
            "z_pit": z_pit,
            "sigma_hat": sigma_hat,
            "scale_ratio": scale_ratio,
            "scale_log_diff": scale_log_diff,
        }

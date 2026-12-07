"""Incremental BOCPD + rel_t/log_rel_t state for the streaming port.

BOCPD (bocpd/model.py) was already built streaming-native from day one --
`.update(x)` returns the score *after* incorporating x, matching the
research pipeline's construction exactly
(bocpd/build_cache.py: `model.update(float(x))` per point). Porting it
here is reuse, not reimplementation: the only new code is `rel_t`, a
trivial 0-indexed counter, and the wiring together.

Update-before-score semantics (explicit per the external review's
warning): at the moment a caller has just called `.update(x_t)`, the
returned `bocpd_score` reflects "changepoint probability including x_t",
and `rel_t` equals the number of *prior* online points already seen
(0 for the first point) -- both match the frozen golden traces by
construction, verified in scripts/verify_bocpd_rel.py.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bocpd.model import BOCPD, historical_prior  # noqa: E402

HAZARD_LAMBDA = 1000
KAPPA0_CAP = 100


class BocpdRelState:
    def __init__(self, x_historical):
        hist = np.asarray(x_historical, dtype=np.float64)
        mu0, kappa0, alpha0, beta0 = historical_prior(hist, KAPPA0_CAP)
        self._bocpd = BOCPD(mu0, kappa0, alpha0, beta0, HAZARD_LAMBDA)
        self._n = 0

    def update(self, x: float) -> dict:
        bocpd_score = self._bocpd.update(x)
        rel_t = float(self._n)
        self._n += 1
        return {
            "bocpd_score": bocpd_score,
            "rel_t": rel_t,
            "log_rel_t": float(np.log1p(rel_t)),
        }

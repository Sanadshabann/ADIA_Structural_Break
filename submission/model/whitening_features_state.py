"""Incremental version of whitening/features.py's derived-feature recipe
(CUSUM, tail-mass, rolling mean/var on the whitened z_pit stream). Takes
z_pit (and the scale features, already computed by model/whitening_state.py's
WhiteningState) one point at a time and maintains the running state needed
to reproduce each pandas .expanding()/.rolling() computation exactly.

Update-before-score: `.update(z_pit_t)` returns features that already
incorporate z_pit_t (matches whitening/features.py's `.expanding().mean()`/
`.rolling().mean()`, which include the current row by pandas convention).
"""
from collections import deque

import numpy as np
from scipy.stats import norm

CUSUM_SLACK = 0.5
TAIL_THRESHOLDS = (2.0, 3.0)
ROLL_WINDOWS = (32, 128)
MAX_ROLL_WINDOW = max(ROLL_WINDOWS)
ROLL_MIN_PERIODS = 5

_NULL_TAIL_RATE = {k: float(2 * norm.sf(k)) for k in TAIL_THRESHOLDS}


class WhiteningFeaturesState:
    def __init__(self):
        self.n = 0
        self.c_pos = 0.0
        self.c_neg = 0.0
        # pandas' .cummin() seeds its running minimum from the *first*
        # actual value, not an external floor -- seeding at 0.0 here was
        # wrong whenever the first c_pos/c_neg happens to be positive
        # (confirmed as the cause of large, isolated first-step CUSUM
        # mismatches against the golden traces).
        self.c_pos_min = float("inf")
        self.c_neg_min = float("inf")
        self.tail_exceed_count = {k: 0 for k in TAIL_THRESHOLDS}
        self.buffer = deque(maxlen=MAX_ROLL_WINDOW)

    def update(self, z_pit: float) -> dict:
        self.n += 1
        n = self.n

        self.c_pos += z_pit - CUSUM_SLACK
        self.c_neg += -z_pit - CUSUM_SLACK
        self.c_pos_min = min(self.c_pos_min, self.c_pos)
        self.c_neg_min = min(self.c_neg_min, self.c_neg)
        s_pos = self.c_pos - self.c_pos_min
        s_neg = self.c_neg - self.c_neg_min
        whiten_cusum = max(s_pos, s_neg) / np.sqrt(n)

        feats = {"whiten_cusum": whiten_cusum}
        for k in TAIL_THRESHOLDS:
            if abs(z_pit) > k:
                self.tail_exceed_count[k] += 1
            feats[f"whiten_tail_diff_{int(k)}sigma"] = self.tail_exceed_count[k] / n - _NULL_TAIL_RATE[k]

        self.buffer.append(z_pit)
        for w in ROLL_WINDOWS:
            window = list(self.buffer)[-w:] if len(self.buffer) > w else list(self.buffer)
            if len(window) < ROLL_MIN_PERIODS:
                feats[f"whiten_roll_mean_{w}"] = 0.0
                feats[f"whiten_roll_var_{w}"] = 0.0
            else:
                arr = np.asarray(window)
                feats[f"whiten_roll_mean_{w}"] = float(arr.mean())
                feats[f"whiten_roll_var_{w}"] = float(arr.var(ddof=0)) - 1.0

        return feats

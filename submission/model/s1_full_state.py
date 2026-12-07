"""Combines every ported component (expanding_rescale, S1 features, BOCPD,
rel_t, whitening) into the exact feature vector the S1 XGBoost model
(model/s1_training.py) is trained on. This is the per-series streaming
state object model/structural_break.py's infer() drives;
scripts/verify_s1_full.py checks its scored output against the frozen
research oracle's golden `s1_score` column.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.bocpd_rel import BocpdRelState  # noqa: E402
from model.expanding_rescale_state import ExpandingRescaleState  # noqa: E402
from model.s1_features_state import S1FeaturesState, historical_stats  # noqa: E402
from model.s1_training import FEATURE_COLS  # noqa: E402
from model.whitening_features_state import WhiteningFeaturesState  # noqa: E402
from model.whitening_state import WhiteningState  # noqa: E402


class S1FullState:
    def __init__(self, x_historical):
        self.rescale = ExpandingRescaleState(x_historical)
        hs = historical_stats(self.rescale.hist_rescaled)
        self.s1 = S1FeaturesState(hs)
        self.bocpd_rel = BocpdRelState(x_historical)
        self.whiten = WhiteningState(x_historical)
        self.whiten_feats = WhiteningFeaturesState()

    def update(self, x) -> dict:
        x_r = self.rescale.update(x)
        feats = dict(self.s1.update(x_r))
        feats.update(self.bocpd_rel.update(x))
        w_out = self.whiten.update(x)
        self.last_z_pit = w_out["z_pit"]  # reused by model/ortho_state.py (same whitened stream)
        feats["scale_ratio"] = w_out["scale_ratio"]
        feats["scale_log_diff"] = w_out["scale_log_diff"]
        feats.update(self.whiten_feats.update(w_out["z_pit"]))
        return feats

    def feature_vector(self, feats: dict) -> list:
        return [feats[c] for c in FEATURE_COLS]

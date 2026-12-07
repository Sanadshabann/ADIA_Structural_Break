"""Reconstructs the current ~0.6260 research-best ensemble score on the
canonical val set, for use as the comparison baseline in Stage 1.5
(distinct from the harness's frozen 0.6225 artifact, which stays
unmodified). Built from saved Stage 0.75 predictions -- no retraining."""
import pandas as pd

WEIGHTS = {"xgb": 0.1, "CatBoost-deep": 0.4, "ExtraTrees": 0.2, "RandomForest": 0.3}
S2_ALPHA = 0.90  # component-replacement metric B weight from Stage 0.75


def load_current_best():
    preds = pd.read_parquet("artifacts/ensemble_diversity_stage3_val_preds.parquet")
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")

    s1_ensemble = sum(w * preds[col] for col, w in WEIGHTS.items())
    s2 = base.loc[s1_ensemble.index, "s2_score"]
    current_best = S2_ALPHA * s1_ensemble + (1 - S2_ALPHA) * s2
    target = preds["target"]
    return current_best, target, s1_ensemble, s2

"""Step 0 of the streaming port (per external review): freeze the exact
research pipeline that produced 0.6225 TS-AUC as an immutable reference --
pinned hyperparameters, a persisted (never-before-saved) trained S1
XGBoost model, and per-series golden traces (every intermediate feature
column, not just the final score) for a validation subset. Everything
downstream (the streaming port + its equivalence harness) is checked
against this frozen snapshot, not against re-running research scripts,
so a future accidental change to research code can't silently move the
target.

Run: python scripts/freeze_oracle.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
ALPHA = 0.8
OUT_DIR = Path("frozen_oracle")
N_GOLDEN_SERIES = 50


def main():
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")

    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    print(f"feature_cols ({len(feature_cols)}): {feature_cols}")

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)

    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])

    val_df = data.loc[val_mask, []].copy()
    val_df["s1_score"] = clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]
    val_df["target"] = data.loc[val_mask, "target"]
    s1_auc = ts_auc(val_df.rename(columns={"s1_score": "score"})[["score", "target"]], "score")
    print(f"S1(frozen) alone TS-AUC: {s1_auc:.4f} (expect ~0.6211)")

    # --- S2-B(v2) predictions for the same val split, to reconfirm the
    # full ensemble number with THIS exact frozen S1 model. ---
    from scripts.final_ensemble_v2 import s2b_predictions  # noqa: E402
    X = pd.read_parquet("Data/X_train.parquet")
    y = pd.read_parquet("Data/y_train.parquet")
    s2_pred = s2b_predictions(val_ids, X, y)
    combined = val_df[["s1_score", "target"]].join(s2_pred, how="inner")
    combined["score"] = ALPHA * combined["s1_score"] + (1 - ALPHA) * combined["s2_score"]
    ens_auc = ts_auc(combined, "score")
    print(f"Full ensemble (alpha={ALPHA}) TS-AUC: {ens_auc:.4f} (expect ~0.6225)")

    # --- persist everything ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, OUT_DIR / "s1_xgb_model.joblib")
    np.save(OUT_DIR / "train_ids.npy", train_ids)
    np.save(OUT_DIR / "val_ids.npy", val_ids)
    val_df.to_parquet(OUT_DIR / "val_predictions_s1.parquet")

    metadata = {
        "frozen_TS_AUC": {"s1_alone": round(s1_auc, 4), "ensemble": round(ens_auc, 4)},
        "seed": SEED,
        "ensemble_alpha": ALPHA,
        "feature_cols": feature_cols,
        "s1_families": {k: v for k, v in FAMILIES.items()},
        "whitening_cols": list(WHITEN_COLS),
        "xgb_params": {
            "n_estimators": 200, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
        },
        "bocpd_params": {"hazard_lambda": 1000, "kappa0_cap": 100},
        "whitening_params": {"max_ar_order": 8, "ewma_halflife_frac": 0.1},
        "expanding_rescale_checkpoints": [8, 16, 32, 64, 128, 256, 512, 750],
        "gru_artifact_dir": "artifacts/model_gru_v2",
        "train_val_split": "GroupShuffleSplit(test_size=0.2, random_state=0)",
    }
    with open(OUT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved model, ids, val predictions, metadata -> {OUT_DIR}/")

    # --- golden per-series traces (every feature column, not just the
    # final score) for a validation subset, for the equivalence harness ---
    rng = np.random.default_rng(SEED)
    golden_ids = rng.choice(val_ids, size=min(N_GOLDEN_SERIES, len(val_ids)), replace=False)
    golden_mask = data.index.get_level_values("id").isin(golden_ids)
    golden_df = data.loc[golden_mask, feature_cols + ["target"]].copy()
    golden_df["s1_score"] = clf.predict_proba(data.loc[golden_mask, feature_cols])[:, 1]
    golden_df.to_parquet(OUT_DIR / "golden_traces_s1.parquet")
    np.save(OUT_DIR / "golden_ids.npy", golden_ids)
    print(f"Saved {len(golden_ids)}-series golden traces "
          f"({golden_df.shape[0]} rows, {golden_df.shape[1]} cols) -> {OUT_DIR}/golden_traces_s1.parquet")


if __name__ == "__main__":
    main()

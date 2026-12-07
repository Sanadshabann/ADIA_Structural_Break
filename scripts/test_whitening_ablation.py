"""Ablates the whitening pipeline (AR only -> AR+EWMA -> AR+EWMA+PIT) to
see which stage(s) carry distinct incremental value on top of
S1-expanding+BOCPD+rel_t, and separately tests the explicit scale-process
features. Per an external review's suggestion: some stage's information
might be complementary rather than strictly subsumed by the next."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.scale_features import FEATURE_COLS as SCALE_COLS, CORE_FEATURE_COLS as SCALE_CORE_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0


def run(feature_cols, data, train_ids, val_ids, label):
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    val_df = data.loc[val_mask, []].copy()
    val_df["score"] = clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]
    val_df["target"] = data.loc[val_mask, "target"]
    auc = ts_auc(val_df, "score")
    print(f"  {label:55s} n_feat={len(feature_cols):3d}  TS-AUC={auc:.4f}")
    return auc


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    ablation = pd.read_parquet("whitening/cache/ablation_2000.parquet")

    data = s1.join(bocpd, how="inner").join(ablation, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])
    print(f"combined shape: {data.shape}")

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    base_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"]

    stage_cols = {
        stage: [c for c in ablation.columns if c.startswith(f"{stage}__")]
        for stage in ["z_ar_only", "z_ar_ewma", "z_ar_ewma_pit"]
    }

    run(base_cols, data, train_ids, val_ids, "baseline (S1-expanding+BOCPD+rel_t)")
    run(base_cols + stage_cols["z_ar_only"], data, train_ids, val_ids, "+ AR only")
    run(base_cols + stage_cols["z_ar_ewma"], data, train_ids, val_ids, "+ AR+EWMA")
    run(base_cols + stage_cols["z_ar_ewma_pit"], data, train_ids, val_ids, "+ AR+EWMA+PIT (= production whitening)")
    run(base_cols + stage_cols["z_ar_only"] + stage_cols["z_ar_ewma"] + stage_cols["z_ar_ewma_pit"],
        data, train_ids, val_ids, "+ all three stages together")

    run(base_cols + stage_cols["z_ar_ewma_pit"] + SCALE_COLS, data, train_ids, val_ids,
        "+ AR+EWMA+PIT + scale features (incl. running_max)")
    run(base_cols + stage_cols["z_ar_ewma_pit"] + SCALE_CORE_COLS, data, train_ids, val_ids,
        "+ AR+EWMA+PIT + scale features (core only, no running_max)")


if __name__ == "__main__":
    main()

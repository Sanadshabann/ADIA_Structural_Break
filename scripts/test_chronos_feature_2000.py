"""Same as test_chronos_feature.py but on the 2000-series sample (400 val
series vs. 100) for a more reliable read on whether chronos_dist_l2's
+0.0103 at 500-series scale is real or noise."""
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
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
    print(f"  {label:35s} n_features={len(feature_cols):3d}  TS-AUC={auc:.4f}")
    return auc


def main():
    s1 = pd.read_parquet("s1/cache/features_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    chronos = pd.read_parquet("chronos_probe/cache/features_2000.parquet")

    data = s1.join(bocpd, how="inner").join(chronos, how="inner")
    print(f"combined shape: {data.shape}")

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]
    print(f"train: {len(train_ids)}, val: {len(val_ids)}")

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    base_cols = s1_cols + ["bocpd_score"]
    run(base_cols, data, train_ids, val_ids, "S1 ext + BOCPD (baseline)")
    run(base_cols + ["chronos_dist_l2"], data, train_ids, val_ids, "+ chronos_dist_l2")
    run(base_cols + ["chronos_dist_cos"], data, train_ids, val_ids, "+ chronos_dist_cos")
    run(base_cols + ["chronos_dist_l2", "chronos_dist_cos"], data, train_ids, val_ids, "+ both chronos features")


if __name__ == "__main__":
    main()

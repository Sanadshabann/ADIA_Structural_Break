"""Test the extended S1 feature set (28 feat: + tail-mass, multi-lag ACF,
residual CUSUM) combined with extended BOCPD (+ MAP run-length position,
posterior entropy), per the Kaggle-forum-inspired additions."""
import sys
import time
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from s1.run_ablation import load_cache  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0


def run(feature_cols, data, train_ids, val_ids, label):
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    t0 = time.perf_counter()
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
    print(f"  {label:35s} n_features={len(feature_cols):3d}  TS-AUC={auc:.4f}  ({time.perf_counter()-t0:.1f}s)")
    return auc


def main():
    s1_data = load_cache("")
    bocpd_v1 = pd.read_parquet("bocpd/cache/scores.parquet")
    bocpd_v2 = pd.read_parquet("bocpd/cache/scores_v2.parquet")

    data = s1_data.join(bocpd_v2, how="inner")
    print(f"combined shape: {data.shape}")

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    run(s1_cols, data, train_ids, val_ids, "S1 extended alone")
    run(s1_cols + ["bocpd_score"], data, train_ids, val_ids, "S1 extended + BOCPD score")
    run(
        s1_cols + ["bocpd_score", "bocpd_map_frac", "bocpd_entropy"],
        data, train_ids, val_ids, "S1 extended + BOCPD (score+map+entropy)",
    )


if __name__ == "__main__":
    main()

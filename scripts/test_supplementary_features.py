"""Test whether BOCPD and/or GLR-CUSUM scores add incremental value as extra
features in the S1 XGBoost ensemble, given both are weak standalone.
"""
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
    print(f"  {label:30s} n_features={len(feature_cols):3d}  TS-AUC={auc:.4f}  ({time.perf_counter()-t0:.1f}s)")
    return auc


def main():
    s1_data = load_cache("")
    bocpd_scores = pd.read_parquet("bocpd/cache/scores.parquet")
    glrcusum_scores = pd.read_parquet("glrcusum/cache/scores.parquet")

    data = s1_data.join(bocpd_scores, how="inner").join(glrcusum_scores, how="inner")
    print(f"combined shape: {data.shape}")

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    run(s1_cols, data, train_ids, val_ids, "S1 alone (baseline)")
    run(["bocpd_score"], data, train_ids, val_ids, "BOCPD alone")
    run(["glrcusum_score"], data, train_ids, val_ids, "GLR-CUSUM alone")
    run(s1_cols + ["bocpd_score"], data, train_ids, val_ids, "S1 + BOCPD")
    run(s1_cols + ["glrcusum_score"], data, train_ids, val_ids, "S1 + GLR-CUSUM")
    run(s1_cols + ["bocpd_score", "glrcusum_score"], data, train_ids, val_ids, "S1 + BOCPD + GLR-CUSUM")


if __name__ == "__main__":
    main()

"""Finding 2 (docs/prediction_analysis.md) fix attempt: immediate, subtle
breaks in short online segments are essentially undetected because
scale/distribution/dependence features need 5+ points to populate at all.
Compare baseline S1 features against features_fastwarm.py (much lower
min_periods) on the same 1000-series sample, both overall and restricted to
short online segments (<=100 points) -- the regime Finding 2 identified."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
SHORT_SERIES_MAX_LEN = 100
EARLY_STEPS_MAX = 15


def short_series_early_auc(val_df: pd.DataFrame) -> float:
    """Weighted cross-sectional AUC (same recipe as ts_auc), restricted to
    series whose online segment is <= SHORT_SERIES_MAX_LEN points AND to
    steps rel_t <= EARLY_STEPS_MAX -- the exact regime Finding 2 flagged
    (immediate + subtle + short)."""
    df = val_df.reset_index()
    df["rel_t"] = df["time"] - df.groupby("id")["time"].transform("min")
    seg_len = df.groupby("id")["rel_t"].transform("max") + 1
    df = df[(seg_len <= SHORT_SERIES_MAX_LEN) & (df["rel_t"] <= EARLY_STEPS_MAX)]

    weighted_sum, weight_total = 0.0, 0.0
    for _, grp in df.groupby("rel_t"):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        auc = roc_auc_score(y, grp["score"].values)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        w = n_pos * n_neg
        weighted_sum += w * auc
        weight_total += w
    if weight_total == 0:
        return float("nan")
    return weighted_sum / weight_total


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
    short_early_auc = short_series_early_auc(val_df)
    print(f"  {label:20s} overall TS-AUC={auc:.4f}  short+early TS-AUC={short_early_auc:.4f}  ({time.perf_counter()-t0:.1f}s)")
    return auc, short_early_auc


def main():
    baseline = pd.read_parquet("s1/cache/features_1000.parquet")
    fastwarm = pd.read_parquet("s1/cache/features_fastwarm_1000.parquet")
    print(f"baseline shape: {baseline.shape}, fastwarm shape: {fastwarm.shape}")

    all_ids = baseline.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    feature_cols = [c for fam in FAMILIES.values() for c in fam]

    # sanity check: how many rows actually fall in the short+early regime?
    y = baseline.reset_index()
    y["rel_t"] = y["time"] - y.groupby("id")["time"].transform("min")
    seg_len = y.groupby("id")["rel_t"].transform("max") + 1
    n_short_early = ((seg_len <= SHORT_SERIES_MAX_LEN) & (y["rel_t"] <= EARLY_STEPS_MAX)
                     & y["id"].isin(val_ids)).sum()
    print(f"short(<={SHORT_SERIES_MAX_LEN})+early(<={EARLY_STEPS_MAX}) val rows: {n_short_early}")

    print("\n=== baseline features (min_periods 3-8) ===")
    run(feature_cols, baseline, train_ids, val_ids, "baseline")

    print("\n=== fastwarm features (min_periods 2-4) ===")
    run(feature_cols, fastwarm, train_ids, val_ids, "fastwarm")


if __name__ == "__main__":
    main()

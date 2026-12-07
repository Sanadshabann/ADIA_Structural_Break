"""Full-scale (10k series) version of scripts/test_fastwarm.py: baseline vs
fast-warmup S1 features (both + BOCPD), overall TS-AUC and the short+early
diagnostic slice from Finding 2 (docs/prediction_analysis.md) -- the
1000-series smoke test was too thin there (18 series, AUC noise)."""
import sys
import time
from pathlib import Path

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


def short_series_early_auc(val_df: pd.DataFrame) -> tuple[float, int]:
    df = val_df.reset_index()
    df["rel_t"] = df["time"] - df.groupby("id")["time"].transform("min")
    seg_len = df.groupby("id")["rel_t"].transform("max") + 1
    df = df[(seg_len <= SHORT_SERIES_MAX_LEN) & (df["rel_t"] <= EARLY_STEPS_MAX)]
    n_series = df["id"].nunique()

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
    return (weighted_sum / weight_total if weight_total else float("nan")), n_series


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
    short_early_auc, n_series = short_series_early_auc(val_df)
    print(f"  {label:20s} overall TS-AUC={auc:.4f}  short+early TS-AUC={short_early_auc:.4f} "
          f"(n={n_series} series)  ({time.perf_counter()-t0:.1f}s)")
    return auc, short_early_auc


def main():
    baseline = pd.read_parquet("s1/cache/features.parquet")
    fastwarm = pd.read_parquet("s1/cache/features_fastwarm.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    baseline = baseline.join(bocpd, how="inner")
    fastwarm = fastwarm.join(bocpd, how="inner")
    print(f"baseline shape: {baseline.shape}, fastwarm shape: {fastwarm.shape}")

    all_ids = baseline.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    feature_cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score"]

    print("\n=== baseline features + BOCPD (min_periods 3-8) ===")
    run(feature_cols, baseline, train_ids, val_ids, "baseline")

    print("\n=== fastwarm features + BOCPD (min_periods 2-4) ===")
    run(feature_cols, fastwarm, train_ids, val_ids, "fastwarm")


if __name__ == "__main__":
    main()

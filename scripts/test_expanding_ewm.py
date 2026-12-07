"""Focused comparison: does combining expanding_rescale's "adapt online"
property with EWM recency-weighting beat plain expanding_rescale (the
current full-scale-confirmed best), on the 2000-series screen?"""
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
VARIANTS = ["baseline", "robust", "expanding_rescale", "expanding_ewm_rescale"]


def late_window_auc(val_df, frac=2.0 / 3.0):
    df = val_df.reset_index()
    df["rel_t"] = df["time"] - df.groupby("id")["time"].transform("min")
    max_t = df.groupby("id")["rel_t"].transform("max")
    df = df[df["rel_t"] >= frac * max_t]
    w_sum, w_tot = 0.0, 0.0
    for _, grp in df.groupby("rel_t"):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        auc = roc_auc_score(y, grp["score"].values)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        w_sum += n_pos * n_neg * auc
        w_tot += n_pos * n_neg
    return w_sum / w_tot if w_tot else float("nan")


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
    late_auc = late_window_auc(val_df)
    print(f"  {label:22s} overall={auc:.4f}  late_window={late_auc:.4f}")


def main():
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    feature_cols_base = [c for fam in FAMILIES.values() for c in fam]

    all_ids = None
    train_ids = val_ids = None
    for variant in VARIANTS:
        suffix = "" if variant == "baseline" else f"_{variant}"
        data = pd.read_parquet(f"s1/cache/features{suffix}_2000.parquet").join(bocpd, how="inner")
        if all_ids is None:
            all_ids = data.index.get_level_values("id").unique().values
            train_idx, val_idx = next(
                GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
            )
            train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]
        run(feature_cols_base + ["bocpd_score"], data, train_ids, val_ids, variant)


if __name__ == "__main__":
    main()

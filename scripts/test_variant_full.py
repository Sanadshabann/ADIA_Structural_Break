"""Full-scale (10k series) confirmation for any preprocessing variant whose
cache already exists at s1/cache/features_<variant>.parquet, combined with
BOCPD score and rel_t -- same recipe as test_robust_full.py, generalized to
take the variant name as an argument.

Run: python scripts/test_variant_full.py <variant>
"""
import sys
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


def late_window_auc(val_df: pd.DataFrame, frac: float = 2.0 / 3.0) -> float:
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


def run(feature_cols, data, train_ids, val_ids, label, save_preds=False):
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
    print(f"  {label:30s} overall TS-AUC={auc:.4f}  late-window TS-AUC={late_auc:.4f}")
    if save_preds:
        val_df.rename(columns={"score": "s1_score"}).to_parquet(f"artifacts/s1_{label}_bocpd_time_val_preds.parquet")
        np.save(f"artifacts/s1_{label}_bocpd_time_val_ids.npy", val_ids)
        print(f"  saved val predictions for the next ensemble rerun (label={label})")
    return auc, late_auc


def main(variant: str):
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    data = pd.read_parquet(f"s1/cache/features_{variant}.parquet").join(bocpd, how="inner")

    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    feature_cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score", "rel_t", "log_rel_t"]

    print(f"=== {variant} + BOCPD + rel_t (full scale) ===")
    run(feature_cols, data, train_ids, val_ids, variant, save_preds=True)


if __name__ == "__main__":
    main(sys.argv[1])

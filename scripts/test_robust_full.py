"""Full-scale (10k series) confirmation of robust_rescale, the 2000-series
preprocessing-track winner (docs/preprocessing_results.md). Combined with
BOCPD score and rel_t (the Finding-3 fix from final_ensemble_v3.py), so
this is a direct apples-to-apples comparison against the current project
best's S1+BOCPD+rel_t component (0.5919 alone)."""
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
    print(f"  {label:30s} overall TS-AUC={auc:.4f}  late-window TS-AUC={late_auc:.4f}")
    return auc, late_auc, val_df


def main():
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    baseline = pd.read_parquet("s1/cache/features.parquet").join(bocpd, how="inner")
    robust = pd.read_parquet("s1/cache/features_robust.parquet").join(bocpd, how="inner")

    for data in (baseline, robust):
        abs_time = data.index.get_level_values("time")
        min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
        data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
        data["log_rel_t"] = np.log1p(data["rel_t"])

    all_ids = baseline.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    feature_cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score", "rel_t", "log_rel_t"]

    print("=== baseline (mean/std) + BOCPD + rel_t (current project component) ===")
    _, _, val_base = run(feature_cols, baseline, train_ids, val_ids, "baseline")

    print("\n=== robust_rescale + BOCPD + rel_t ===")
    auc_r, late_r, val_robust = run(feature_cols, robust, train_ids, val_ids, "robust_rescale")

    val_robust.rename(columns={"score": "s1_score"}).to_parquet("artifacts/s1_robust_bocpd_time_val_preds.parquet")
    np.save("artifacts/s1_robust_bocpd_time_val_ids.npy", val_ids)
    print(f"\nsaved robust-variant val predictions for the next ensemble rerun")


if __name__ == "__main__":
    main()

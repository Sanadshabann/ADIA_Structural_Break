"""Finding 3 (docs/prediction_analysis.md) fix attempt: BOCPD's score drifts
upward with elapsed online steps purely from its hazard prior (confirmed by
scripts/analyze_hazard.py), and the S1+BOCPD XGBoost has no way to tell that
drift apart from genuine evidence since it never sees elapsed time. Test
whether giving it rel_t (and log1p(rel_t)) explicitly lets it learn to
discount BOCPD's time-driven creep on long series."""
import sys
import time
from pathlib import Path

import numpy as np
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
    return auc, val_df


def late_window_auc(val_df: pd.DataFrame, frac: float = 2.0 / 3.0) -> float:
    """Same weighted cross-sectional AUC as ts_auc, but restricted to each
    series' own last `1-frac` of its online window -- the regime where
    Finding 3's false-alarm creep shows up."""
    df = val_df.reset_index()
    df["rel_t"] = df["time"] - df.groupby("id")["time"].transform("min")
    max_rel_t = df.groupby("id")["rel_t"].transform("max")
    df = df[df["rel_t"] >= frac * max_rel_t]

    weighted_sum, weight_total = 0.0, 0.0
    for _, grp in df.groupby("rel_t"):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, grp["score"].values)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        w = n_pos * n_neg
        weighted_sum += w * auc
        weight_total += w
    return weighted_sum / weight_total


def main():
    s1_data = load_cache("")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    data = s1_data.join(bocpd, how="inner")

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
    base_cols = s1_cols + ["bocpd_score"]
    _, val_df_base = run(base_cols, data, train_ids, val_ids, "S1 extended + BOCPD (baseline)")
    _, val_df_time = run(base_cols + ["rel_t", "log_rel_t"], data, train_ids, val_ids, "+ rel_t, log_rel_t")

    print("\n=== late-window (last third of each series' online window) TS-AUC ===")
    print(f"  baseline:        {late_window_auc(val_df_base):.4f}")
    print(f"  + rel_t feature: {late_window_auc(val_df_time):.4f}")


if __name__ == "__main__":
    main()

"""Does the PIT-orthogonal Legendre score-test feature bank (pit_basis/)
add value on top of the current best component (S1-expanding+BOCPD+
rel_t+whitening)? Two variants per external review: A = marginal basis
(Z_{k,w} + omnibus energy Q_w), B = lag/cross dependence (copula) terms.
2000-series screening scale -- confirm at full scale only if positive
here (per the GARCH-swap lesson: screening-scale wins can vanish)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0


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
    print(f"  {label:55s} n_feat={len(feature_cols):3d}  overall={auc:.4f}  late_window={late_auc:.4f}")
    return auc, late_auc


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features_2000.parquet")
    marginal = pd.read_parquet("pit_basis/cache/marginal_2000.parquet")
    dependence = pd.read_parquet("pit_basis/cache/dependence_2000.parquet")

    data = s1.join(bocpd, how="inner").join(whiten, how="inner").join(marginal, how="inner").join(
        dependence, how="inner"
    )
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
    base_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    marginal_cols = list(marginal.columns)
    dependence_cols = list(dependence.columns)

    run(base_cols, data, train_ids, val_ids, "baseline (S1-expanding+BOCPD+rel_t+whitening)")
    run(base_cols + marginal_cols, data, train_ids, val_ids, "+ PIT marginal basis (Z_k,w + Q_w)")
    run(base_cols + dependence_cols, data, train_ids, val_ids, "+ PIT dependence/copula basis")
    run(base_cols + marginal_cols + dependence_cols, data, train_ids, val_ids, "+ both PIT basis variants")


if __name__ == "__main__":
    main()

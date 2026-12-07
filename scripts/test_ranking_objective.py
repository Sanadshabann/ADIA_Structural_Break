"""Test whether a rel_t-grouped pairwise ranking objective beats plain
binary-logistic XGBoost on the identical feature set (S1 expanding_rescale
+ BOCPD + rel_t, the current best full-scale component, TS-AUC=0.5978
alone). Motivation (from an external review of this project): TS-AUC is a
cross-sectional ranking metric evaluated *within* each rel_t group, but
binary-logistic training pools all rel_t's together and optimizes logloss
across them -- a real objective/metric mismatch. In particular, rel_t
itself is *constant* within every evaluation group (we group by it), so it
carries zero direct ranking information there; whatever benefit it added
earlier must come entirely through interactions with other features
(e.g. discounting BOCPD's score more at high rel_t), and a pooled
logistic objective may spend some capacity on the metric-irrelevant
marginal trend instead. A pairwise ranking objective, with rel_t as the
group/query, directly optimizes what the metric asks for: within each
time step, rank already-broken series above not-yet-broken ones.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0


def main():
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    data = pd.read_parquet("s1/cache/features_expanding_rescale.parquet").join(bocpd, how="inner")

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

    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    train_df = data.loc[train_mask].copy()
    val_df_base = data.loc[val_mask, []].copy()
    val_X = data.loc[val_mask, feature_cols]
    val_target = data.loc[val_mask, "target"]

    # === baseline: binary logistic (same as every prior test in this project) ===
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(train_df[feature_cols], train_df["target"])
    val_df_logistic = val_df_base.copy()
    val_df_logistic["score"] = clf.predict_proba(val_X)[:, 1]
    val_df_logistic["target"] = val_target
    auc_logistic = ts_auc(val_df_logistic, "score")
    print(f"binary:logistic (baseline)          TS-AUC={auc_logistic:.4f}")

    # === rank:pairwise, grouped by rel_t ===
    # XGBoost's native ranking API requires rows within a group to be
    # contiguous -- sort by rel_t (the group/query) first.
    train_sorted = train_df.sort_values("rel_t")
    group_sizes = train_sorted.groupby("rel_t", sort=True).size().values

    dtrain = xgb.DMatrix(train_sorted[feature_cols], label=train_sorted["target"])
    dtrain.set_group(group_sizes)

    params = {
        "objective": "rank:pairwise",
        "max_depth": 5,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "seed": SEED,
    }
    ranker = xgb.train(params, dtrain, num_boost_round=200)

    dval = xgb.DMatrix(val_X)
    val_df_rank = val_df_base.copy()
    val_df_rank["score"] = ranker.predict(dval)
    val_df_rank["target"] = val_target
    auc_rank = ts_auc(val_df_rank, "score")
    print(f"rank:pairwise (grouped by rel_t)     TS-AUC={auc_rank:.4f}")

    print(f"\nDelta: {auc_rank - auc_logistic:+.4f}")


if __name__ == "__main__":
    main()

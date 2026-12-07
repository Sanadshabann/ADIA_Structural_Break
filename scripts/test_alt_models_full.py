"""Full-scale (10k series) test of alternative base learners on the
IDENTICAL 39-feature set that gives XGBoost 0.6211: LightGBM, CatBoost,
and a re-tuned XGBoost (deeper/more trees, since hyperparameters have
been fixed since early in the project despite the feature set growing
from ~8 to 39 columns). Tests whether the base learner itself, not the
features, is leaving something on the table -- a lever nothing tried
today touched."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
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


def run(model, model_name, data, feature_cols, train_ids, val_ids):
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    model.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    val_df = data.loc[val_mask, []].copy()
    val_df["score"] = model.predict_proba(data.loc[val_mask, feature_cols])[:, 1]
    val_df["target"] = data.loc[val_mask, "target"]
    auc = ts_auc(val_df, "score")
    late_auc = late_window_auc(val_df)
    print(f"  {model_name:35s} overall={auc:.4f}  late_window={late_auc:.4f}")
    return auc, late_auc, val_df["score"]


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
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
    feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)

    models = {
        "XGBoost (current, n=200,depth=5,lr=0.05)": xgb.XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            tree_method="hist", eval_metric="logloss",
        ),
        "XGBoost (retuned, n=500,depth=7,lr=0.03)": xgb.XGBClassifier(
            n_estimators=500, max_depth=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5, random_state=SEED,
            tree_method="hist", eval_metric="logloss",
        ),
        "LightGBM (n=300,depth=6,lr=0.05)": lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbosity=-1,
        ),
        "CatBoost (n=500,depth=6,lr=0.05)": CatBoostClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            random_state=SEED, verbose=False,
        ),
    }

    scores = {}
    target = None
    for name, model in models.items():
        _, _, score = run(model, name, data, feature_cols, train_ids, val_ids)
        scores[name] = score
        if target is None:
            val_mask = data.index.get_level_values("id").isin(val_ids)
            target = data.loc[val_mask, "target"]

    xgb_name = "XGBoost (current, n=200,depth=5,lr=0.05)"
    cat_name = "CatBoost (n=500,depth=6,lr=0.05)"
    print(f"\ncorr(XGBoost, CatBoost) = {scores[xgb_name].corr(scores[cat_name]):.4f}")
    print("\n=== XGBoost + CatBoost blend ===")
    best = (None, -1.0)
    for alpha in np.arange(0.0, 1.01, 0.1):
        blend = alpha * scores[xgb_name] + (1 - alpha) * scores[cat_name]
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best[1]:
            best = (alpha, auc)
        print(f"  alpha(XGB)={alpha:.1f}  TS-AUC={auc:.4f}")
    print(f"\nbest: alpha={best[0]:.1f}  TS-AUC={best[1]:.4f}  (vs XGBoost alone 0.6211)")

    out = pd.DataFrame({"xgb_score": scores[xgb_name], "catboost_score": scores[cat_name], "target": target})
    out.to_parquet("artifacts/xgb_catboost_val_preds.parquet")
    print("saved -> artifacts/xgb_catboost_val_preds.parquet")


if __name__ == "__main__":
    main()

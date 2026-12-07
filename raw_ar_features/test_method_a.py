"""Method A: add the raw-AR-residual block to the current best S1
feature matrix (39 existing + 30 new = 69 columns) and retrain the
current heterogeneous 4-way tree ensemble (XGBoost, CatBoost-deep,
ExtraTrees, RandomForest -- same hyperparameters as Stage 0.75, no
retuning). Compares the new ensemble's standalone AUC and its
component-replacement blend with S2 against the 0.6260 research
baseline. Only run this if Method B's pairwise diagnostic and/or kill
rule suggest it's worth the (much larger) retraining cost.

Run: python -m raw_ar_features.test_method_a
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.experiment_harness import pairwise_incremental_value, PAIRWISE_BLEND_ALPHAS  # noqa: E402
from raw_ar_features.baseline import load_current_best  # noqa: E402

SEED = 0


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    raw_ar = pd.read_parquet("raw_ar_features/cache/features.parquet")

    data = s1.join(bocpd, how="inner").join(whiten, how="inner").join(raw_ar, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    all_ids = data.index.get_level_values("id").unique().values
    train_ids = np.array([i for i in all_ids if i not in set(val_ids)])
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    print(f"{len(train_ids)} train / {len(val_ids)} val series")

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    base_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    raw_ar_cols = list(raw_ar.columns)
    expanded_cols = base_cols + raw_ar_cols
    print(f"expanded feature matrix: {len(base_cols)} existing + {len(raw_ar_cols)} raw-AR = {len(expanded_cols)}")

    X_train, y_train = data.loc[train_mask, expanded_cols], data.loc[train_mask, "target"]
    X_val = data.loc[val_mask, expanded_cols]
    val_index = X_val.index
    target = data.loc[val_mask, "target"]

    models = {
        "xgb": xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                                  tree_method="hist", eval_metric="logloss"),
        "CatBoost-deep": CatBoostClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, l2_leaf_reg=5,
                                             random_state=SEED, verbose=False),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=8, max_samples=0.5,
                                            bootstrap=True, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=10, max_features="sqrt",
                                                min_samples_leaf=5, n_jobs=8, max_samples=0.5, random_state=SEED),
    }
    scores = {}
    for name, model in models.items():
        print(f"training {name} on expanded matrix...", flush=True)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        scores[name] = pd.Series(model.predict_proba(X_val)[:, 1], index=val_index)
        print(f"  done in {time.perf_counter()-t0:.1f}s", flush=True)

    weights = {"xgb": 0.1, "CatBoost-deep": 0.4, "ExtraTrees": 0.2, "RandomForest": 0.3}
    new_s1 = sum(w * scores[name] for name, w in weights.items())
    new_s1_auc = ts_auc(pd.DataFrame({"score": new_s1, "target": target}), "score")
    print(f"\nnew 4-way S1 ensemble (same weights as Stage 0.75): {new_s1_auc:.4f}")

    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    s2 = base.loc[new_s1.index, "s2_score"]
    best_alpha, best_auc = 0.0, -1.0
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = alpha * new_s1 + (1 - alpha) * s2
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best_auc:
            best_alpha, best_auc = alpha, auc
    print(f"blended with S2 (component-replacement): alpha={best_alpha:.2f}  TS-AUC={best_auc:.4f}  "
          f"delta vs 0.6260: {best_auc-0.6260:+.4f}")
    new_full = best_alpha * new_s1 + (1 - best_alpha) * s2

    current_best, _, _, _ = load_current_best()
    common = new_full.index.intersection(current_best.index)
    pv = pairwise_incremental_value(current_best.loc[common], new_full.loc[common], target.loc[common])
    print(f"\npairwise (new full ensemble vs old 0.6260): fix={pv['pair_fix_rate']:.5f}  "
          f"break={pv['pair_break_rate']:.5f}  net={pv['pair_net_gain']:+.5f}")


if __name__ == "__main__":
    main()

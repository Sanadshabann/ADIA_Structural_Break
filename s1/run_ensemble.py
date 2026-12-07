"""S1-G (docs/modeling_approaches.md): specialist ensemble. Train one XGBoost
per feature family (location/scale, distribution, dependence, sequential+
residual) plus the general (all-features, = S1-F) model, combine by weighted
average of predicted probabilities, tuned by grid search on validation TS-AUC.
"""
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

SPECIALISTS = {
    "location_scale": ["location_basic", "scale_basic", "location_multiscale", "scale_multiscale"],
    "distribution": ["distribution"],
    "dependence": ["dependence"],
    "sequential_residual": ["sequential", "residual"],
    "general": list(FAMILIES.keys()),
}


def fit_and_predict(data, feature_cols, train_ids, val_ids):
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    X_train, y_train = data.loc[train_mask, feature_cols], data.loc[train_mask, "target"]
    X_val = data.loc[val_mask, feature_cols]

    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(X_train, y_train)
    return clf.predict_proba(X_val)[:, 1]


def main(cache_suffix: str = ""):
    data = load_cache(cache_suffix)
    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]
    val_mask = data.index.get_level_values("id").isin(val_ids)
    val_target = data.loc[val_mask, "target"]

    preds = {}
    for name, families in SPECIALISTS.items():
        cols = [c for fam in families for c in FAMILIES[fam]]
        t0 = time.perf_counter()
        p = fit_and_predict(data, cols, train_ids, val_ids)
        preds[name] = p
        val_df = pd.DataFrame({"score": p, "target": val_target.values}, index=val_target.index)
        auc = ts_auc(val_df, "score")
        print(f"  {name:20s} n_features={len(cols):3d}  solo TS-AUC={auc:.4f}  ({time.perf_counter()-t0:.1f}s)")

    print("\n=== S1-G: weighted-average combinations ===")
    specialist_names = [n for n in SPECIALISTS if n != "general"]
    general_pred = preds["general"]
    specialist_avg = np.mean([preds[n] for n in specialist_names], axis=0)

    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        combo = alpha * general_pred + (1 - alpha) * specialist_avg
        val_df = pd.DataFrame({"score": combo, "target": val_target.values}, index=val_target.index)
        auc = ts_auc(val_df, "score")
        print(f"  alpha(general)={alpha:.2f}  TS-AUC={auc:.4f}")


if __name__ == "__main__":
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    main(suffix)

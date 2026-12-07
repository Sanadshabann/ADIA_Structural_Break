"""Non-neural temporal-summary control (per external review): if a flat
XGBoost/logistic model on the same evidence features (current S1/S2 +
EWMA smoothing + deltas, no sequence model, no running max) captures
most of the meta-GRU's gain, that tells us it's about smoothing/
summarization, not genuine sequential inference -- cheaper to deploy.

Run: python -m meta_gru.baseline
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meta_gru.features import build_evidence_features, FEATURE_NAMES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0


def flatten(base: pd.DataFrame, ids) -> pd.DataFrame:
    rows = []
    for sid in ids:
        df = base.xs(sid, level="id").sort_index()
        feats = build_evidence_features(
            df["s1_score"].values, df["s2_score"].values,
            df["bocpd_score"].values, df["scale_log_diff"].values,
            df.index.values.astype(np.float64),
        )
        fdf = pd.DataFrame(feats, columns=FEATURE_NAMES, index=df.index)
        fdf["target"] = df["target"].values
        rows.append(fdf)
    out = pd.concat(rows, keys=ids, names=["id", "time"])
    return out


def main():
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    all_val_ids = base.index.get_level_values("id").unique().values

    meta_train_idx, meta_val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_val_ids, groups=all_val_ids)
    )
    meta_train_ids, meta_val_ids = all_val_ids[meta_train_idx], all_val_ids[meta_val_idx]

    print("flattening evidence features (train)...")
    train_df = flatten(base, meta_train_ids)
    print("flattening evidence features (val)...")
    val_df = flatten(base, meta_val_ids)

    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(train_df[FEATURE_NAMES], train_df["target"])
    val_df = val_df.copy()
    val_df["score"] = clf.predict_proba(val_df[FEATURE_NAMES])[:, 1]
    auc = ts_auc(val_df[["score", "target"]], "score")
    print(f"\nnon-neural temporal-summary baseline (flat XGBoost on evidence features): TS-AUC={auc:.4f}")

    imp = pd.Series(clf.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    print("\nfeature importances:")
    print(imp.to_string())


if __name__ == "__main__":
    main()

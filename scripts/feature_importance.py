"""Permutation importance for the trained model (HistGradientBoostingClassifier
has no built-in feature_importances_). Regenerates a subsample of validation
feature rows the same way train()/infer() do, then permutes each feature."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.features import FEATURE_NAMES, HistoricalContext, IncrementalFeaturizer  # noqa: E402

DATA = "Data"
MODEL_DIR = "artifacts/model_v1"
N_VAL_IDS = 300  # subsample of the val split for speed
N_ROWS = 100_000  # subsample of rows for permutation importance speed


def build_rows(ids, X, y):
    X_rows, y_rows = [], []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].tolist()
        online = s.loc[s.period == 2, "value"].tolist()
        labels = y.loc[sid, "target"].tolist()
        ctx = HistoricalContext(hist)
        feat = IncrementalFeaturizer(ctx)
        for x, lbl in zip(online, labels):
            feat.update(float(x))
            X_rows.append(feat.features())
            y_rows.append(int(lbl))
    return np.vstack(X_rows), np.asarray(y_rows)


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    all_ids = y_index.index.values
    _, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(all_ids, groups=all_ids)
    )
    val_ids = all_ids[val_idx]

    rng = np.random.default_rng(0)
    sample_ids = rng.choice(val_ids, size=N_VAL_IDS, replace=False)

    print(f"Building features for {N_VAL_IDS} val series...")
    Xv, yv = build_rows(sample_ids, X, y)
    if len(Xv) > N_ROWS:
        idx = rng.choice(len(Xv), size=N_ROWS, replace=False)
        Xv, yv = Xv[idx], yv[idx]
    print(f"Feature matrix: {Xv.shape}, positive rate: {yv.mean():.3f}")

    clf = joblib.load(f"{MODEL_DIR}/model.joblib")
    print("Baseline AUC-ish score (clf.score = accuracy, informational only):", clf.score(Xv, yv))

    print("Computing permutation importance (scoring=roc_auc)...")
    result = permutation_importance(
        clf, Xv, yv, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1
    )
    order = np.argsort(result.importances_mean)[::-1]
    print(f"\n{'feature':<18} {'importance (AUC drop)':>22} {'std':>10}")
    for i in order:
        print(f"{FEATURE_NAMES[i]:<18} {result.importances_mean[i]:>22.5f} {result.importances_std[i]:>10.5f}")


if __name__ == "__main__":
    main()

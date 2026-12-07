"""Run the S1-A..G ablation ladder (docs/modeling_approaches.md) against the
cached feature matrix from s1/build_cache.py. Each stage just selects a
column subset and retrains -- the expensive part (feature computation) is
done once.

Run: python s1/run_ablation.py [cache_suffix]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import ABLATION_STAGES, FAMILIES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

CACHE_DIR = Path("s1/cache")
SEED = 0


def load_cache(suffix: str = "") -> pd.DataFrame:
    path = CACHE_DIR / f"features{suffix}.parquet"
    return pd.read_parquet(path)


def run_stage(data: pd.DataFrame, feature_cols: list[str], train_ids, val_ids, label: str) -> dict:
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)

    X_train, y_train = data.loc[train_mask, feature_cols], data.loc[train_mask, "target"]
    X_val = data.loc[val_mask, feature_cols]

    t0 = time.perf_counter()
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    val_df = data.loc[val_mask, []].copy()
    val_df["score"] = clf.predict_proba(X_val)[:, 1]
    val_df["target"] = data.loc[val_mask, "target"]
    auc = ts_auc(val_df, "score")

    print(f"  {label:6s}  n_features={len(feature_cols):3d}  TS-AUC={auc:.4f}  "
          f"(train {train_time:.1f}s, n_train_rows={len(X_train):,})")
    return {"stage": label, "n_features": len(feature_cols), "ts_auc": auc}


def main(cache_suffix: str = ""):
    data = load_cache(cache_suffix)
    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]
    print(f"train ids: {len(train_ids)}, val ids: {len(val_ids)}, total rows: {len(data):,}")

    results = []
    for stage, families in ABLATION_STAGES.items():
        feature_cols = [c for fam in families for c in FAMILIES[fam]]
        results.append(run_stage(data, feature_cols, train_ids, val_ids, stage))

    print("\n=== S1-A..F ablation summary ===")
    for r in results:
        print(f"  {r['stage']}: {r['ts_auc']:.4f}  ({r['n_features']} features)")

    return results


if __name__ == "__main__":
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""
    main(suffix)

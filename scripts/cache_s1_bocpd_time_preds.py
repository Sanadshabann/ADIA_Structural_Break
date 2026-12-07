"""Precompute S1(extended)+BOCPD+rel_t val predictions and cache to parquet,
so the full three-way ensemble rerun (scripts/final_ensemble_v2.py) is
instant once the S2-B GRU retrain finishes -- avoids re-fitting this
XGBoost again just to wait on the GPU job."""
import sys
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
OUT_PATH = Path("artifacts/s1_bocpd_time_val_preds.parquet")


def main():
    s1_data = load_cache("")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    data = s1_data.join(bocpd, how="inner")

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

    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])

    val_df = data.loc[val_mask, []].copy()
    val_df["s1_score"] = clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]
    val_df["target"] = data.loc[val_mask, "target"]

    auc = ts_auc(val_df.rename(columns={"s1_score": "score"})[["score", "target"]], "score")
    print(f"S1(ext)+BOCPD+rel_t alone: TS-AUC={auc:.4f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    val_df.to_parquet(OUT_PATH)
    print(f"saved val predictions to {OUT_PATH}, shape={val_df.shape}")
    print(f"val_ids saved alongside: {len(val_ids)} series")
    np.save("artifacts/s1_bocpd_time_val_ids.npy", val_ids)


if __name__ == "__main__":
    main()

"""Does robust (median/IQR) preprocessing help BOCPD too, the way it helped
S1's features? Compares standalone BOCPD AUC and combined
S1(robust)+BOCPD(robust)+rel_t vs. the mixed S1(robust)+BOCPD(original)
combo, on the 2000-series sample."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0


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
    print(f"  {label:40s} TS-AUC={auc:.4f}")
    return auc


def main():
    s1_robust = pd.read_parquet("s1/cache/features_robust_2000.parquet")
    bocpd_orig = pd.read_parquet("bocpd/cache/scores_2000.parquet") if Path("bocpd/cache/scores_2000.parquet").exists() else None
    bocpd_robust = pd.read_parquet("bocpd/cache/scores_robust_2000.parquet")

    # standalone BOCPD AUC (original vs robust), joined with target from S1 cache
    target = s1_robust[["target"]]
    for name, bocpd_df in [("robust", bocpd_robust)]:
        merged = bocpd_df.join(target, how="inner")
        auc = roc_auc_score(merged["target"], merged["bocpd_score"])
        print(f"BOCPD-{name} standalone AUC (plain, not TS-AUC): {auc:.4f}")

    data_robust_robust = s1_robust.join(bocpd_robust.rename(columns={"bocpd_score": "bocpd_score"}), how="inner")

    all_ids = data_robust_robust.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    feature_cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score"]

    print("\n=== S1(robust) + BOCPD(robust) ===")
    run(feature_cols, data_robust_robust, train_ids, val_ids, "S1(robust)+BOCPD(robust)")

    bocpd_orig_full = pd.read_parquet("bocpd/cache/scores.parquet")
    data_robust_orig = s1_robust.join(bocpd_orig_full, how="inner")
    print("\n=== S1(robust) + BOCPD(original, mean/std) -- reference (this is what test_robust_full.py used) ===")
    run(feature_cols, data_robust_orig, train_ids, val_ids, "S1(robust)+BOCPD(orig)")


if __name__ == "__main__":
    main()

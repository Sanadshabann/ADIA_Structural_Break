"""First preprocessing-track experiment (post-model-search phase): does
robust (median/IQR) rescaling of the raw series -- instead of trusting the
incoming mean/std standardization -- help the *same* S1+BOCPD model?
Motivated by Finding 3 (docs/prediction_analysis.md): heavy-tailed/volatile
series may look "surprising" to mean/std-standardized features even when
stationary, since a few historical spikes inflate std and destabilize the
scale reference. 2000-series sample (400 val) -- large enough not to be
noise-dominated, per the Chronos-feature lesson earlier this session."""
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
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
    print(f"  {label:35s} TS-AUC={auc:.4f}")
    return auc, val_df


def main():
    baseline = pd.read_parquet("s1/cache/features_2000.parquet")
    robust = pd.read_parquet("s1/cache/features_robust_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    baseline = baseline.join(bocpd, how="inner")
    robust = robust.join(bocpd, how="inner")
    print(f"baseline shape: {baseline.shape}, robust shape: {robust.shape}")

    all_ids = baseline.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    feature_cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score"]

    print("\n=== mean/std standardization (current baseline) ===")
    _, val_base = run(feature_cols, baseline, train_ids, val_ids, "baseline")

    print("\n=== robust (median/IQR) rescaling ===")
    _, val_robust = run(feature_cols, robust, train_ids, val_ids, "robust rescale")

    # Long-series creep check (Finding 3 regime): late-window TS-AUC.
    def late_window_auc(val_df, frac=2.0 / 3.0):
        from sklearn.metrics import roc_auc_score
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

    print("\n=== late-window (long-series creep regime) TS-AUC ===")
    print(f"  baseline:       {late_window_auc(val_base):.4f}")
    print(f"  robust rescale: {late_window_auc(val_robust):.4f}")


if __name__ == "__main__":
    main()

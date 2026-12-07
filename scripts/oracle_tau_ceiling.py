"""Experiment A (known-tau oracle ceiling), per external review, with
expectations recalibrated against public forum evidence (docs/
preprocessing_results.md): a real ceiling in the +0.01-0.02 range over
the current 0.6225 baseline would be a normal, worth-pursuing result
(matching a comparable whitening-based pipeline's own measured +0.019
tau-knowing-oracle advantage); only a near-zero ceiling (<~0.003,
matching that same pipeline's tau-INTEGRATING oracle gap) should kill
the idea.

Compares, on the IDENTICAL restricted row domain (post-candidate-boundary
rows only, oracle_tau/build_cache.py):
  (1) the current best S1+BOCPD+rel_t+whitening model, trained normally
      (it never sees tau), evaluated only on this row subset;
  (2) a classifier trained ONLY on oracle_tau features (which DO use the
      true/fake tau as an oracle input) on this same row subset.
The gap between them is the ceiling -- how much is lost to not knowing
where to look, given a strong known-boundary classifier."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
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


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features_2000.parquet")
    oracle = pd.read_parquet("oracle_tau/cache/features_2000.parquet")

    baseline_data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = baseline_data.index.get_level_values("time")
    min_time = abs_time.to_series(index=baseline_data.index).groupby(level="id").transform("min")
    baseline_data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    baseline_data["log_rel_t"] = np.log1p(baseline_data["rel_t"])
    print(f"baseline data shape: {baseline_data.shape}")
    print(f"oracle data shape: {oracle.shape}  target rate={oracle['target'].mean():.4f}")

    all_ids = baseline_data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    # --- (1) baseline model, trained normally on the FULL domain, then
    # evaluated only on the oracle's restricted row subset ---
    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    base_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    train_mask = baseline_data.index.get_level_values("id").isin(train_ids)
    clf_base = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf_base.fit(baseline_data.loc[train_mask, base_cols], baseline_data.loc[train_mask, "target"])

    val_mask = baseline_data.index.get_level_values("id").isin(val_ids)
    base_val_all = baseline_data.loc[val_mask, []].copy()
    base_val_all["score"] = clf_base.predict_proba(baseline_data.loc[val_mask, base_cols])[:, 1]
    base_val_all["target"] = baseline_data.loc[val_mask, "target"]

    oracle_val_index = oracle.index[oracle.index.get_level_values("id").isin(val_ids)]
    restricted_base_val = base_val_all.loc[base_val_all.index.intersection(oracle_val_index)]
    base_auc = ts_auc(restricted_base_val, "score")
    base_late = late_window_auc(restricted_base_val)
    print(f"\n(1) baseline S1+BOCPD+rel_t+whitening, evaluated on restricted (post-boundary) rows only:")
    print(f"    overall={base_auc:.4f}  late_window={base_late:.4f}  (n_rows={len(restricted_base_val)})")

    # --- (2a) oracle-tau features ALONE (narrow, 16 features) -- reported
    # for reference only; NOT apples-to-apples with the mature 39-feature
    # baseline, so a weaker number here doesn't mean tau-info is useless ---
    oracle_feat_cols = [c for c in oracle.columns if c != "target"]
    oracle_train_mask = oracle.index.get_level_values("id").isin(train_ids)
    oracle_val_mask = oracle.index.get_level_values("id").isin(val_ids)

    clf_oracle = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf_oracle.fit(oracle.loc[oracle_train_mask, oracle_feat_cols], oracle.loc[oracle_train_mask, "target"])
    oracle_val = oracle.loc[oracle_val_mask, []].copy()
    oracle_val["score"] = clf_oracle.predict_proba(oracle.loc[oracle_val_mask, oracle_feat_cols])[:, 1]
    oracle_val["target"] = oracle.loc[oracle_val_mask, "target"]
    oracle_auc = ts_auc(oracle_val, "score")
    oracle_late = late_window_auc(oracle_val)
    print(f"\n(2a) oracle-tau features ALONE (narrow, for reference only -- not apples-to-apples):")
    print(f"    overall={oracle_auc:.4f}  late_window={oracle_late:.4f}  (n_rows={len(oracle_val)})")

    # --- (2b) THE REAL TEST: baseline features + oracle-tau features
    # added on top, same restricted domain -- matches the forum poster's
    # own methodology (augment an existing strong model with tau-oracle
    # info, don't replace it) ---
    combined = baseline_data.join(oracle[oracle_feat_cols], how="inner")
    combined_train_mask = combined.index.get_level_values("id").isin(train_ids)
    combined_val_mask = combined.index.get_level_values("id").isin(val_ids)
    combo_cols = base_cols + oracle_feat_cols

    clf_combo = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf_combo.fit(combined.loc[combined_train_mask, combo_cols], combined.loc[combined_train_mask, "target"])
    combo_val = combined.loc[combined_val_mask, []].copy()
    combo_val["score"] = clf_combo.predict_proba(combined.loc[combined_val_mask, combo_cols])[:, 1]
    combo_val["target"] = combined.loc[combined_val_mask, "target"]
    combo_auc = ts_auc(combo_val, "score")
    combo_late = late_window_auc(combo_val)
    print(f"\n(2b) baseline + oracle-tau features ADDED ON TOP, same restricted rows (n_feat={len(combo_cols)}):")
    print(f"    overall={combo_auc:.4f}  late_window={combo_late:.4f}  (n_rows={len(combo_val)})")

    print(f"\nCEILING (combo - baseline-restricted): overall {combo_auc - base_auc:+.4f}  "
          f"late_window {combo_late - base_late:+.4f}")
    print("\nfeature importances (baseline+oracle combo classifier):")
    imp = pd.Series(clf_combo.feature_importances_, index=combo_cols).sort_values(ascending=False)
    print(imp.head(15).to_string())


if __name__ == "__main__":
    main()

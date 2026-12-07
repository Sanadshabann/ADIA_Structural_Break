"""Does the two-sample/matched-window discrepancy model (two_sample/) add
value on top of the current best component (S1-expanding+BOCPD+rel_t+
whitening)? Same supplementary-feature methodology as every prior test
this session -- judge by incremental XGBoost contribution, not standalone
pairwise AUC (the BOCPD lesson).

Critical methodological fix (per external review): the two-sample network
is supervised and was trained on 1600/2000 series. Evaluating its feature
on series it was trained on is leaky/optimistic. This script therefore
enforces a STRICT OOF split taken directly from two_sample/artifacts/
split_ids.npz: the XGBoost baseline is fit on the network's own 1600
training series, and everything is evaluated only on its 400 held-out
series -- the two-sample score has never seen these series' labels.

Also checks complementarity (per external review): is the two-sample score
just a noisy copy of S1, or does it carry independent signal on exactly
the rows/series where S1 struggles?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from two_sample.pair_sampling import WINDOW_SIZES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
TWO_SAMPLE_COLS = [f"twosample_disp_{w}" for w in WINDOW_SIZES]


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
    late_auc = late_window_auc(val_df)
    print(f"  {label:55s} n_feat={len(feature_cols):3d}  overall={auc:.4f}  late_window={late_auc:.4f}")
    return val_df, auc, late_auc


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features_2000.parquet")
    two_sample = pd.read_parquet("two_sample/cache/features_2000.parquet")

    data = s1.join(bocpd, how="inner").join(whiten, how="inner").join(two_sample, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])
    print(f"combined shape: {data.shape}")

    split = np.load("two_sample/artifacts/split_ids.npz")
    train_ids, val_ids = split["train_ids"], split["val_ids"]
    print(f"strict-OOF split from two_sample training: {len(train_ids)} train / {len(val_ids)} val "
          f"(val series were never used to fit the two-sample network)")

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    base_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)

    base_val, base_auc, base_late = run(base_cols, data, train_ids, val_ids,
                                         "baseline (S1-expanding+BOCPD+rel_t+whitening)")
    combo_val, combo_auc, combo_late = run(base_cols + TWO_SAMPLE_COLS, data, train_ids, val_ids,
                                            "+ two-sample discrepancy features")
    run(TWO_SAMPLE_COLS, data, train_ids, val_ids, "two-sample features alone")

    print(f"\ndelta overall TS-AUC:      {combo_auc - base_auc:+.4f}")
    print(f"delta late-window TS-AUC:  {combo_late - base_late:+.4f}")

    # --- complementarity: is two-sample just a noisy copy of the baseline,
    # or does it carry independent signal where the baseline struggles? ---
    print("\n=== complementarity check (on strict-OOF val rows) ===")
    val_mask = data.index.get_level_values("id").isin(val_ids)
    val_two_sample = data.loc[val_mask, TWO_SAMPLE_COLS]
    for col in TWO_SAMPLE_COLS:
        corr = np.corrcoef(val_two_sample[col].values, base_val["score"].values)[0, 1]
        print(f"  corr({col}, baseline_score) = {corr:+.4f}")

    err_df = base_val[["target"]].copy()
    err_df["rel_t"] = data.loc[val_mask, "rel_t"].values
    err_df["rank_error"] = ranking_errors(
        err_df.assign(score=base_val["score"].values), "score"
    )
    hard_mask = err_df["rank_error"] > 0.8
    print(f"\n{hard_mask.sum()} / {len(err_df)} val rows are baseline 'catastrophic failures' (rank_error>0.8)")
    for col in TWO_SAMPLE_COLS:
        vals = val_two_sample[col].values
        y = err_df["target"].values
        if hard_mask.sum() > 20 and y[hard_mask.values].min() != y[hard_mask.values].max():
            auc_hard = roc_auc_score(y[hard_mask.values], vals[hard_mask.values])
        else:
            auc_hard = float("nan")
        print(f"  {col}: AUC on baseline-catastrophic rows = {auc_hard:.4f}  (0.5 = no rescue value)")


if __name__ == "__main__":
    main()

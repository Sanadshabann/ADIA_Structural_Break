"""Kill Switch #2 for synthetic pretraining: does the pretrained
encoder's discrepancy feature add value on top of S1+BOCPD+whitening at
2000-series screening scale? Given this session's established lesson
(screening gains in the +0.003-0.02 range have repeatedly evaporated at
full scale), only a LARGE screening-scale gain justifies a full-scale
confirmation -- this uses the moonshot bar (>=+0.01) rather than the
feature-bar (+0.003) from earlier in the session."""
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
SYNTH_COLS = [f"synth_disp_{w}" for w in (8, 16, 32, 64, 128, 256)]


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
    return auc, late_auc


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features_2000.parquet")
    synth = pd.read_parquet("synth_pretrain/cache/features_2000.parquet")

    data = s1.join(bocpd, how="inner").join(whiten, how="inner").join(synth, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])
    print(f"combined shape: {data.shape}")

    all_ids = data.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    base_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)

    base_auc, base_late = run(base_cols, data, train_ids, val_ids, "baseline (S1-expanding+BOCPD+rel_t+whitening)")
    combo_auc, combo_late = run(base_cols + SYNTH_COLS, data, train_ids, val_ids, "+ synth-pretrained discrepancy features")
    run(SYNTH_COLS, data, train_ids, val_ids, "synth features alone")

    print(f"\ndelta overall TS-AUC:      {combo_auc - base_auc:+.4f}")
    print(f"delta late-window TS-AUC:  {combo_late - base_late:+.4f}")
    print(f"\nmoonshot bar is >=+0.01 full-scale; this is a 2000-series screen -- "
          f"only proceed to full-scale confirmation if this clears roughly 2x that "
          f"(given the GARCH/PIT-basis screening-noise lesson).")


if __name__ == "__main__":
    main()

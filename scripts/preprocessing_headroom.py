"""Preprocessing-selection headroom test (per external review): before
building any history-based selector, quantify the theoretical upper bound
from choosing the best null-model preprocessing per series. Trains the
same S1+BOCPD+rel_t+whitening(T_j) XGBoost architecture for each candidate
scale model T_j in {fixed, ewma (current default), garch, ecdf_only},
gets OOF val predictions, computes per-series ranking-error burden under
each, then asks: if an oracle could pick the best T_j per series (using
future labels -- not deployable, upper bound only), how much would TS-AUC
improve over the best single global T_j? If headroom is ~0.001, stop --
preprocessing routing can't close the gap. If ~0.01-0.02, there's a real
signal worth chasing with a label-free selector (see
scripts/preprocessing_selector_validity.py)."""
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
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
CANDIDATES = ["fixed", "ewma", "garch", "ecdf_only"]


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


def whiten_cache_path(mode):
    suffix = "" if mode == "ewma" else f"_{mode}"
    return f"whitening/cache/features{suffix}_2000.parquet"


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale_2000.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    s1_cols = [c for fam in FAMILIES.values() for c in fam]

    all_ids = s1.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]
    print(f"{len(train_ids)} train / {len(val_ids)} val series")

    val_preds = {}
    val_target = None
    for mode in CANDIDATES:
        whiten = pd.read_parquet(whiten_cache_path(mode))
        data = s1.join(bocpd, how="inner").join(whiten, how="inner")
        abs_time = data.index.get_level_values("time")
        min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
        data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
        data["log_rel_t"] = np.log1p(data["rel_t"])
        feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)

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
        print(f"  T={mode:12s}  overall={auc:.4f}  late_window={late_auc:.4f}")

        val_preds[mode] = val_df["score"]
        if val_target is None:
            val_target = val_df["target"]

    # --- per-series ranking-error burden under each candidate ---
    err = {}
    for mode in CANDIDATES:
        df = pd.DataFrame({"score": val_preds[mode], "target": val_target})
        df = df.reset_index()
        df["rel_t"] = df["time"] - df.groupby("id")["time"].transform("min")
        df = df.set_index(["id", "time"])
        df["rank_error"] = ranking_errors(df, "score")
        err[mode] = df.groupby("id")["rank_error"].mean()
    err_df = pd.DataFrame(err)
    print("\nper-series mean ranking error by candidate:")
    print(err_df.describe().loc[["mean", "std"]])

    best_mode_per_series = err_df.idxmin(axis=1)
    print("\noracle's preferred T_j distribution across val series:")
    print(best_mode_per_series.value_counts())

    # --- oracle headroom: build a row-level score using each series'
    # oracle-best candidate (cheats with future labels -- upper bound only) ---
    frames = []
    for mode in CANDIDATES:
        df = pd.DataFrame({"score": val_preds[mode], "target": val_target})
        frames.append(df)
    combined = pd.concat(frames, keys=CANDIDATES, names=["mode"])

    oracle_rows = []
    for sid, best_mode in best_mode_per_series.items():
        sub = combined.xs(best_mode, level="mode").xs(sid, level="id", drop_level=False)
        oracle_rows.append(sub)
    oracle_df = pd.concat(oracle_rows)
    oracle_auc = ts_auc(oracle_df, "score")
    oracle_late = late_window_auc(oracle_df)

    single_aucs = {
        m: ts_auc(pd.DataFrame({"score": val_preds[m], "target": val_target}), "score") for m in CANDIDATES
    }
    best_single_mode = max(single_aucs, key=single_aucs.get)
    best_single_auc = single_aucs[best_single_mode]
    best_single_late = late_window_auc(pd.DataFrame({"score": val_preds[best_single_mode], "target": val_target}))

    print(f"\nbest single global T_j: {best_single_mode}  overall={best_single_auc:.4f}  late={best_single_late:.4f}")
    print(f"oracle per-series T_j:              overall={oracle_auc:.4f}  late={oracle_late:.4f}")
    print(f"\nORACLE HEADROOM: overall {oracle_auc - best_single_auc:+.4f}  late-window {oracle_late - best_single_late:+.4f}")

    err_df.to_parquet("artifacts/preprocessing_candidate_rank_error.parquet")
    for mode in CANDIDATES:
        pd.DataFrame({"score": val_preds[mode], "target": val_target}).to_parquet(
            f"artifacts/preprocessing_candidate_val_preds_{mode}.parquet"
        )
    print("\nsaved per-series rank errors and val predictions to artifacts/ for the selector-validity check")


if __name__ == "__main__":
    main()

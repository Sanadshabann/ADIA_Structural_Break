"""Controlled base-learner diversity experiment, per explicit research
plan: SAME feature matrix, SAME train/val split as the frozen XGBoost
(S1), no feature changes, no broad hyperparameter search. Question is
diversity (do different learners make DIFFERENT mistakes), not which
learner is individually best.

Evaluation order (each step recorded so gains are attributable):
  A. XGBoost alone (reference, reused from the frozen baseline -- not retrained)
  B. XGB + CatBoost
  C. best XGB + {Cat, LGBM, ExtraTrees, HGB} blend (or multi-way)
  D. C blended with S2
  E. D + retrieval calibration

Cross-sectional rank averaging across series is explicitly assessed and
SKIPPED as a deployable mechanism: per challenge_doc.md, inference runs
per-series in separate processes with no shared memory, so a model
cannot access other series' predictions at inference time to rank
against them. Only single-series-causal candidates are blended.
"""
import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
CATASTROPHIC_THRESH = 0.7
REL_TIME_BINS = [0, 10, 20, 40, 80, 160, 320, 640, 10**9]
REL_TIME_LABELS = ["0-10", "10-20", "20-40", "40-80", "80-160", "160-320", "320-640", "640+"]
AGE_BINS = [-1, 0, 5, 10, 20, 40, 80, 160, 10**9]
AGE_LABELS = ["0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", "160+"]


def _add_rel_t(df):
    d = df.reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    return d


def rel_time_bin_auc(score: pd.Series, target: pd.Series) -> pd.DataFrame:
    d = _add_rel_t(pd.DataFrame({"score": score, "target": target}))
    d["bin"] = pd.cut(d["rel_t"], bins=REL_TIME_BINS, labels=REL_TIME_LABELS)
    rows = []
    for b, grp in d.groupby("bin", observed=True):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        rows.append((str(b), len(grp), roc_auc_score(y, grp["score"].values)))
    return pd.DataFrame(rows, columns=["rel_t_bin", "n", "auc"])


def rank_error_series(score: pd.Series, target: pd.Series) -> pd.Series:
    d = pd.DataFrame({"score": score, "target": target})
    d = _add_rel_t(d).set_index(["id", "time"])
    return ranking_errors(d, "score")


def age_bin_rank_error(rank_err: pd.Series, y_index: pd.DataFrame) -> pd.DataFrame:
    d = rank_err.rename("rank_error").reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
    broke = d[d["tau_index"] != -1].copy()
    broke["age"] = broke["rel_t"] - broke["tau_index"]
    broke = broke[broke["age"] >= 0]
    broke["age_bin"] = pd.cut(broke["age"], bins=AGE_BINS, labels=AGE_LABELS)
    rows = []
    for b, grp in broke.groupby("age_bin", observed=True):
        rows.append((str(b), len(grp), grp["rank_error"].mean()))
    return pd.DataFrame(rows, columns=["age_bin", "n", "mean_rank_error"])


def blend_grid(score_a: pd.Series, score_b: pd.Series, target: pd.Series, label_a="A", label_b="B"):
    best = (None, -1.0)
    rows = []
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = alpha * score_a + (1 - alpha) * score_b
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        rows.append((alpha, auc))
        if auc > best[1]:
            best = (alpha, auc)
    print(f"  blend {label_a}(alpha) + {label_b}(1-alpha):  best alpha={best[0]:.2f}  TS-AUC={best[1]:.4f}")
    return best


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    all_ids = data.index.get_level_values("id").unique().values
    train_ids = np.array([i for i in all_ids if i not in set(val_ids)])
    print(f"{len(train_ids)} train / {len(val_ids)} val series (canonical split, unchanged)")

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    print(f"feature matrix: {len(feature_cols)} columns (UNCHANGED from frozen S1)")

    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    X_train, y_train = data.loc[train_mask, feature_cols], data.loc[train_mask, "target"]
    X_val = data.loc[val_mask, feature_cols]
    val_index = X_val.index
    target = data.loc[val_mask, "target"]

    y_index = pd.read_parquet("Data/y_train_index.parquet")

    # --- A: XGBoost reference (reuse frozen baseline, do not retrain) ---
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    xgb_score = base.loc[val_index, "s1_score"]
    print(f"\n[A] XGBoost (frozen reference): TS-AUC={ts_auc(pd.DataFrame({'score': xgb_score, 'target': target}), 'score'):.4f}")

    candidates = {}

    def _train_and_free(key, description, model):
        print(f"\ntraining {key}: {description}...", flush=True)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        score = pd.Series(model.predict_proba(X_val)[:, 1], index=val_index)
        candidates[key] = (score, elapsed)
        del model
        gc.collect()
        peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"  done in {elapsed:.1f}s  (peak RSS so far: {peak_rss_gb:.1f} GB)", flush=True)

    _train_and_free("CatBoost", "n=500, depth=6, lr=0.05",
                     CatBoostClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                                         random_state=SEED, verbose=False))

    _train_and_free("CatBoost-deep", "n=300, depth=8, lr=0.05, l2_leaf_reg=5 -- different inductive bias",
                     CatBoostClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, l2_leaf_reg=5,
                                         random_state=SEED, verbose=False))

    _train_and_free("LightGBM", "n=300, depth=6, lr=0.05",
                     lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                         subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbosity=-1))

    # ExtraTrees with n_jobs=-1 on ~4M rows OOM-killed a prior run of this
    # script (silently -- SIGKILL gives no traceback). Bounded parallelism
    # and shallower/fewer/subsampled trees to keep memory in check; still
    # a genuinely different inductive bias (bagging, not boosting).
    _train_and_free("ExtraTrees", "n=150, depth=10, n_jobs=8, max_samples=0.5 -- bagging, not boosting",
                     ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=8,
                                           max_samples=0.5, bootstrap=True, random_state=SEED))

    _train_and_free("HistGB", "max_iter=300, depth=6, lr=0.05",
                     HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05,
                                                     random_state=SEED))

    xgb_rank_err = rank_error_series(xgb_score, target)
    xgb_per_series_err = xgb_rank_err.groupby(level="id").mean()
    xgb_catastrophic_ids = xgb_per_series_err[xgb_per_series_err > CATASTROPHIC_THRESH].index
    print(f"\nXGBoost catastrophic-failure series (rank_error>{CATASTROPHIC_THRESH}): {len(xgb_catastrophic_ids)}")

    print("\n" + "=" * 100)
    print("PER-CANDIDATE DIAGNOSTICS (all vs. XGBoost)")
    print("=" * 100)
    results = {}
    for name, (score, runtime) in candidates.items():
        standalone = ts_auc(pd.DataFrame({"score": score, "target": target}), "score")
        corr_score = score.corr(xgb_score)
        cand_rank_err = rank_error_series(score, target)
        corr_rank_err = cand_rank_err.corr(xgb_rank_err)

        cand_per_series_err = cand_rank_err.groupby(level="id").mean()
        rescued = cand_per_series_err.loc[xgb_catastrophic_ids] < 0.5
        n_rescued = int(rescued.sum())
        frac_rescued = n_rescued / max(len(xgb_catastrophic_ids), 1)

        print(f"\n--- {name} (train+predict runtime: {runtime:.1f}s) ---")
        print(f"  standalone TS-AUC:              {standalone:.4f}")
        print(f"  corr(score, XGBoost):           {corr_score:+.4f}")
        print(f"  corr(rank_error, XGBoost):      {corr_rank_err:+.4f}")
        print(f"  XGB-catastrophic rescued:       {n_rescued}/{len(xgb_catastrophic_ids)} ({frac_rescued:.1%})")

        rel_bins = rel_time_bin_auc(score, target)
        print("  AUC by rel_t bin:")
        print("    " + rel_bins.to_string(index=False).replace("\n", "\n    "))
        age_bins = age_bin_rank_error(cand_rank_err, y_index)
        print("  mean rank-error by break age:")
        print("    " + age_bins.to_string(index=False).replace("\n", "\n    "))

        best_alpha, best_blend_auc = blend_grid(xgb_score, score, target, "XGB", name)
        delta = best_blend_auc - 0.6211
        results[name] = {
            "score": score, "standalone": standalone, "corr_score": corr_score, "corr_rank_err": corr_rank_err,
            "n_rescued": n_rescued, "frac_rescued": frac_rescued, "best_alpha": best_alpha,
            "best_blend_auc": best_blend_auc, "delta_vs_xgb_alone": delta, "runtime": runtime,
        }

        kill = (delta < 0.0003) and (corr_rank_err > 0.9)
        print(f"  --> delta vs XGB alone: {delta:+.4f}  {'KILL (low blend gain + highly correlated errors)' if kill else 'KEEP for next stage'}")

    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    summary = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "score"} for k, v in results.items()}).T
    print(summary.to_string())

    out_dir = Path("artifacts")
    scores_df = pd.DataFrame({name: v["score"] for name, v in results.items()})
    scores_df["xgb"] = xgb_score
    scores_df["target"] = target
    scores_df.to_parquet(out_dir / "base_learner_diversity_val_preds.parquet")
    print(f"\nsaved candidate predictions -> {out_dir}/base_learner_diversity_val_preds.parquet")

    print("\nNOTE on rank-averaging: SKIPPED as a deployable mechanism. Per challenge_doc.md, "
          "inference runs one series at a time in separate processes with no shared memory -- "
          "a model cannot access other series' scores at inference time to rank against them.")


if __name__ == "__main__":
    main()

"""Research Stage 0.75 -- Harvest Ensemble Diversity. SAME feature set
throughout (no feature changes); goal is DIFFERENT ERRORS, not stronger
standalone learners. All forest-based models use bounded n_jobs/
max_samples (an unbounded ExtraTrees(n_jobs=-1) OOM-killed a prior run
of this research line -- see scripts/base_learner_diversity_test.py's
comment) and explicit gc.collect() between models.
"""
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
CATASTROPHIC_THRESH = 0.7
SHARED_CONTEXT = ["bocpd_score", "rel_t", "log_rel_t"]

SUBSPACE_GROUPS = {
    "raw_statistical": FAMILIES["scale_basic"] + FAMILIES["scale_multiscale"] + FAMILIES["sequential"] + FAMILIES["residual"],
    "whitening_pit_scale": list(WHITEN_COLS),
    "dependence_acf": FAMILIES["dependence"],
    "distribution_tail_location": (FAMILIES["distribution"] + FAMILIES["tail_mass"]
                                     + FAMILIES["location_basic"] + FAMILIES["location_multiscale"]),
}


def _add_rel_t(df):
    d = df.reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    return d


def rank_error_series(score: pd.Series, target: pd.Series) -> pd.Series:
    d = pd.DataFrame({"score": score, "target": target})
    d = _add_rel_t(d).set_index(["id", "time"])
    return ranking_errors(d, "score")


def diagnose(name, score, target, xgb_score, xgb_rank_err, xgb_catastrophic_ids,
             ref_scores=None, ref_rank_errs=None):
    """ref_scores/ref_rank_errs: dict of {other_model_name: series} for extra
    correlation reporting (e.g. CatBoost-deep, existing ET)."""
    standalone = ts_auc(pd.DataFrame({"score": score, "target": target}), "score")
    corr_xgb = score.corr(xgb_score)
    cand_rank_err = rank_error_series(score, target)
    corr_rank_xgb = cand_rank_err.corr(xgb_rank_err)

    cand_per_series_err = cand_rank_err.groupby(level="id").mean()
    rescued = cand_per_series_err.loc[xgb_catastrophic_ids] < 0.5
    n_rescued = int(rescued.sum())

    print(f"  {name}: standalone={standalone:.4f}  corr(XGB)={corr_xgb:+.4f}  "
          f"rank_err_corr(XGB)={corr_rank_xgb:+.4f}  XGB-catastrophic rescued={n_rescued}/{len(xgb_catastrophic_ids)}")
    if ref_scores:
        for ref_name, ref_score in ref_scores.items():
            print(f"    corr({name}, {ref_name}) score={score.corr(ref_score):+.4f}  "
                  f"rank_err={cand_rank_err.corr(ref_rank_errs[ref_name]):+.4f}")
    return {"score": score, "rank_err": cand_rank_err, "standalone": standalone,
            "corr_xgb": corr_xgb, "corr_rank_xgb": corr_rank_xgb, "n_rescued": n_rescued}


def train_bounded(model_cls, X_train, y_train, X_val, **kwargs):
    t0 = time.perf_counter()
    m = model_cls(**kwargs)
    m.fit(X_train, y_train)
    score = pd.Series(m.predict_proba(X_val)[:, 1], index=X_val.index)
    elapsed = time.perf_counter() - t0
    del m
    gc.collect()
    return score, elapsed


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
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)
    print(f"{len(train_ids)} train / {len(val_ids)} val series (canonical split, unchanged)", flush=True)

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    full_feature_cols = s1_cols + SHARED_CONTEXT + list(WHITEN_COLS)

    prior = pd.read_parquet("artifacts/base_learner_diversity_val_preds.parquet")
    target = prior["target"]
    xgb_score = prior["xgb"]
    catboost_deep_score = prior["CatBoost-deep"]
    et_orig_score = prior["ExtraTrees"]

    xgb_rank_err = rank_error_series(xgb_score, target)
    catboost_deep_rank_err = rank_error_series(catboost_deep_score, target)
    et_orig_rank_err = rank_error_series(et_orig_score, target)
    xgb_per_series_err = xgb_rank_err.groupby(level="id").mean()
    xgb_catastrophic_ids = xgb_per_series_err[xgb_per_series_err > CATASTROPHIC_THRESH].index
    print(f"XGBoost catastrophic-failure series: {len(xgb_catastrophic_ids)}", flush=True)

    X_train_full = data.loc[train_mask, full_feature_cols]
    y_train = data.loc[train_mask, "target"]
    X_val_full = data.loc[val_mask, full_feature_cols]

    all_scores = {"xgb": xgb_score, "CatBoost-deep": catboost_deep_score, "ExtraTrees": et_orig_score}
    all_rank_errs = {"CatBoost-deep": catboost_deep_rank_err, "ExtraTrees(orig)": et_orig_rank_err}

    print("\n" + "=" * 100 + "\n1. EXTRA-TREES DIVERSITY SWEEP\n" + "=" * 100, flush=True)
    et_configs = {
        "ET-A": dict(n_estimators=250, max_features="sqrt", min_samples_leaf=5, max_depth=10,
                     n_jobs=8, max_samples=0.5, bootstrap=True, random_state=SEED),
        "ET-B": dict(n_estimators=150, max_features=0.3, min_samples_leaf=25, max_depth=10,
                     n_jobs=8, max_samples=0.5, bootstrap=True, random_state=SEED),
        "ET-C": dict(n_estimators=150, max_features=0.7, max_depth=6,
                     n_jobs=8, max_samples=0.5, bootstrap=True, random_state=SEED),
        "ET-D": dict(n_estimators=150, max_features=0.15, min_samples_leaf=50, max_depth=14,
                     n_jobs=8, max_samples=0.5, bootstrap=True, random_state=SEED),
    }
    et_results = {}
    for name, cfg in et_configs.items():
        print(f"\ntraining {name}: {cfg}", flush=True)
        score, elapsed = train_bounded(ExtraTreesClassifier, X_train_full, y_train, X_val_full, **cfg)
        print(f"  done in {elapsed:.1f}s", flush=True)
        res = diagnose(name, score, target, xgb_score, xgb_rank_err, xgb_catastrophic_ids,
                        ref_scores={"ExtraTrees(orig)": et_orig_score, "CatBoost-deep": catboost_deep_score},
                        ref_rank_errs=all_rank_errs)
        et_results[name] = res
        all_scores[name] = score
        all_rank_errs[name] = res["rank_err"]

    print("\n" + "=" * 100 + "\n2. RANDOM FOREST\n" + "=" * 100, flush=True)
    print("training RandomForest (n=150, depth=10, sqrt features, n_jobs=8, max_samples=0.5)...", flush=True)
    rf_score, elapsed = train_bounded(
        RandomForestClassifier, X_train_full, y_train, X_val_full,
        n_estimators=150, max_depth=10, max_features="sqrt", min_samples_leaf=5,
        n_jobs=8, max_samples=0.5, random_state=SEED,
    )
    print(f"  done in {elapsed:.1f}s", flush=True)
    rf_res = diagnose("RandomForest", rf_score, target, xgb_score, xgb_rank_err, xgb_catastrophic_ids,
                       ref_scores={"ExtraTrees(orig)": et_orig_score, "CatBoost-deep": catboost_deep_score},
                       ref_rank_errs=all_rank_errs)
    all_scores["RandomForest"] = rf_score
    all_rank_errs["RandomForest"] = rf_res["rank_err"]

    print("\n" + "=" * 100 + "\n3. RANDOM-SUBSPACE TREE MODELS (ExtraTrees on feature subsets)\n" + "=" * 100, flush=True)
    subspace_results = {}
    for name, cols in SUBSPACE_GROUPS.items():
        full_cols = cols + SHARED_CONTEXT
        print(f"\ntraining subspace-{name}  ({len(cols)} evidence cols + {len(SHARED_CONTEXT)} shared context)...",
              flush=True)
        score, elapsed = train_bounded(
            ExtraTreesClassifier, data.loc[train_mask, full_cols], y_train, data.loc[val_mask, full_cols],
            n_estimators=150, max_depth=10, n_jobs=8, max_samples=0.5, bootstrap=True, random_state=SEED,
        )
        print(f"  done in {elapsed:.1f}s", flush=True)
        res = diagnose(f"subspace-{name}", score, target, xgb_score, xgb_rank_err, xgb_catastrophic_ids)
        subspace_results[name] = res
        all_scores[f"subspace-{name}"] = score
        all_rank_errs[f"subspace-{name}"] = res["rank_err"]

    print("\n" + "=" * 100 + "\n4. SEED BAGGING CHECK\n" + "=" * 100, flush=True)
    cbd_seed_scores = {0: catboost_deep_score}
    for seed in (1, 2):
        print(f"\ntraining CatBoost-deep seed={seed}...", flush=True)
        t0 = time.perf_counter()
        m = CatBoostClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, l2_leaf_reg=5,
                                random_state=seed, verbose=False)
        m.fit(X_train_full, y_train)
        cbd_seed_scores[seed] = pd.Series(m.predict_proba(X_val_full)[:, 1], index=X_val_full.index)
        del m
        gc.collect()
        print(f"  done in {time.perf_counter()-t0:.1f}s", flush=True)

    et_seed_scores = {0: et_orig_score}
    for seed in (1, 2):
        print(f"\ntraining ExtraTrees(orig config) seed={seed}...", flush=True)
        score, elapsed = train_bounded(
            ExtraTreesClassifier, X_train_full, y_train, X_val_full,
            n_estimators=150, max_depth=10, n_jobs=8, max_samples=0.5, bootstrap=True, random_state=seed,
        )
        et_seed_scores[seed] = score
        print(f"  done in {elapsed:.1f}s", flush=True)

    for label, seed_scores in [("CatBoost-deep", cbd_seed_scores), ("ExtraTrees", et_seed_scores)]:
        print(f"\n--- {label} seed comparison ---")
        pairwise_corrs = []
        for s1_, s2_ in [(0, 1), (0, 2), (1, 2)]:
            c = seed_scores[s1_].corr(seed_scores[s2_])
            pairwise_corrs.append(c)
            print(f"  corr(seed{s1_}, seed{s2_}) = {c:.4f}")
        avg_score = sum(seed_scores.values()) / len(seed_scores)
        avg_auc = ts_auc(pd.DataFrame({"score": avg_score, "target": target}), "score")
        best_single_auc = max(ts_auc(pd.DataFrame({"score": s, "target": target}), "score")
                               for s in seed_scores.values())
        print(f"  avg-of-3-seeds TS-AUC={avg_auc:.4f}  best-single-seed TS-AUC={best_single_auc:.4f}  "
              f"(avg pairwise corr={np.mean(pairwise_corrs):.4f})")
        verdict = "SEED VARIANCE ONLY -- use one model" if (np.mean(pairwise_corrs) > 0.99 and avg_auc <= best_single_auc + 0.0002) \
            else "seed-averaging helps or stabilizes -- consider retaining"
        print(f"  verdict: {verdict}")

    print("\n" + "=" * 100 + "\n5. ENSEMBLE SEARCH\n" + "=" * 100, flush=True)
    # candidate pool: XGB, CatBoost-deep, best-of-ET-variants (by diversity+contribution), RF
    et_variant_names = list(et_configs.keys())
    print("ET variant summary (standalone / rank_err_corr with XGB / rescued):")
    for name in et_variant_names:
        r = et_results[name]
        print(f"  {name}: standalone={r['standalone']:.4f}  rank_err_corr(XGB)={r['corr_rank_xgb']:+.4f}  "
              f"rescued={r['n_rescued']}")
    # pick ET variant with the best combination of low XGB-rank-err-corr and decent standalone
    et_best_name = min(et_variant_names + ["ExtraTrees_orig"],
                        key=lambda n: (et_results[n]["corr_rank_xgb"] if n != "ExtraTrees_orig" else 0.542))
    et_best_score = et_orig_score if et_best_name == "ExtraTrees_orig" else et_results[et_best_name]["score"]
    print(f"selected ET candidate for ensemble pool: {et_best_name}")

    pool = {"xgb": xgb_score, "CatBoost-deep": catboost_deep_score, "ET": et_best_score, "RF": rf_score}
    print(f"\ncandidate pool: {list(pool.keys())}")
    best_pool_weights, best_pool_auc = None, -1.0
    grid = np.arange(0.0, 0.71, 0.1)
    for w_xgb in grid:
        for w_cat in np.arange(0.0, 0.71 - w_xgb, 0.1):
            for w_et in np.arange(0.0, 0.71 - w_xgb - w_cat, 0.1):
                w_rf = 1.0 - w_xgb - w_cat - w_et
                if w_rf < 0 or w_rf > 0.7:
                    continue
                blend = w_xgb * pool["xgb"] + w_cat * pool["CatBoost-deep"] + w_et * pool["ET"] + w_rf * pool["RF"]
                auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
                if auc > best_pool_auc:
                    best_pool_weights, best_pool_auc = (w_xgb, w_cat, w_et, w_rf), auc
    print(f"best 4-way weights (xgb,catdeep,et,rf)={tuple(round(w,2) for w in best_pool_weights)}  "
          f"TS-AUC={best_pool_auc:.4f}")
    new_s1 = (best_pool_weights[0] * pool["xgb"] + best_pool_weights[1] * pool["CatBoost-deep"]
              + best_pool_weights[2] * pool["ET"] + best_pool_weights[3] * pool["RF"])

    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    s2 = base.loc[new_s1.index, "s2_score"]

    print("\n--- metric A: incremental blend with OLD frozen S1:S2 ensemble ---")
    frozen_blend = 0.8 * xgb_score + 0.2 * s2  # matches frozen alpha=0.8
    best_a = (None, -1.0)
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = (1 - alpha) * frozen_blend + alpha * new_s1
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best_a[1]:
            best_a = (alpha, auc)
    print(f"  best alpha={best_a[0]:.2f}  TS-AUC={best_a[1]:.4f}  (delta vs frozen 0.6225: {best_a[1]-0.6225:+.4f})")

    print("\n--- metric B: component-replacement, best(new_S1, S2) directly (the true production comparison) ---")
    best_b = (None, -1.0)
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = alpha * new_s1 + (1 - alpha) * s2
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best_b[1]:
            best_b = (alpha, auc)
    print(f"  best alpha={best_b[0]:.2f}  TS-AUC={best_b[1]:.4f}  (delta vs frozen 0.6225: {best_b[1]-0.6225:+.4f})")
    d_score = best_b[0] * new_s1 + (1 - best_b[0]) * s2

    print("\n" + "=" * 100 + "\n6. RETRIEVAL ON TOP (unchanged mechanism, k=40, c=2.0)\n" + "=" * 100, flush=True)
    phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
    PHENOTYPE_COLS = [
        "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
        "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
        "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
    ]

    def per_series_rank_error_local(score, tgt):
        return rank_error_series(score, tgt).groupby(level="id").mean()

    err_d = per_series_rank_error_local(d_score, target).rename("err_d")
    err_s2 = per_series_rank_error_local(s2, target).rename("err_s2")
    delta_df = pd.concat([err_d, err_s2], axis=1).join(phen[PHENOTYPE_COLS], how="inner")
    delta_df["delta"] = delta_df["err_d"] - delta_df["err_s2"]

    ids = delta_df.index.values
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=SEED)
    fold_aucs = {"c0": [], "c2": []}
    for ret_train_idx, ret_val_idx in gss.split(ids, groups=ids):
        ret_train_ids, ret_val_ids = ids[ret_train_idx], ids[ret_val_idx]
        scaler = StandardScaler()
        X_train_r = scaler.fit_transform(delta_df.loc[ret_train_ids, PHENOTYPE_COLS].fillna(0.0))
        X_val_r = scaler.transform(delta_df.loc[ret_val_ids, PHENOTYPE_COLS].fillna(0.0))
        nn = NearestNeighbors(n_neighbors=40).fit(X_train_r)
        _, neighbor_idx = nn.kneighbors(X_val_r)
        train_delta = delta_df.loc[ret_train_ids, "delta"].values
        delta_pred = train_delta[neighbor_idx].mean(axis=1)
        delta_pred_c = delta_pred - delta_pred.mean()

        mask = d_score.index.get_level_values("id").isin(ret_val_ids)
        sub_d, sub_s2, sub_t = d_score[mask], s2[mask], target[mask]
        alpha_map = pd.Series(delta_pred_c, index=ret_val_ids)
        dp = sub_d.index.get_level_values("id").map(alpha_map).values

        for c, key in [(0.0, "c0"), (2.0, "c2")]:
            alpha_i = np.clip(best_b[0] - c * dp, 0.0, 1.0)
            blend = alpha_i * sub_d + (1 - alpha_i) * sub_s2
            auc = ts_auc(pd.DataFrame({"score": blend, "target": sub_t}), "score")
            fold_aucs[key].append(auc)
    lift = np.mean(fold_aucs["c2"]) - np.mean(fold_aucs["c0"])
    print(f"  5-fold mean: no-calibration={np.mean(fold_aucs['c0']):.4f}  calibrated={np.mean(fold_aucs['c2']):.4f}  "
          f"lift={lift:+.4f}")

    print("\n" + "=" * 100 + "\nFULL CHAIN SUMMARY\n" + "=" * 100)
    print(f"  XGB alone:                        0.6211")
    print(f"  new S1 4-way ensemble:             {best_pool_auc:.4f}")
    print(f"  A. incremental blend w/ old frozen: {best_a[1]:.4f}  (delta: {best_a[1]-0.6225:+.4f})")
    print(f"  B. component-replacement best(S1,S2): {best_b[1]:.4f}  (delta: {best_b[1]-0.6225:+.4f})  <- true comparison")
    print(f"  + retrieval calibration:            ~{best_b[1]+lift:.4f}  (delta: {best_b[1]+lift-0.6225:+.4f})")

    out_dir = Path("artifacts")
    scores_df = pd.DataFrame(all_scores)
    scores_df["target"] = target
    scores_df.to_parquet(out_dir / "ensemble_diversity_stage3_val_preds.parquet")
    print(f"\nsaved all candidate predictions -> {out_dir}/ensemble_diversity_stage3_val_preds.parquet")


if __name__ == "__main__":
    main()

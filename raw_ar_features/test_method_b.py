"""Method B: train a SPECIALIZED model using ONLY the raw-AR-residual
feature block, then test whether its predictions add value to the
current ~0.6260 ensemble. Per instructions, runs the pairwise asymmetry
diagnostic BEFORE any large blend search -- a cheap kill switch before
Method A's more expensive full-ensemble retraining.

Run: python -m raw_ar_features.test_method_b
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raw_ar_features.baseline import load_current_best  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402
from scripts.experiment_harness import pairwise_incremental_value, PAIRWISE_BLEND_ALPHAS  # noqa: E402

DATA = "Data"
SEED = 0


def _add_rel_t(df):
    d = df.reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    return d


def per_series_rank_error(score, target):
    d = pd.DataFrame({"score": score, "target": target})
    d = _add_rel_t(d).set_index(["id", "time"])
    return ranking_errors(d, "score").groupby(level="id").mean()


def corrective_efficiency(pv: dict) -> float:
    """fix_rate / (fix_rate + break_rate) -- what fraction of this
    candidate's disagreements with the baseline are corrective. 0.5 =
    coin flip (no real value), >0.5 = net corrective, <0.5 = net
    harmful. NaN if there are no disagreements at all."""
    denom = pv["pair_fix_rate"] + pv["pair_break_rate"]
    return pv["pair_fix_rate"] / denom if denom > 0 else float("nan")


def main():
    raw_ar = pd.read_parquet("raw_ar_features/cache/features.parquet")
    feature_cols = list(raw_ar.columns)
    print(f"raw-AR feature block: {len(feature_cols)} columns")

    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    all_ids = raw_ar.index.get_level_values("id").unique().values
    train_ids = np.array([i for i in all_ids if i not in set(val_ids)])
    print(f"{len(train_ids)} train / {len(val_ids)} val series")

    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    data = raw_ar.join(y, how="inner")

    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)

    print("training specialized CatBoost on ONLY the raw-AR block...")
    t0 = time.perf_counter()
    model = CatBoostClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, verbose=False)
    model.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    candidate = pd.Series(model.predict_proba(data.loc[val_mask, feature_cols])[:, 1],
                           index=data.loc[val_mask].index)
    runtime = time.perf_counter() - t0
    print(f"  done in {runtime:.1f}s")

    current_best, target, s1_ens, s2 = load_current_best()
    common_idx = candidate.index.intersection(current_best.index)
    candidate, current_best, target = candidate.loc[common_idx], current_best.loc[common_idx], target.loc[common_idx]

    print("\n=== 1. standalone TS-AUC ===")
    standalone = ts_auc(pd.DataFrame({"score": candidate, "target": target}), "score")
    print(f"  {standalone:.4f}")

    print("\n=== 2. blend TS-AUC (small grid vs current-best 0.6260) ===")
    best_alpha, best_blend = 0.0, ts_auc(pd.DataFrame({"score": current_best, "target": target}), "score")
    for alpha in np.arange(0.0, 0.51, 0.05):  # candidate is weak standalone -- only search modest weights
        blend = (1 - alpha) * current_best + alpha * candidate
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best_blend:
            best_alpha, best_blend = alpha, auc
    delta = best_blend - 0.6260
    print(f"  best alpha={best_alpha:.2f}  TS-AUC={best_blend:.4f}  delta vs 0.6260: {delta:+.4f}")

    print("\n=== 3-5. pairwise asymmetry diagnostic (baseline = current-best 0.6260) ===")
    pairwise_raw = pairwise_incremental_value(current_best, candidate, target)
    print(f"  raw candidate: fix={pairwise_raw['pair_fix_rate']:.5f}  break={pairwise_raw['pair_break_rate']:.5f}  "
          f"net={pairwise_raw['pair_net_gain']:+.5f}  corrective_efficiency={corrective_efficiency(pairwise_raw):.4f}")
    pairwise_by_alpha = {}
    for alpha in PAIRWISE_BLEND_ALPHAS:
        blended = (1 - alpha) * current_best + alpha * candidate
        pv = pairwise_incremental_value(current_best, blended, target)
        pairwise_by_alpha[alpha] = pv
        print(f"  alpha={alpha:.2f}: fix={pv['pair_fix_rate']:.5f}  break={pv['pair_break_rate']:.5f}  "
              f"net={pv['pair_net_gain']:+.5f}  corrective_efficiency={corrective_efficiency(pv):.4f}")

    print("\n=== 6. corrective efficiency summary ===")
    print("  (0.5 = coin flip / no value, >0.5 = net corrective, <0.5 = net harmful)")

    # --- 7/8/9: detectability-subgroup breakdowns ---
    print("\n=== 7-9. results by intrinsic-detectability subgroup ===")
    det = pd.read_parquet("artifacts/intrinsic_detectability_matrix.parquet")
    raw_ar_cols = [c for c in det.columns if c.startswith("ar_residual__")]
    pit_cols = [c for c in det.columns if c.startswith("pit_z__") or c.startswith("pit_u__")]
    det = det.copy()
    det["raw_ar_detect_pct"] = pd.concat({c: det[c].abs().rank(pct=True) for c in raw_ar_cols}, axis=1).mean(axis=1)
    det["pit_detect_pct"] = pd.concat({c: det[c].abs().rank(pct=True) for c in pit_cols}, axis=1).mean(axis=1)

    err_candidate = per_series_rank_error(candidate, target).rename("err_candidate")
    err_baseline = per_series_rank_error(current_best, target).rename("err_baseline_reconstructed")
    det = det.join(err_candidate, how="left").join(err_baseline, how="left")

    print("\n-- 7. by overall_detect_score quartile (needs the scored matrix) --")
    scored = pd.read_parquet("artifacts/intrinsic_detectability_matrix_scored.parquet")
    det["overall_detect_score"] = scored["overall_detect_score"]
    det["detect_quartile"] = pd.qcut(det["overall_detect_score"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    for q, grp in det.groupby("detect_quartile", observed=True):
        print(f"  {q} (n={len(grp)}): mean err_baseline={grp['err_baseline_reconstructed'].mean():.4f}  "
              f"mean err_candidate={grp['err_candidate'].mean():.4f}  "
              f"delta(baseline-candidate, +=candidate better)={grp['err_baseline_reconstructed'].mean()-grp['err_candidate'].mean():+.4f}")

    print("\n-- 8. high raw-AR-detectability (>=0.6) / low PIT-detectability (<=0.4) cases --")
    target_pop = det[(det["raw_ar_detect_pct"] >= 0.6) & (det["pit_detect_pct"] <= 0.4)]
    print(f"  n={len(target_pop)}")
    if len(target_pop):
        print(f"  mean err_baseline={target_pop['err_baseline_reconstructed'].mean():.4f}  "
              f"mean err_candidate={target_pop['err_candidate'].mean():.4f}  "
              f"delta={target_pop['err_baseline_reconstructed'].mean()-target_pop['err_candidate'].mean():+.4f}")

    print("\n-- 9. both_bad cases with post_break_len >= 30 --")
    both_bad_runway = det[(scored["category"] == "both_bad") & (det["post_break_len"] >= 30)]
    print(f"  n={len(both_bad_runway)}")
    if len(both_bad_runway):
        print(f"  mean err_baseline={both_bad_runway['err_baseline_reconstructed'].mean():.4f}  "
              f"mean err_candidate={both_bad_runway['err_candidate'].mean():.4f}  "
              f"delta={both_bad_runway['err_baseline_reconstructed'].mean()-both_bad_runway['err_candidate'].mean():+.4f}")

    print("\n" + "=" * 100)
    print("KILL-RULE EVALUATION")
    print("=" * 100)
    ce_005 = corrective_efficiency(pairwise_by_alpha[PAIRWISE_BLEND_ALPHAS[0]])
    print(f"  pairwise fix~=break at alpha=0.05: corrective_efficiency={ce_005:.4f} "
          f"({'YES, coin-flip' if abs(ce_005-0.5) < 0.03 else 'NO, asymmetric'})")
    print(f"  full-scale delta (best blend): {delta:+.4f}")
    if delta <= 0.001 and abs(ce_005 - 0.5) < 0.03:
        print("  DECISION: KILL (fix~=break AND delta<=+0.001)")
    elif delta >= 0.002:
        print("  DECISION: KEEP as production candidate (delta>=+0.002)")
    else:
        print("  DECISION: borderline (+0.001 to +0.002) -- flag for judgment call, not auto-kill or auto-keep")


if __name__ == "__main__":
    main()

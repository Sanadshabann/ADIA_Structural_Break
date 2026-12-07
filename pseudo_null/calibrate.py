"""Phase 2/3: per-series, time-binned null calibration candidates A-E,
plus a GLOBAL (non-series-specific) control, gated by the pairwise
asymmetry diagnostic BEFORE any full blend search -- per instructions.

Time bins (per instructions, truncated to what H=128 pseudo-runs cover):
1-8, 9-16, 17-32, 33-64, 65-128 (129-256/257+ have no pseudo-null data
from this H=128 generation and fall back to the widest available bin's
stats -- documented, not silently wrong).

Candidates (per-series, per-t-bin null stats from pooled pseudo-runs):
  A: raw_score - null_mean_i(bin)
  B: (raw_score - null_mean_i(bin)) / (null_std_i(bin) + eps)
  C: empirical percentile of raw_score within series i's pseudo-null
     distribution at this bin (ECDF)
  D: normal-score transform of C
  E: logit(raw_score) - mean(logit(pseudo_score))_i(bin)
  GLOBAL: same percentile transform as C but pooling ALL series'
    pseudo-null at each bin (ignores series identity) -- a monotonic
    transform at fixed t cannot change cross-sectional ordering, so this
    control should show ~zero pairwise/blend value; if it doesn't,
    something is wrong with the setup, not with the series-specific signal.

Run: python -m pseudo_null.calibrate
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logit as sp_logit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402
from scripts.experiment_harness import pairwise_incremental_value, PAIRWISE_BLEND_ALPHAS  # noqa: E402
from raw_ar_features.baseline import load_current_best  # noqa: E402
from pseudo_null.safety_checks import check_feature_matrix  # noqa: E402

DATA = "Data"
T_BIN_EDGES = [0, 8, 16, 32, 64, 128, 10**9]
T_BIN_LABELS = ["1-8", "9-16", "17-32", "33-64", "65-128", "129+"]
EPS = 1e-3


def _clipped_logit(p, eps=1e-4):
    return sp_logit(np.clip(p, eps, 1 - eps))


def corrective_efficiency(pv: dict) -> float:
    denom = pv["pair_fix_rate"] + pv["pair_break_rate"]
    return pv["pair_fix_rate"] / denom if denom > 0 else float("nan")


def build_null_stats(traj: pd.DataFrame) -> dict:
    """Returns {bin_label: {id: {'mean','std','sorted_scores','logit_mean'}}}
    plus a 'global' key pooling across series per bin."""
    traj = traj.copy()
    traj["t_bin"] = pd.cut(traj["t"], bins=T_BIN_EDGES, labels=T_BIN_LABELS, include_lowest=True, right=True)
    traj["logit_score"] = _clipped_logit(traj["pseudo_score"].values)

    per_series = {}
    per_global = {}
    for b in T_BIN_LABELS:
        sub = traj[traj["t_bin"] == b]
        if len(sub) == 0:
            continue
        g = sub.groupby("id")["pseudo_score"]
        means = g.mean()
        stds = g.std()
        logit_means = sub.groupby("id")["logit_score"].mean()
        sorted_scores = {sid: np.sort(grp["pseudo_score"].values) for sid, grp in sub.groupby("id")}
        per_series[b] = {"mean": means, "std": stds, "logit_mean": logit_means, "sorted": sorted_scores}
        per_global[b] = np.sort(sub["pseudo_score"].values)
    return {"per_series": per_series, "global": per_global}


def apply_calibration(real_df: pd.DataFrame, null_stats: dict) -> pd.DataFrame:
    """real_df: index (id,time), columns [s1_score, rel_t]. Returns df
    with added candidate columns. Vectorized via merge (A/B/E) and a
    per-(id,bin)-group vectorized ECDF lookup (C/D/GLOBAL) -- a Python
    row-by-row loop over ~1M real rows with repeated .loc[] calls would
    be far too slow."""
    d = real_df.reset_index().copy()
    d["t_bin"] = pd.cut(d["rel_t"], bins=T_BIN_EDGES, labels=T_BIN_LABELS, include_lowest=True, right=True).astype(str)
    fallback_bin = "65-128"  # 129+ has no pseudo data (H=128 cap)

    per_series = null_stats["per_series"]
    per_global = null_stats["global"]

    # --- A / B / E: simple scalar per-(id,bin) lookups via merge ---
    stat_rows = []
    for b, s in per_series.items():
        tmp = pd.DataFrame({"id": s["mean"].index, "t_bin": b, "mean": s["mean"].values,
                             "std": s["std"].values, "logit_mean": s["logit_mean"].values})
        stat_rows.append(tmp)
    stats_df = pd.concat(stat_rows, ignore_index=True)

    d["_lookup_bin"] = d["t_bin"].where(d["t_bin"].isin(per_series.keys()), fallback_bin)
    d = d.merge(stats_df, left_on=["id", "_lookup_bin"], right_on=["id", "t_bin"], how="left", suffixes=("", "_stat"))

    logit_scores = _clipped_logit(d["s1_score"].values)
    d["cal_A_meandiff"] = d["s1_score"] - d["mean"]
    d["cal_B_zscore"] = (d["s1_score"] - d["mean"]) / (d["std"] + EPS)
    d["cal_E_logitdiff"] = logit_scores - d["logit_mean"]

    # --- C / D / GLOBAL: per-(id,bin) ECDF, vectorized per group ---
    cand_c = np.full(len(d), np.nan)
    cand_global = np.full(len(d), np.nan)
    d["_row_pos"] = np.arange(len(d))
    for (sid, b), grp in d.groupby(["id", "_lookup_bin"], observed=True):
        stats_b = per_series.get(b, per_series[fallback_bin])
        sorted_arr = stats_b["sorted"].get(sid)
        pos = grp["_row_pos"].values
        if sorted_arr is not None and len(sorted_arr) > 0:
            n = len(sorted_arr)
            ranks = np.searchsorted(sorted_arr, grp["s1_score"].values, side="right")
            cand_c[pos] = np.clip(ranks / (n + 1), 1.0 / (n + 1), n / (n + 1))
        g_sorted = per_global.get(b, per_global[fallback_bin])
        ng = len(g_sorted)
        g_ranks = np.searchsorted(g_sorted, grp["s1_score"].values, side="right")
        cand_global[pos] = np.clip(g_ranks / (ng + 1), 1.0 / (ng + 1), ng / (ng + 1))

    d["cal_C_percentile"] = cand_c
    d["cal_D_normalscore"] = norm.ppf(np.clip(cand_c, 1e-6, 1 - 1e-6))
    d["cal_GLOBAL_percentile"] = cand_global

    d = d.set_index(["id", "time"])
    return d


def main():
    traj = pd.read_parquet("artifacts/pseudo_null_trajectories.parquet")
    print("building per-series, per-t-bin null statistics...")
    null_stats = build_null_stats(traj)

    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet").copy()
    abs_time = base.index.get_level_values("time")
    min_time = abs_time.to_series(index=base.index).groupby(level="id").transform("min")
    base["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    real_df = base[["s1_score", "rel_t"]]

    print("applying calibration candidates to all real val rows...")
    calibrated = apply_calibration(real_df, null_stats)
    cal_cols = ["cal_A_meandiff", "cal_B_zscore", "cal_C_percentile", "cal_D_normalscore",
                "cal_E_logitdiff", "cal_GLOBAL_percentile"]
    check_feature_matrix(calibrated[cal_cols].dropna(), name="calibrated_scores")

    current_best, target, s1_ens, s2 = load_current_best()
    common = calibrated.index.intersection(current_best.index)
    calibrated = calibrated.loc[common]
    current_best_c = current_best.loc[common]
    target_c = target.loc[common]

    print("\n" + "=" * 100)
    print("PAIRWISE GATE (baseline = current-best 0.6260)")
    print("=" * 100)
    survivors = []
    for col in cal_cols:
        cand = calibrated[col]
        valid = cand.notna()
        if valid.sum() < 1000:
            print(f"  {col}: too few valid rows ({valid.sum()}), skipping")
            continue
        cand_f, cb_f, tgt_f = cand[valid], current_best_c[valid], target_c[valid]
        # normalize candidate to roughly [0,1]-ish scale for blending (min-max via rank)
        cand_norm = cand_f.rank(pct=True)

        pv005 = pairwise_incremental_value(cb_f, (1 - 0.05) * cb_f + 0.05 * cand_norm, tgt_f)
        ce = corrective_efficiency(pv005)
        coin_flip = abs(ce - 0.5) < 0.03
        print(f"  {col:25s} alpha=0.05: fix={pv005['pair_fix_rate']:.5f}  break={pv005['pair_break_rate']:.5f}  "
              f"net={pv005['pair_net_gain']:+.5f}  corrective_eff={ce:.4f}  {'COIN-FLIP' if coin_flip else 'ASYMMETRIC'}")
        if not coin_flip:
            survivors.append(col)

    print(f"\nsurvivors (asymmetric pairwise behavior, worth a full blend search): {survivors}")

    if not survivors:
        print("\nALL CANDIDATES SHOW COIN-FLIP PAIRWISE BEHAVIOR -- closing per the stated rule "
              "without further blend search.")
        return

    print("\n" + "=" * 100)
    print("FULL BLEND SEARCH + METRICS (survivors only)")
    print("=" * 100)
    for col in survivors:
        cand = calibrated[col]
        valid = cand.notna()
        cand_norm = cand[valid].rank(pct=True)
        cb_f, tgt_f = current_best_c[valid], target_c[valid]

        standalone = ts_auc(pd.DataFrame({"score": cand_norm, "target": tgt_f}), "score")
        best_alpha, best_auc = 0.0, ts_auc(pd.DataFrame({"score": cb_f, "target": tgt_f}), "score")
        for alpha in np.arange(0.0, 0.51, 0.05):
            blend = (1 - alpha) * cb_f + alpha * cand_norm
            auc = ts_auc(pd.DataFrame({"score": blend, "target": tgt_f}), "score")
            if auc > best_auc:
                best_alpha, best_auc = alpha, auc
        delta = best_auc - 0.6260
        print(f"\n--- {col} ---")
        print(f"  standalone TS-AUC: {standalone:.4f}")
        print(f"  best blend: alpha={best_alpha:.2f}  TS-AUC={best_auc:.4f}  delta={delta:+.4f}")

        for alpha in PAIRWISE_BLEND_ALPHAS:
            blended = (1 - alpha) * cb_f + alpha * cand_norm
            pv = pairwise_incremental_value(cb_f, blended, tgt_f)
            print(f"    alpha={alpha:.2f}: fix={pv['pair_fix_rate']:.5f}  break={pv['pair_break_rate']:.5f}  "
                  f"net={pv['pair_net_gain']:+.5f}  corrective_eff={corrective_efficiency(pv):.4f}")

        if delta <= 0.001:
            print("  KILL RULE: delta<=+0.001")
        elif delta < 0.003:
            print("  RETAIN (cheap/stable candidate): +0.001 to +0.003")
        elif delta < 0.005:
            print("  MEANINGFUL RESULT: +0.003 to +0.005")
        else:
            print("  MAJOR RESULT: >=+0.005")


if __name__ == "__main__":
    main()

"""Phase 1 PRIMARY VALIDITY QUESTION: does pseudo-null false-alarm
propensity (estimated purely from guaranteed-clean history, never
touching real online data) predict actual real pre-break/no-break
false-alarm behavior for the SAME series? This is the gate: if weak
(~0.0-0.1), kill before building any calibration. If ~0.2+, continue.
If ~0.4+, very promising.

Run: python -m pseudo_null.validity_test
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.error_diagnostics import ranking_errors  # noqa: E402

DATA = "Data"


def pseudo_null_summary(traj: pd.DataFrame) -> pd.DataFrame:
    """Per-series summary stats pooling ALL pseudo-runs (all cuts x all t)."""
    g = traj.groupby("id")["pseudo_score"]
    summary = pd.DataFrame({
        "pn_mean": g.mean(),
        "pn_median": g.median(),
        "pn_std": g.std(),
        "pn_q75": g.quantile(0.75),
        "pn_q90": g.quantile(0.90),
        "pn_q95": g.quantile(0.95),
        "pn_frac_gt_25": g.apply(lambda x: (x > 0.25).mean()),
        "pn_frac_gt_50": g.apply(lambda x: (x > 0.5).mean()),
        "pn_n": g.size(),
    })
    return summary


def real_pre_break_summary(base: pd.DataFrame, y_index: pd.DataFrame) -> pd.DataFrame:
    """Real pre-break (break series) / whole-online (no-break series)
    behavior of the SAME frozen S1 model, using its genuinely OOF val
    predictions -- s1_score, rel_t already present in the frozen
    baseline artifact."""
    d = base.reset_index()
    d = d.merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    is_pre = (d["tau_index"] == -1) | (d["rel_t"] < d["tau_index"])
    pre = d[is_pre].copy()

    # false-positive ranking burden: for these (all target=0-by-construction)
    # rows, how often do they outrank a true positive at the same rel_t --
    # exactly ranking_errors()'s e_minus, reusing the established convention.
    scored = d[["id", "time", "rel_t"]].copy()
    scored["score"] = d["s1_score"].values
    scored["target"] = d["target"].values
    scored = scored.set_index(["id", "time"])
    scored["rank_error"] = ranking_errors(scored, "score")
    pre_rank_err = scored.loc[pre.set_index(["id", "time"]).index, "rank_error"]

    g = pre.groupby("id")["s1_score"]
    summary = pd.DataFrame({
        "real_mean": g.mean(),
        "real_median": g.median(),
        "real_q90": g.quantile(0.90),
        "real_n": g.size(),
    })
    summary["real_fp_rank_burden"] = pre_rank_err.groupby(level="id").mean()
    return summary


def main():
    traj = pd.read_parquet("artifacts/pseudo_null_trajectories.parquet")
    print(f"loaded {len(traj)} pseudo-run rows, {traj['id'].nunique()} series, "
          f"{traj['cut'].nunique()} cuts/series")

    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    pn = pseudo_null_summary(traj)
    real = real_pre_break_summary(base, y_index)
    df = pn.join(real, how="inner")
    print(f"{len(df)} series with both pseudo-null and real pre-break summaries")

    print("\n" + "=" * 100)
    print("PRIMARY VALIDITY QUESTION: does pseudo-null propensity predict real pre-break behavior?")
    print("=" * 100)
    pairs = [
        ("pn_mean", "real_mean"), ("pn_median", "real_median"), ("pn_q90", "real_q90"),
        ("pn_mean", "real_fp_rank_burden"), ("pn_q90", "real_fp_rank_burden"),
        ("pn_frac_gt_25", "real_fp_rank_burden"), ("pn_frac_gt_50", "real_fp_rank_burden"),
        ("pn_std", "real_fp_rank_burden"),
    ]
    results = {}
    for pn_col, real_col in pairs:
        rho, p_s = spearmanr(df[pn_col], df[real_col])
        r, p_p = pearsonr(df[pn_col], df[real_col])
        results[(pn_col, real_col)] = rho
        print(f"  {pn_col:16s} vs {real_col:20s}  Spearman rho={rho:+.4f} (p={p_s:.2e})  "
              f"Pearson r={r:+.4f} (p={p_p:.2e})")

    key_rho = results[("pn_mean", "real_fp_rank_burden")]
    print(f"\n>>> KEY GATE METRIC: corr(pn_mean, real_fp_rank_burden) = {key_rho:+.4f} <<<")
    if abs(key_rho) < 0.1:
        verdict = "WEAK (~0.0-0.1) -- likely KILL"
    elif abs(key_rho) < 0.2:
        verdict = "borderline (0.1-0.2)"
    elif abs(key_rho) < 0.4:
        verdict = "MODERATE (~0.2+) -- continue"
    else:
        verdict = "STRONG (~0.4+) -- very promising"
    print(f">>> verdict: {verdict} <<<")

    print("\n" + "=" * 100)
    print("DECILE TABLE: series binned by pn_mean decile")
    print("=" * 100)
    df["pn_mean_decile"] = pd.qcut(df["pn_mean"], 10, labels=False, duplicates="drop")
    decile_table = df.groupby("pn_mean_decile")[["pn_mean", "real_mean", "real_q90", "real_fp_rank_burden"]].mean()
    print(decile_table.to_string())

    print("\n" + "=" * 100)
    print("CONTEXT-LENGTH ANALYSIS")
    print("=" * 100)
    print("\n-- pseudo-null score vs cut index k (proxy for pseudo-history length: k=0 longest history) --")
    by_cut = traj.groupby("cut")["pseudo_score"].agg(["mean", "median", "std", "count"])
    print(by_cut.to_string())

    print("\n-- pseudo-null score vs relative pseudo-time t (within-run) --")
    t_bins = [0, 8, 16, 32, 64, 128]
    t_labels = ["0-8", "8-16", "16-32", "32-64", "64-128"]
    traj["t_bin"] = pd.cut(traj["t"], bins=t_bins, labels=t_labels, include_lowest=True)
    by_t = traj.groupby("t_bin", observed=True)["pseudo_score"].agg(["mean", "median", "std", "count"])
    print(by_t.to_string())

    print("\n-- regression of pn_mean on log(pseudo-history length) proxy (cut k) --")
    from scipy.stats import linregress
    cut_means = traj.groupby(["id", "cut"])["pseudo_score"].mean().reset_index()
    slope, intercept, r_value, p_value, std_err = linregress(cut_means["cut"], cut_means["pseudo_score"])
    print(f"  slope={slope:+.5f}  r={r_value:+.4f}  p={p_value:.2e}  "
          f"(cut k=0 is longest pseudo-history, k=3 is shortest)")

    df.to_parquet("artifacts/pseudo_null_detector_stats.parquet")
    print(f"\nsaved per-series pseudo-null summary -> artifacts/pseudo_null_detector_stats.parquet")


if __name__ == "__main__":
    main()

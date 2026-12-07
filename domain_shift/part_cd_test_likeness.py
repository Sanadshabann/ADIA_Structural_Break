"""Part C/D (lean, given Part A's decisive low domain AUC): does model
ordering / performance change materially across test-likeness for
validation series? Uses the D_combined+xgboost OOF domain-classifier
probabilities (strongest of the 8 Part-A combinations by point estimate)
restricted to val_ids, split into test-likeness quartiles. Also computes
an importance-weighted (clipped density-ratio) TS-AUC over the full val
set for comparison against the plain TS-AUC.

Run: python -m domain_shift.part_cd_test_likeness
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.metrics import ts_auc  # noqa: E402
from raw_ar_features.baseline import load_current_best  # noqa: E402

SEED = 0
W_MIN, W_MAX = 0.25, 4.0
PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]


def weighted_ts_auc(df: pd.DataFrame, score_col: str, weight_col: str) -> float:
    """Same (n_pos*n_neg)-style aggregation as ts_auc(), but each row is
    additionally weighted -- weight of a (pos,neg) pair is w_pos*w_neg."""
    d = df.reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    num, den = 0.0, 0.0
    for _, grp in d.groupby("rel_t"):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        s = grp[score_col].values
        w = grp[weight_col].values
        pos, neg = y == 1, y == 0
        s_pos, s_neg = s[pos], s[neg]
        w_pos, w_neg = w[pos], w[neg]
        cmp = (s_pos[:, None] > s_neg[None, :]).astype(float) + 0.5 * (s_pos[:, None] == s_neg[None, :])
        wm = w_pos[:, None] * w_neg[None, :]
        num += np.sum(cmp * wm)
        den += np.sum(wm)
    return num / den if den > 0 else float("nan")


def main():
    adv = pd.read_parquet("artifacts/adversarial_validation.parquet")
    p_col = "p_domain1_D_combined_xgboost"
    if p_col not in adv.columns:
        p_col = "p_domain1_C_spectral_logistic"  # fallback to best point-estimate rep
    print(f"using test-likeness column: {p_col}")

    current_best, target, s1_ens, s2 = load_current_best()
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    val_ids = current_best.index.get_level_values("id").unique()

    p_testlike = adv.loc[val_ids.intersection(adv.index), p_col]
    print(f"{len(p_testlike)} val series with test-likeness scores  "
          f"(range [{p_testlike.min():.3f}, {p_testlike.max():.3f}], mean={p_testlike.mean():.3f})")

    components = {
        "old_XGB_S1_alone": base["s1_score"],
        "S2_alone": base["s2_score"],
        "current_0.6260_ensemble": current_best,
    }

    print("\n" + "=" * 100)
    print("PART C: TS-AUC BY TEST-LIKENESS SUBSET")
    print("=" * 100)
    quartiles = pd.qcut(p_testlike, 4, labels=["Q1_least_testlike", "Q2", "Q3", "Q4_most_testlike"])
    subsets = {
        "all_validation": val_ids,
        "most_testlike_50pct": p_testlike[p_testlike >= p_testlike.median()].index,
        "most_testlike_25pct": p_testlike[quartiles == "Q4_most_testlike"].index,
        "least_testlike_25pct": p_testlike[quartiles == "Q1_least_testlike"].index,
    }
    ranking_by_subset = {}
    for subset_name, ids in subsets.items():
        print(f"\n-- {subset_name} (n={len(ids)}) --")
        aucs = {}
        for comp_name, score in components.items():
            mask = score.index.get_level_values("id").isin(ids)
            sub_df = pd.DataFrame({"score": score[mask], "target": target[mask]})
            auc = ts_auc(sub_df, "score")
            aucs[comp_name] = auc
            print(f"    {comp_name:28s} TS-AUC={auc:.4f}")
        ranking_by_subset[subset_name] = sorted(aucs, key=aucs.get, reverse=True)

    print("\nmodel ranking by subset (best to worst):")
    for subset_name, ranking in ranking_by_subset.items():
        print(f"  {subset_name:24s}: {ranking}")
    orderings = set(tuple(r) for r in ranking_by_subset.values())
    print(f"\nordering stable across all subsets? {'YES' if len(orderings) == 1 else 'NO -- ' + str(len(orderings)) + ' distinct orderings'}")

    print("\n" + "=" * 100)
    print("PART D: IMPORTANCE-WEIGHTED TS-AUC (clipped density-ratio weights)")
    print("=" * 100)
    p_clipped = np.clip(p_testlike, 0.01, 0.99)
    raw_w = p_clipped / (1 - p_clipped)
    w = np.clip(raw_w / raw_w.mean(), W_MIN, W_MAX)  # stabilized + clipped
    weight_series = pd.Series(w.values, index=p_testlike.index, name="importance_weight")
    print(f"weight stats: mean={weight_series.mean():.3f}  min={weight_series.min():.3f}  "
          f"max={weight_series.max():.3f}  frac_clipped={((w<=W_MIN)|(w>=W_MAX)).mean():.3f}")

    for comp_name, score in components.items():
        d = pd.DataFrame({"score": score, "target": target}).join(
            weight_series.rename("weight"), how="inner")
        plain = ts_auc(d[["score", "target"]], "score")
        weighted = weighted_ts_auc(d, "score", "weight")
        print(f"  {comp_name:28s} plain TS-AUC={plain:.4f}  importance-weighted TS-AUC={weighted:.4f}  "
              f"delta={weighted-plain:+.4f}")

    # NOTE: this is a series-level SUBSAMPLE stability check (random ~63%
    # subsamples of unique series, no replacement-duplication), not a
    # textbook bootstrap -- true with-replacement resampling would need to
    # physically duplicate rows for repeated draws, which is unnecessary
    # extra cost for a diagnosis-only check. It still directly measures
    # what matters here: how much do these AUC numbers move across
    # different random subsets of validation series.
    print("\n-- series-level subsample stability check (200 resamples, ~63% subsample each) "
          "for the current-best ensemble --")
    d = pd.DataFrame({"score": current_best, "target": target}).join(weight_series.rename("weight"), how="inner")
    ids_arr = d.index.get_level_values("id").unique().values
    rng = np.random.default_rng(SEED)
    plain_boot, weighted_boot = [], []
    for _ in range(200):
        sample_ids = rng.choice(ids_arr, size=len(ids_arr), replace=True)
        sub = d.loc[d.index.get_level_values("id").isin(set(sample_ids))]
        try:
            plain_boot.append(ts_auc(sub[["score", "target"]], "score"))
            weighted_boot.append(weighted_ts_auc(sub, "score", "weight"))
        except Exception:
            continue
    print(f"  plain TS-AUC across subsamples: mean={np.mean(plain_boot):.4f}  "
          f"95% range=[{np.percentile(plain_boot,2.5):.4f}, {np.percentile(plain_boot,97.5):.4f}]")
    print(f"  weighted TS-AUC across subsamples: mean={np.mean(weighted_boot):.4f}  "
          f"95% range=[{np.percentile(weighted_boot,2.5):.4f}, {np.percentile(weighted_boot,97.5):.4f}]")


if __name__ == "__main__":
    main()

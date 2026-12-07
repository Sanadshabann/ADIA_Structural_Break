"""Research Stage 1 analysis: correlations, category comparisons, top-
percentile overlap, runway split, poor-case categorization, and a rank-
aggregate/PCA summary. Reads artifacts/intrinsic_detectability_matrix.parquet
(built by build_matrix.py). DIAGNOSTIC ONLY -- see that module's docstring.

Run: python -m intrinsic_detectability.analysis
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPR_NAMES = ["raw_standardized", "ar_residual", "ar_ewma_z", "pit_z", "pit_u"]
MARGINAL_STATS = ["mean_diff_std", "log_var_ratio", "skew_diff", "kurtosis_diff", "ks_stat_norm",
                  "cvm_stat_norm", "wasserstein_norm", "energy_dist_norm", "hist_js",
                  "tail_prob_diff_2sigma", "tail_prob_diff_3sigma"]
DEPENDENCE_STATS = [f"acf_diff_z_lag{lag}" for lag in (1, 2, 3, 5, 10, 20)] + \
    [f"acf_sq_diff_z_lag{lag}" for lag in (1, 2, 3, 5)] + \
    [f"acf_abs_diff_z_lag{lag}" for lag in (1, 2, 3, 5)] + \
    ["ar_coef_diff_l2", "ljung_box_diff"]
SPECTRAL_STATS = ["spectral_js", "spectral_entropy_diff", "perm_entropy_diff", "ordinal_pattern_js"]


def load_matrix():
    m = pd.read_parquet("artifacts/intrinsic_detectability_matrix.parquet")
    return m


def all_stat_cols(matrix, families=None):
    families = families or (MARGINAL_STATS + DEPENDENCE_STATS + SPECTRAL_STATS)
    cols = []
    for r in REPR_NAMES:
        for s in families:
            c = f"{r}__{s}"
            if c in matrix.columns:
                cols.append(c)
    return cols


def section1_correlations(matrix, top_n=25):
    print("\n" + "=" * 100)
    print("1. WHICH OFFLINE DISTANCES CORRELATE MOST STRONGLY WITH BASELINE RANKING ERROR?")
    print("=" * 100)
    cols = all_stat_cols(matrix)
    corrs = {}
    for c in cols:
        vals = matrix[c]
        mask = vals.notna() & matrix["err_baseline"].notna()
        if mask.sum() < 30:
            continue
        rho, p = spearmanr(vals[mask].abs(), matrix.loc[mask, "err_baseline"])
        corrs[c] = rho
    corr_series = pd.Series(corrs).sort_values(key=np.abs, ascending=False)
    print(f"(Spearman corr of |stat| vs err_baseline, n={len(corr_series)} stats with enough non-NaN data)")
    print(corr_series.head(top_n).to_string())
    return corr_series


def section2_category_distributions(matrix):
    print("\n" + "=" * 100)
    print("2. DISTRIBUTION COMPARISON: easy / both_bad / s2_rescues / s1_rescues")
    print("=" * 100)
    print(matrix["category"].value_counts())
    key_stats = ["pit_z__ks_stat_norm", "pit_u__hist_js", "pit_z__acf_diff_z_lag1",
                 "ar_ewma_z__ljung_box_diff", "pit_z__wasserstein_norm", "post_break_len"]
    key_stats = [c for c in key_stats if c in matrix.columns]
    for cat in ["easy", "both_bad", "s2_rescues", "s1_rescues"]:
        sub = matrix[matrix["category"] == cat]
        if len(sub) == 0:
            continue
        print(f"\n-- {cat} (n={len(sub)}) --")
        print(sub[key_stats].abs().median().to_string())


def section3_top_percentile_overlap(matrix):
    print("\n" + "=" * 100)
    print("3. WHAT FRACTION OF both_bad CASES LIE IN THE TOP 25%/10%/5% OF DETECTABILITY "
          "(AT LEAST ONE MAJOR FAMILY)?")
    print("=" * 100)
    # IMPORTANT METHODOLOGY NOTE: an earlier version of this aggregation
    # took the MAX percentile-rank across every individual stat column
    # within a family (~55-80 columns per family). That is a severe
    # multiple-comparisons problem: with that many roughly-independent
    # draws, the max is pushed near 1.0 for almost EVERY series regardless
    # of category (verified directly: "easy" series showed the same
    # ~0.97 mean "detectability" as "both_bad" under that scheme -- a
    # pure statistical artifact, not signal). Fixed by using the MEAN
    # percentile-rank within each family (robust to any single column
    # spiking by chance) for the family score, and reserving the "at
    # least one" max only for combining the 3 families themselves (a
    # much smaller, defensible multiple-comparisons scope).
    fam_scores = {}
    fam_percentile_cols = {}
    for fam_name, stats in [("marginal", MARGINAL_STATS), ("dependence", DEPENDENCE_STATS), ("spectral", SPECTRAL_STATS)]:
        cols = all_stat_cols(matrix, stats)
        pct_df = pd.concat({c: matrix[c].abs().rank(pct=True) for c in cols}, axis=1)
        fam_scores[fam_name] = pct_df.mean(axis=1)
        fam_percentile_cols[fam_name] = pct_df
    fam_df = pd.DataFrame(fam_scores)
    extra = pd.DataFrame({
        "overall_detect_score": fam_df.max(axis=1),
        "marginal_detect_pct": fam_df["marginal"],
        "dependence_detect_pct": fam_df["dependence"],
        "spectral_detect_pct": fam_df["spectral"],
    })
    matrix = pd.concat([matrix, extra], axis=1)

    both_bad = matrix[matrix["category"] == "both_bad"]
    print(f"both_bad n={len(both_bad)}")
    for thresh, label in [(0.75, "top 25%"), (0.90, "top 10%"), (0.95, "top 5%")]:
        frac = (both_bad["overall_detect_score"] >= thresh).mean()
        print(f"  fraction of both_bad in {label} detectability (>= {thresh} percentile, any family): {frac:.3f}"
              f"  ({int((both_bad['overall_detect_score'] >= thresh).sum())}/{len(both_bad)})")
    return matrix


def section4_runway_split(matrix):
    print("\n" + "=" * 100)
    print("4. SHORT vs LONG POST-BREAK RUNWAY")
    print("=" * 100)
    median_len = matrix["post_break_len"].median()
    print(f"median post_break_len = {median_len:.0f}")
    for label, sub in [("short runway", matrix[matrix["post_break_len"] <= median_len]),
                        ("long runway", matrix[matrix["post_break_len"] > median_len])]:
        print(f"\n-- {label} (n={len(sub)}) --")
        print(f"  category distribution: {dict(sub['category'].value_counts())}")
        print(f"  mean overall_detect_score: {sub['overall_detect_score'].mean():.3f}")
        print(f"  mean err_baseline: {sub['err_baseline'].mean():.3f}")
        both_bad_sub = sub[sub["category"] == "both_bad"]
        if len(both_bad_sub):
            print(f"  both_bad fraction in top-25% detectability: "
                  f"{(both_bad_sub['overall_detect_score'] >= 0.75).mean():.3f} (n={len(both_bad_sub)})")


def section5_poor_case_categorization(matrix):
    print("\n" + "=" * 100)
    print("5. WHAT KIND OF SIGNAL DO POOR (both_bad) CASES HAVE?")
    print("=" * 100)
    poor = matrix[matrix["category"] == "both_bad"].copy()
    LOW, HIGH = 0.5, 0.75

    def classify(row):
        m, d, s = row["marginal_detect_pct"], row["dependence_detect_pct"], row["spectral_detect_pct"]
        if m < LOW and d < LOW and s < LOW:
            return "intrinsically_low_signal"
        if d >= HIGH and m < LOW:
            return "dependence_only_missed"
        if m >= HIGH and d < LOW:
            return "marginal_only_missed"
        if m >= HIGH and d >= HIGH:
            return "strong_signal_both_families_missed"
        return "moderate_mixed_signal"

    poor["poor_case_type"] = poor.apply(classify, axis=1)
    print(poor["poor_case_type"].value_counts())
    print(f"\n(thresholds: LOW<{LOW} percentile, HIGH>={HIGH} percentile within each family, both_bad n={len(poor)})")
    return poor


def section6_pca(matrix):
    print("\n" + "=" * 100)
    print("6. DETECTABILITY PCA / RANK-AGGREGATE (visualization/analysis only)")
    print("=" * 100)
    cols = ["marginal_detect_pct", "dependence_detect_pct", "spectral_detect_pct"]
    X = matrix[cols].fillna(0.5).values
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X - X.mean(axis=0))
    matrix["pca1"], matrix["pca2"] = pcs[:, 0], pcs[:, 1]
    print(f"explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"component loadings (marginal, dependence, spectral):")
    print(f"  PC1: {pca.components_[0]}")
    print(f"  PC2: {pca.components_[1]}")
    print("\nmean PCA coords by category:")
    print(matrix.groupby("category")[["pca1", "pca2", "overall_detect_score"]].mean())
    return matrix


def main():
    matrix = load_matrix()
    print(f"loaded matrix: {matrix.shape}")

    corr_series = section1_correlations(matrix)
    section2_category_distributions(matrix)
    matrix = section3_top_percentile_overlap(matrix)
    section4_runway_split(matrix)
    poor = section5_poor_case_categorization(matrix)
    matrix = section6_pca(matrix)

    matrix.to_parquet("artifacts/intrinsic_detectability_matrix_scored.parquet")
    corr_series.to_frame("spearman_abs_corr").to_parquet("artifacts/intrinsic_detectability_correlations.parquet")
    print("\nsaved scored matrix -> artifacts/intrinsic_detectability_matrix_scored.parquet")

    # --- final headline numbers for the report ---
    print("\n" + "=" * 100)
    print("HEADLINE NUMBERS")
    print("=" * 100)
    both_bad = matrix[matrix["category"] == "both_bad"]
    print(f"both_bad series: {len(both_bad)} / {len(matrix)} total break series in val set")
    print(f"  median overall_detect_score (percentile, 0.5=typical): {both_bad['overall_detect_score'].median():.3f}")
    print(f"  fraction with overall_detect_score < 0.5 (below-median signal even with hindsight): "
          f"{(both_bad['overall_detect_score'] < 0.5).mean():.3f}")
    print(f"  fraction with overall_detect_score >= 0.75 (top-quartile signal, yet baseline fails): "
          f"{(both_bad['overall_detect_score'] >= 0.75).mean():.3f}")
    easy = matrix[matrix["category"] == "easy"]
    print(f"\neasy series: {len(easy)}, median overall_detect_score: {easy['overall_detect_score'].median():.3f}")
    print(f"(if both_bad's median detectability is well below easy's, failures are mostly low-signal; "
          f"if comparable, representation is the bottleneck, not signal strength)")


if __name__ == "__main__":
    main()

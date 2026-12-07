"""Selector-validity check (per external review, step 2 of the
preprocessing-selection kill-switch sequence -- run only if
preprocessing_headroom.py shows meaningful oracle headroom).

For each val series, splits its historical segment into H_fit/H_holdout,
fits each candidate T_j on H_fit only, transforms H_holdout, and computes
a label-free non-whiteness diagnostic J_j = CvM(uniform PIT) + sum of
squared ACF(z), ACF(z^2), ACF(|z|) at a few lags -- lower J means the
held-out history looks more like the T_j null model predicts.

Then tests the actual hypothesis: does J_j (computed with ZERO knowledge
of the online segment or labels) predict E_j, the real downstream ranking-
error burden from preprocessing_headroom.py's OOF predictions, for the
SAME series? Uses within-series demeaning across the 4 candidates so the
test isn't just picking up "some series are harder than others" -- it
isolates whether the RELATIVE J ranking across T_j matches the RELATIVE
E ranking. If yes (positive, decently sized correlation), the label-free
selector idea is validated. If no, abandon it -- the null-model
misspecification finding is real but not exploitable this way."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream_full  # noqa: E402

DATA = "Data"
CANDIDATES = ["fixed", "ewma", "garch", "ecdf_only"]
HOLDOUT_FRAC = 0.25
ACF_LAGS = (1, 2, 3, 4, 5)


def _acf_lags(x: np.ndarray, lags=ACF_LAGS) -> np.ndarray:
    n = len(x)
    x = x - x.mean()
    var = np.sum(x**2)
    if var <= 0 or n <= max(lags):
        return np.zeros(len(lags))
    return np.array([np.sum(x[:-lag] * x[lag:]) / var for lag in lags])


def diagnostic_J(z_pit_holdout: np.ndarray) -> float:
    n = len(z_pit_holdout)
    if n < 20:
        return np.nan
    u = np.clip(norm.cdf(z_pit_holdout), 1e-6, 1 - 1e-6)
    u_sorted = np.sort(u)
    i = np.arange(1, n + 1)
    cvm = 1.0 / (12 * n) + np.sum((u_sorted - (2 * i - 1) / (2 * n)) ** 2)

    z = z_pit_holdout
    q_z = np.sum(_acf_lags(z) ** 2)
    q_z2 = np.sum(_acf_lags(z**2) ** 2)
    q_az = np.sum(_acf_lags(np.abs(z)) ** 2)
    return float(cvm + q_z + q_z2 + q_az)


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    err_df = pd.read_parquet("artifacts/preprocessing_candidate_rank_error.parquet")
    val_ids = err_df.index.values
    print(f"{len(val_ids)} val series (from preprocessing_headroom.py)")

    j_rows = {}
    n_skipped = 0
    for sid in val_ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        n_hist = len(hist)
        n_holdout = max(int(n_hist * HOLDOUT_FRAC), 30)
        if n_hist - n_holdout < 30:
            n_skipped += 1
            continue
        h_fit = hist[: n_hist - n_holdout]
        h_holdout = hist[n_hist - n_holdout:]

        row = {}
        for mode in CANDIDATES:
            fit = historical_whitening_fit(h_fit, scale_mode=mode)
            z_pit_holdout, _ = build_whitening_stream_full(h_holdout, fit)
            row[mode] = diagnostic_J(z_pit_holdout)
        j_rows[sid] = row

    print(f"skipped {n_skipped} series (insufficient history for a holdout split)")
    j_df = pd.DataFrame(j_rows).T
    j_df.index.name = "id"
    j_df = j_df.dropna()

    common_ids = j_df.index.intersection(err_df.index)
    j_df = j_df.loc[common_ids]
    e_df = err_df.loc[common_ids]
    print(f"{len(common_ids)} series with both J and E computed")

    # within-series demeaning across the 4 candidates: isolates whether the
    # RELATIVE ranking of T_j by J matches the RELATIVE ranking by E, for
    # the same series -- not just "some series are harder than others"
    j_demeaned = j_df.sub(j_df.mean(axis=1), axis=0)
    e_demeaned = e_df[CANDIDATES].sub(e_df[CANDIDATES].mean(axis=1), axis=0)

    j_pooled = j_demeaned.values.flatten()
    e_pooled = e_demeaned.values.flatten()
    corr = np.corrcoef(j_pooled, e_pooled)[0, 1]
    print(f"\npooled within-series corr(J_demeaned, E_demeaned) across all {len(CANDIDATES)} "
          f"candidates x {len(common_ids)} series = {corr:+.4f}")
    print("(positive means: candidates that look more iid on held-out history also tend to "
          "have lower future ranking error, on the SAME series -- the thing that would "
          "justify building a label-free selector)")

    # per-series check: does argmin(J) match argmin(E)?
    j_best = j_df[CANDIDATES].idxmin(axis=1)
    e_best = e_df[CANDIDATES].idxmin(axis=1)
    match_rate = (j_best == e_best).mean()
    chance_rate = 1.0 / len(CANDIDATES)
    print(f"\nargmin(J) == argmin(E) on {match_rate*100:.1f}% of series (chance = {chance_rate*100:.1f}%)")

    j_df.to_parquet("artifacts/preprocessing_candidate_J.parquet")


if __name__ == "__main__":
    main()

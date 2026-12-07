"""Ranking-error diagnosis (per external review's idea #5): since TS-AUC is
rank-based, "wrong at threshold 0.5" is nearly meaningless. Instead, for
each point compute the fraction of opposite-class points at the same
rel_t that it's mis-ranked against -- the actual AUC "inversion burden" --
then aggregate per series and correlate against the historical phenotype
table (scripts/historical_phenotype.py) to find what kind of history
predicts failure. Also reports AUC vs. break age (t - tau), a sharper
lens than AUC vs. raw t.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"


def ranking_errors(df: pd.DataFrame, score_col: str, target_col: str = "target") -> pd.Series:
    """df indexed by (id, time) with a `rel_t` column already present.
    Returns a Series of per-row ranking-error burden, same index as df."""
    errs = pd.Series(np.nan, index=df.index)
    for rel_t, grp in df.groupby("rel_t"):
        y = grp[target_col].values
        s = grp[score_col].values
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        if n_pos == 0 or n_neg == 0:
            continue

        pos_mask = y == 1
        neg_scores_sorted = np.sort(s[~pos_mask])
        pos_scores_sorted = np.sort(s[pos_mask])

        s_pos = s[pos_mask]
        le_counts = np.searchsorted(neg_scores_sorted, s_pos, side="right")
        e_plus = (n_neg - le_counts) / n_neg

        s_neg = s[~pos_mask]
        lt_counts = np.searchsorted(pos_scores_sorted, s_neg, side="left")
        e_minus = lt_counts / n_pos

        idx = grp.index
        errs.loc[idx[pos_mask]] = e_plus
        errs.loc[idx[~pos_mask]] = e_minus
    return errs


def main():
    val = pd.read_parquet("artifacts/s1_whitening_bocpd_time_val_preds.parquet")
    val = val.rename(columns={"s1_score": "score"}).reset_index()
    val["rel_t"] = val["time"] - val.groupby("id")["time"].transform("min")

    print(f"loaded {len(val)} rows, overall TS-AUC={ts_auc(val.set_index(['id','time'])[['score','target']], 'score'):.4f}")

    print("\ncomputing ranking errors...")
    val = val.set_index(["id", "time"])
    val["rank_error"] = ranking_errors(val, "score")
    val = val.reset_index()

    # --- per-series aggregate ranking-error burden ---
    per_series_err = val.groupby("id")["rank_error"].mean().rename("mean_rank_error")
    per_series_err.to_frame().to_parquet("artifacts/s1_per_series_rank_error.parquet")
    print(f"\nper-series mean ranking error: mean={per_series_err.mean():.4f}, "
          f"std={per_series_err.std():.4f}")
    print("worst 10 series (highest mean ranking error):")
    print(per_series_err.sort_values(ascending=False).head(10))

    # --- AUC vs break age (t - tau) ---
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    val = val.merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
    broke = val[val["tau_index"] != -1].copy()
    broke["break_age"] = broke["rel_t"] - broke["tau_index"]

    print("\nAUC vs break age (only points at/after the break, binned):")
    bins = [-1, 0, 5, 10, 20, 40, 80, 160, 100000]
    labels = ["0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", "160+"]
    broke["age_bin"] = pd.cut(broke["break_age"], bins=bins, labels=labels)
    for age_bin, grp in broke[broke["break_age"] >= 0].groupby("age_bin", observed=True):
        if len(grp) < 20:
            continue
        mean_err = grp["rank_error"].mean()
        print(f"  age={age_bin:>8s}  n={len(grp):6d}  mean_rank_error={mean_err:.4f}  "
              f"mean_score={grp['score'].mean():.4f}")


if __name__ == "__main__":
    main()

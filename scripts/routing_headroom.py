"""S1-vs-S2 historical routing-headroom test (per external review): can
clean historical phenotype (scripts/historical_phenotype.py) alone predict
which of the two experts (S1 XGBoost, S2 GRU) will rank a series better?
If yes, a soft blend w(h_i)*S1 + (1-w(h_i))*S2 is worth building. If no,
per-series routing is dead and the 0.66 gap is a missing-representation
problem, not a routing problem.

Also runs the "catastrophic failure overlap" quadrant analysis: among
series where S1 fails badly (mean_rank_error > 0.8), does S2 rescue them
(routing opportunity) or fail too (missing representation)?
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]
FAIL_THRESH = 0.8


def per_series_rank_error(df, score_col):
    d = df.rename(columns={score_col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d.groupby("id")["rank_error"].mean()


def main():
    vp = pd.read_parquet("artifacts/val_predictions.parquet")
    phen = pd.read_parquet("artifacts/historical_phenotype_val2000.parquet")

    err_s1 = per_series_rank_error(vp[["s1_score", "target"]], "s1_score").rename("err_s1")
    err_s2 = per_series_rank_error(vp[["s2_score", "target"]], "s2_score").rename("err_s2")

    df = pd.concat([err_s1, err_s2], axis=1).join(phen[PHENOTYPE_COLS], how="inner")
    df["delta"] = df["err_s1"] - df["err_s2"]  # >0 means S2 is better (lower error) for this series
    df["s1_beats_s2"] = (df["err_s1"] < df["err_s2"]).astype(int)
    print(f"{len(df)} series")
    print(f"err_s1: mean={df['err_s1'].mean():.4f}  err_s2: mean={df['err_s2'].mean():.4f}")
    print(f"S1 beats S2 on {df['s1_beats_s2'].mean()*100:.1f}% of series")
    print(f"corr(err_s1, err_s2) across series = {df['err_s1'].corr(df['err_s2']):.4f}")

    # --- can history predict delta / who-wins, evaluated strictly OOF? ---
    X = df[PHENOTYPE_COLS].fillna(0.0).values
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    reg = Ridge(alpha=10.0)
    delta_pred_oof = cross_val_predict(reg, X, df["delta"].values, cv=kf)
    r2 = 1 - np.sum((df["delta"].values - delta_pred_oof) ** 2) / np.sum(
        (df["delta"].values - df["delta"].values.mean()) ** 2
    )
    corr = np.corrcoef(df["delta"].values, delta_pred_oof)[0, 1]
    print(f"\nOOF regression h_i -> delta:  R^2={r2:.4f}  corr(actual,pred)={corr:.4f}")

    clf = LogisticRegression(max_iter=1000, C=1.0)
    proba_oof = cross_val_predict(clf, X, df["s1_beats_s2"].values, cv=kf, method="predict_proba")[:, 1]
    auc = roc_auc_score(df["s1_beats_s2"].values, proba_oof)
    print(f"OOF classification h_i -> 1[S1 beats S2]:  AUC={auc:.4f}  (0.5 = no signal)")

    # --- catastrophic-failure quadrant analysis ---
    print(f"\n=== quadrant analysis (S1/S2 'bad' = mean_rank_error > {FAIL_THRESH}) ===")
    s1_bad = df["err_s1"] > FAIL_THRESH
    s2_bad = df["err_s2"] > FAIL_THRESH
    quad = pd.crosstab(
        s1_bad.map({True: "S1 bad", False: "S1 good"}),
        s2_bad.map({True: "S2 bad", False: "S2 good"}),
    )
    print(quad)
    n_both_bad = int((s1_bad & s2_bad).sum())
    n_s1_bad = int(s1_bad.sum())
    print(f"\nOf {n_s1_bad} series where S1 fails badly, {n_both_bad} ({n_both_bad/max(n_s1_bad,1)*100:.1f}%) "
          f"also fail badly on S2 (missing representation, not routing).")
    print(f"{n_s1_bad - n_both_bad} ({(n_s1_bad-n_both_bad)/max(n_s1_bad,1)*100:.1f}%) are rescued by S2 "
          f"(routing opportunity).")

    if n_both_bad >= 5:
        print("\nphenotype comparison: both-bad quadrant vs rest")
        both_bad_mask = s1_bad & s2_bad
        comp = pd.DataFrame({
            "both_bad_mean": df.loc[both_bad_mask, PHENOTYPE_COLS].mean(),
            "rest_mean": df.loc[~both_bad_mask, PHENOTYPE_COLS].mean(),
        })
        comp["diff"] = comp["both_bad_mean"] - comp["rest_mean"]
        print(comp.sort_values("diff", key=abs, ascending=False).to_string())


if __name__ == "__main__":
    main()

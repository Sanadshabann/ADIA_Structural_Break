"""Stage 2 of the base-learner diversity experiment: KILL applied
(LightGBM, HistGB dropped -- corr_rank_err>0.9, delta<0.0003). Tests
whether ExtraTrees' genuinely different error pattern (corr_rank_err=
0.54 vs 0.87-0.94 for everything else, 15% unique catastrophic-failure
rescue) lifts a 3-way blend beyond the best 2-way (XGB+CatBoost-deep,
0.6239), using only the ALREADY-TRAINED predictions saved by
scripts/base_learner_diversity_test.py (no retraining, no feature
changes). Then: C blended with S2, then + retrieval calibration.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

SEED = 0
K_BEST = 40
PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]


def per_series_rank_error(df, score_col):
    d = df[[score_col, "target"]].rename(columns={score_col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d.groupby("id")["rank_error"].mean()


def main():
    preds = pd.read_parquet("artifacts/base_learner_diversity_val_preds.parquet")
    target = preds["target"]
    print(f"loaded {len(preds)} rows, columns: {list(preds.columns)}")

    print(f"\n[A] XGB alone:            {ts_auc(preds.rename(columns={'xgb':'score'})[['score','target']],'score'):.4f}")

    # --- [B] best 2-way: already found XGB+CatBoost-deep=0.6239 (alpha=0.5) ---
    best_2way = (None, None, -1.0)
    for cand in ["CatBoost", "CatBoost-deep", "ExtraTrees"]:
        for alpha in np.arange(0.0, 1.001, 0.05):
            blend = alpha * preds["xgb"] + (1 - alpha) * preds[cand]
            auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
            if auc > best_2way[2]:
                best_2way = (cand, alpha, auc)
    print(f"[B] best 2-way (XGB + one candidate): {best_2way[0]} alpha={best_2way[1]:.2f} TS-AUC={best_2way[2]:.4f}")

    # --- [C] 3-way: XGB + CatBoost-deep + ExtraTrees, small weight grid ---
    print("\n[C] 3-way grid (XGB + CatBoost-deep + ExtraTrees):")
    best_3way = (None, -1.0)
    for w_xgb in np.arange(0.2, 0.81, 0.1):
        for w_cat in np.arange(0.0, 0.81 - w_xgb, 0.1):
            w_et = 1.0 - w_xgb - w_cat
            if w_et < 0 or w_et > 0.8:
                continue
            blend = w_xgb * preds["xgb"] + w_cat * preds["CatBoost-deep"] + w_et * preds["ExtraTrees"]
            auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
            if auc > best_3way[1]:
                best_3way = ((w_xgb, w_cat, w_et), auc)
    print(f"  best weights (xgb,catdeep,et)={tuple(round(w,2) for w in best_3way[0])}  TS-AUC={best_3way[1]:.4f}")

    # also try a 4-way including plain CatBoost for completeness
    print("\n[C'] 4-way grid (XGB + CatBoost + CatBoost-deep + ExtraTrees), coarser grid:")
    best_4way = (None, -1.0)
    for w_xgb in np.arange(0.2, 0.61, 0.1):
        for w_cat in np.arange(0.0, 0.41, 0.1):
            for w_catd in np.arange(0.0, 0.61 - w_xgb - w_cat, 0.1):
                w_et = 1.0 - w_xgb - w_cat - w_catd
                if w_et < 0 or w_et > 0.6:
                    continue
                blend = (w_xgb * preds["xgb"] + w_cat * preds["CatBoost"] + w_catd * preds["CatBoost-deep"]
                          + w_et * preds["ExtraTrees"])
                auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
                if auc > best_4way[1]:
                    best_4way = ((w_xgb, w_cat, w_catd, w_et), auc)
    print(f"  best weights (xgb,cat,catdeep,et)={tuple(round(w,2) for w in best_4way[0])}  TS-AUC={best_4way[1]:.4f}")

    # pick the winner among B / C / C'
    candidates_summary = {"2-way": best_2way[2], "3-way": best_3way[1], "4-way": best_4way[1]}
    winner = max(candidates_summary, key=candidates_summary.get)
    print(f"\nwinning S1-level ensemble: {winner}  (TS-AUC={candidates_summary[winner]:.4f})")

    if winner == "2-way":
        s1_ensemble = best_2way[1] * preds["xgb"] + (1 - best_2way[1]) * preds[best_2way[0]]
    elif winner == "3-way":
        w_xgb, w_cat, w_et = best_3way[0]
        s1_ensemble = w_xgb * preds["xgb"] + w_cat * preds["CatBoost-deep"] + w_et * preds["ExtraTrees"]
    else:
        w_xgb, w_cat, w_catd, w_et = best_4way[0]
        s1_ensemble = (w_xgb * preds["xgb"] + w_cat * preds["CatBoost"] + w_catd * preds["CatBoost-deep"]
                        + w_et * preds["ExtraTrees"])

    # --- [D] blend with S2 ---
    print("\n[D] blending winning S1-ensemble with S2 (GRU)...")
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    s2 = base.loc[s1_ensemble.index, "s2_score"]
    best_d = (None, -1.0)
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = alpha * s1_ensemble + (1 - alpha) * s2
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best_d[1]:
            best_d = (alpha, auc)
    print(f"  best alpha={best_d[0]:.2f}  TS-AUC={best_d[1]:.4f}  (delta vs frozen 0.6225: {best_d[1]-0.6225:+.4f})")

    d_score = best_d[0] * s1_ensemble + (1 - best_d[0]) * s2

    # --- [E] + retrieval calibration ---
    print("\n[E] retrieval calibration on top (5-fold, phenotype embedding, k=40)...")
    phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
    err_d = per_series_rank_error(pd.DataFrame({"score_tmp": d_score, "target": target}).rename(
        columns={"score_tmp": "score"}), "score").rename("err_d")
    err_s2 = per_series_rank_error(pd.DataFrame({"score_tmp": s2, "target": target}).rename(
        columns={"score_tmp": "score"}), "score").rename("err_s2")
    delta_df = pd.concat([err_d, err_s2], axis=1).join(phen[PHENOTYPE_COLS], how="inner")
    delta_df["delta"] = delta_df["err_d"] - delta_df["err_s2"]

    ids = delta_df.index.values
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=SEED)
    fold_aucs = {"c0": [], "c_best": []}
    for ret_train_idx, ret_val_idx in gss.split(ids, groups=ids):
        ret_train_ids, ret_val_ids = ids[ret_train_idx], ids[ret_val_idx]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(delta_df.loc[ret_train_ids, PHENOTYPE_COLS].fillna(0.0))
        X_val = scaler.transform(delta_df.loc[ret_val_ids, PHENOTYPE_COLS].fillna(0.0))
        nn = NearestNeighbors(n_neighbors=K_BEST).fit(X_train)
        _, neighbor_idx = nn.kneighbors(X_val)
        train_delta = delta_df.loc[ret_train_ids, "delta"].values
        delta_pred = train_delta[neighbor_idx].mean(axis=1)
        delta_pred_c = delta_pred - delta_pred.mean()

        mask = d_score.index.get_level_values("id").isin(ret_val_ids)
        sub_d, sub_s2, sub_t = d_score[mask], s2[mask], target[mask]
        alpha_map = pd.Series(delta_pred_c, index=ret_val_ids)
        dp = sub_d.index.get_level_values("id").map(alpha_map).values

        for c, key in [(0.0, "c0"), (2.0, "c_best")]:
            alpha_i = np.clip(best_d[0] - c * dp, 0.0, 1.0)
            blend = alpha_i * sub_d + (1 - alpha_i) * sub_s2
            auc = ts_auc(pd.DataFrame({"score": blend, "target": sub_t}), "score")
            fold_aucs[key].append(auc)

    print(f"  5-fold mean: c=0.0 (no calibration): {np.mean(fold_aucs['c0']):.4f}  "
          f"c=2.0 (calibrated): {np.mean(fold_aucs['c_best']):.4f}  "
          f"lift={np.mean(fold_aucs['c_best'])-np.mean(fold_aucs['c0']):+.4f}")

    print("\n=== FULL CHAIN SUMMARY ===")
    print(f"  A. XGB alone:                     0.6211")
    print(f"  B/C. best S1-level ensemble ({winner}):  {candidates_summary[winner]:.4f}  "
          f"(delta vs A: {candidates_summary[winner]-0.6211:+.4f})")
    print(f"  D. + S2 blend:                     {best_d[1]:.4f}  (delta vs frozen 0.6225: {best_d[1]-0.6225:+.4f})")
    print(f"  E. + retrieval calibration:         ~{best_d[1] + (np.mean(fold_aucs['c_best'])-np.mean(fold_aucs['c0'])):.4f}  "
          f"(estimated, +{np.mean(fold_aucs['c_best'])-np.mean(fold_aucs['c0']):.4f} from 5-fold CV lift)")


if __name__ == "__main__":
    main()

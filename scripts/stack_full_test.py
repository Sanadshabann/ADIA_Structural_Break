"""Does the XGBoost+CatBoost 'super-S1' ensemble (+0.0015 alone) stack
with the retrieval-calibrated S1/S2 blend (+0.0029 alone)? Tests the
cumulative combination: retrain XGBoost + CatBoost on the full 39-
feature set (matching test_alt_models_full.py), blend them into a
stronger S1, then blend THAT against S2 (GRU) using both a fixed alpha
and the retrieval-calibrated per-series alpha -- do the two independent
small gains add up, or interact?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
K_BEST = 40
PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]


def per_series_rank_error(vp, score_col):
    d = vp[[score_col, "target"]].rename(columns={score_col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d.groupby("id")["rank_error"].mean()


def main():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    val_ids_std = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    all_ids = data.index.get_level_values("id").unique().values
    train_ids = np.array([i for i in all_ids if i not in set(val_ids_std)])
    val_ids = val_ids_std
    print(f"{len(train_ids)} train / {len(val_ids)} val series")

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)

    print("training XGBoost...")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    xgb_clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    xgb_score = xgb_clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]

    print("training CatBoost...")
    cat_clf = CatBoostClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, random_state=SEED, verbose=False)
    cat_clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    cat_score = cat_clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]

    val_index = data.loc[val_mask].index
    val_target = data.loc[val_mask, "target"].values

    print("\nloading GRU (S2) OOF predictions (already full-scale-trained)...")
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    s2_score = base.loc[val_index, "s2_score"].values

    df = pd.DataFrame({"xgb": xgb_score, "cat": cat_score, "s2": s2_score, "target": val_target}, index=val_index)

    print(f"\nXGBoost alone:  {ts_auc(df.rename(columns={'xgb':'score'})[['score','target']],'score'):.4f}")
    print(f"XGBoost+CatBoost (alpha=0.6): ", end="")
    df["super_s1"] = 0.6 * df["xgb"] + 0.4 * df["cat"]
    print(f"{ts_auc(df.rename(columns={'super_s1':'score'})[['score','target']],'score'):.4f}")

    print("\n=== fixed alpha: super_s1 vs S2 ===")
    best_fixed = (None, -1.0)
    for alpha in np.arange(0.0, 1.01, 0.05):
        df["score"] = alpha * df["super_s1"] + (1 - alpha) * df["s2"]
        auc = ts_auc(df[["score", "target"]], "score")
        if auc > best_fixed[1]:
            best_fixed = (alpha, auc)
    print(f"  best fixed alpha={best_fixed[0]:.2f}  TS-AUC={best_fixed[1]:.4f}")

    print("\n=== retrieval-calibrated alpha: super_s1 vs S2 ===")
    phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
    err_super = per_series_rank_error(df[["super_s1", "target"]].rename(columns={"super_s1": "score"}), "score").rename("err_super")
    err_s2 = per_series_rank_error(df[["s2", "target"]].rename(columns={"s2": "score"}), "score").rename("err_s2")
    delta_df = pd.concat([err_super, err_s2], axis=1).join(phen[PHENOTYPE_COLS], how="inner")
    delta_df["delta"] = delta_df["err_super"] - delta_df["err_s2"]

    ids = delta_df.index.values
    n_splits = 5
    aucs_by_c = {c: [] for c in (0.0, 1.0, 2.0, 4.0)}
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=SEED)
    for split_i, (ret_train_idx, ret_val_idx) in enumerate(gss.split(ids, groups=ids)):
        ret_train_ids, ret_val_ids = ids[ret_train_idx], ids[ret_val_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(delta_df.loc[ret_train_ids, PHENOTYPE_COLS].fillna(0.0))
        X_val = scaler.transform(delta_df.loc[ret_val_ids, PHENOTYPE_COLS].fillna(0.0))
        nn = NearestNeighbors(n_neighbors=K_BEST).fit(X_train)
        _, neighbor_idx = nn.kneighbors(X_val)
        train_delta = delta_df.loc[ret_train_ids, "delta"].values
        delta_pred = train_delta[neighbor_idx].mean(axis=1)
        delta_pred_c = delta_pred - delta_pred.mean()

        df_val = df.loc[df.index.get_level_values("id").isin(ret_val_ids)].copy()
        alpha_map = pd.Series(delta_pred_c, index=ret_val_ids)
        df_val["delta_pred_c"] = df_val.index.get_level_values("id").map(alpha_map)

        for c in aucs_by_c:
            alpha_i = np.clip(best_fixed[0] - c * df_val["delta_pred_c"].values, 0.0, 1.0)
            df_val["score"] = alpha_i * df_val["super_s1"] + (1 - alpha_i) * df_val["s2"]
            auc = ts_auc(df_val[["score", "target"]], "score")
            aucs_by_c[c].append(auc)
        print(f"  fold {split_i}: " + "  ".join(f"c={c}:{aucs_by_c[c][-1]:.4f}" for c in aucs_by_c))

    print("\n5-fold mean (more stable than a single 400-series subset):")
    for c, vals in aucs_by_c.items():
        print(f"  c={c:.1f}  mean_TS-AUC={np.mean(vals):.4f}  std={np.std(vals):.4f}")

    print(f"\n(for reference: original S1 alone=0.6211, S1+S2 fixed blend=0.6225, "
          f"S1+CatBoost alone=0.6226, retrieval-calibrated S1/S2=~0.618-0.628 range on 2000-series val)")


if __name__ == "__main__":
    main()

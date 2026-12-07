"""Replace the fixed-alpha weighted average between S1+BOCPD and S2-B with a
learned gate that can weight the two models differently depending on how far
into the online stream we are (rel_t). Motivated by the per-series case study
in docs/prediction_analysis.md: the two models fail in different regimes
(near-t0 blind spot vs. long-series BOCPD creep), so a context-dependent
combination should beat one global alpha.

To keep the comparison honest, alpha and the gate are both *fit* on one half
of the val split (gate_fit) and *evaluated* on the other half (gate_eval) --
neither one gets to see its own evaluation data, unlike the alpha sweep in
final_ensemble_v2.py which fit and reported on the same val set.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.final_ensemble_v2 import s1_bocpd_predictions, s2b_predictions  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
SEED = 0
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    print("Generating S1+BOCPD (XGBoost) predictions on val split...")
    s1_pred = s1_bocpd_predictions(train_ids, val_ids)

    print("Generating S2-B (CNN-encoder GRU) predictions on val split...")
    s2_pred = s2b_predictions(val_ids, X, y)

    val_target = y.loc[y.index.get_level_values("id").isin(val_ids)]
    combined = pd.concat([s1_pred, s2_pred], axis=1).join(val_target, how="inner").reset_index()
    combined["rel_t"] = combined["time"] - combined.groupby("id")["time"].transform("min")
    combined["t_norm"] = np.log1p(combined["rel_t"])
    print(f"combined shape: {combined.shape}")

    # Split val ids in half: fit alpha/gate on one half, report on the other.
    fit_idx, eval_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=1).split(val_ids, groups=val_ids)
    )
    fit_ids, eval_ids = val_ids[fit_idx], val_ids[eval_idx]
    fit_df = combined[combined["id"].isin(fit_ids)].copy()
    eval_df = combined[combined["id"].isin(eval_ids)].copy()
    print(f"gate_fit: {fit_df['id'].nunique()} series, gate_eval: {eval_df['id'].nunique()} series")

    z1_fit, z2_fit = logit(fit_df["s1_score"].values), logit(fit_df["s2_score"].values)
    z1_eval, z2_eval = logit(eval_df["s1_score"].values), logit(eval_df["s2_score"].values)
    t_fit, t_eval = fit_df["t_norm"].values, eval_df["t_norm"].values

    print("\n=== fixed alpha, fit on gate_fit half, reported on gate_eval half ===")
    best_alpha, best_fit_auc = None, -1
    for alpha in np.arange(0.0, 1.01, 0.1):
        fit_df["score"] = alpha * fit_df["s1_score"] + (1 - alpha) * fit_df["s2_score"]
        auc = ts_auc(fit_df[["id", "time", "score", "target"]], "score")
        if auc > best_fit_auc:
            best_alpha, best_fit_auc = alpha, auc
    eval_df["score"] = best_alpha * eval_df["s1_score"] + (1 - best_alpha) * eval_df["s2_score"]
    alpha_eval_auc = ts_auc(eval_df[["id", "time", "score", "target"]], "score")
    print(f"  best alpha on gate_fit: {best_alpha:.1f} (fit TS-AUC={best_fit_auc:.4f})")
    print(f"  that alpha on gate_eval: TS-AUC={alpha_eval_auc:.4f}")

    print("\n=== logistic-regression gate (time-modulated logit combination) ===")
    Xg_fit = np.column_stack([z1_fit, z2_fit, t_fit, t_fit * z1_fit, t_fit * z2_fit])
    Xg_eval = np.column_stack([z1_eval, z2_eval, t_eval, t_eval * z1_eval, t_eval * z2_eval])
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(Xg_fit, fit_df["target"].values)
    eval_df["score"] = lr.predict_proba(Xg_eval)[:, 1]
    lr_auc = ts_auc(eval_df[["id", "time", "score", "target"]], "score")
    print(f"  coef (z1, z2, t, t*z1, t*z2): {np.round(lr.coef_[0], 4)}  intercept={lr.intercept_[0]:.4f}")
    print(f"  TS-AUC on gate_eval: {lr_auc:.4f}")

    print("\n=== small MLP gate (nonlinear, same inputs) ===")
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=1000, random_state=0, early_stopping=True)
    mlp.fit(Xg_fit, fit_df["target"].values)
    eval_df["score"] = mlp.predict_proba(Xg_eval)[:, 1]
    mlp_auc = ts_auc(eval_df[["id", "time", "score", "target"]], "score")
    print(f"  TS-AUC on gate_eval: {mlp_auc:.4f}")

    print("\n=== summary (all on the same gate_eval half) ===")
    s1_only = eval_df[["id", "time", "target"]].assign(score=eval_df["s1_score"].values)
    s2_only = eval_df[["id", "time", "target"]].assign(score=eval_df["s2_score"].values)
    print(f"  S1+BOCPD alone:        {ts_auc(s1_only, 'score'):.4f}")
    print(f"  S2-B alone:            {ts_auc(s2_only, 'score'):.4f}")
    print(f"  fixed alpha={best_alpha:.1f}:         {alpha_eval_auc:.4f}")
    print(f"  logistic gate:         {lr_auc:.4f}")
    print(f"  MLP gate:              {mlp_auc:.4f}")


if __name__ == "__main__":
    main()

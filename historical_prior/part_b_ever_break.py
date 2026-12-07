"""Part B: can history-only representations predict EVER-BREAK at all
(ignoring tau entirely)? The cheapest, fastest kill-switch in this
stage: if OOF AUC is ~0.50-0.53 across representations, that's strong
evidence against a useful process-family prior, and Parts C-G (which
all depend on history containing label information) should not be built.

Strict OOF throughout: 5-fold StratifiedKFold (one row per series, so no
group leakage risk beyond the standard fold split itself); every
prediction comes from a fold that never saw that series' label.

Run: python -m historical_prior.part_b_ever_break
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = "Data"
SEED = 0
N_FOLDS = 5

PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]
A_EXTRA_COLS = [f"ar_coef_{i}" for i in range(8)] + [
    "innovation_scale", "mad", "q10", "q25", "q75", "q90",
    "freq_low_energy", "freq_mid_energy", "freq_high_energy", "dominant_freq", "dominant_freq_power",
]
B_COLS = [c for c in [
    "wb_acf_lag1", "wb_absacf_lag1", "wb_sqacf_lag1", "wb_acf_lag2", "wb_absacf_lag2", "wb_sqacf_lag2",
    "wb_acf_lag3", "wb_absacf_lag3", "wb_sqacf_lag3", "wb_acf_lag5", "wb_absacf_lag5", "wb_sqacf_lag5",
    "wb_scale_persistence", "wb_scale_q10", "wb_scale_q75", "wb_scale_q90", "wb_scale_iqr",
    "pit_hist_chi2", "pit_tail_rate_low", "pit_tail_rate_high",
]]


def oof_auc(X: np.ndarray, y: np.ndarray, model_name: str) -> dict:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    if model_name == "logistic":
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        model = LogisticRegression(max_iter=1000, C=1.0)
        proba = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]
    elif model_name == "xgboost":
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                   subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                                   tree_method="hist", eval_metric="logloss")
        proba = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]
    elif model_name == "knn":
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        model = KNeighborsClassifier(n_neighbors=25)
        proba = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]
    else:
        raise ValueError(model_name)

    overall_auc = roc_auc_score(y, proba)
    ap = average_precision_score(y, proba)

    fold_aucs = []
    for _, test_idx in skf.split(X, y):
        fold_aucs.append(roc_auc_score(y[test_idx], proba[test_idx]))

    return {"auc": overall_auc, "ap": ap, "fold_aucs": fold_aucs, "fold_std": np.std(fold_aucs), "proba": proba}


def main():
    phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
    extra = pd.read_parquet("artifacts/historical_prior_representations.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    df = phen.join(extra, how="inner").join(y_index[["tau_index"]], how="inner")
    df["ever_break"] = (df["tau_index"] != -1).astype(int)
    y = df["ever_break"].values
    print(f"{len(df)} series, ever_break rate={y.mean():.4f}")

    representations = {
        "A_phenotype_only": PHENOTYPE_COLS,
        "A_full": PHENOTYPE_COLS + A_EXTRA_COLS,
        "B_whitened": B_COLS,
        "A+B_combined": PHENOTYPE_COLS + A_EXTRA_COLS + B_COLS,
    }

    print("\n" + "=" * 100)
    print("CONTROLS")
    print("=" * 100)
    ctrl_len = oof_auc(df[["hist_length"]].fillna(0.0).values, y, "logistic")
    print(f"  history-length-only (logistic): AUC={ctrl_len['auc']:.4f}  fold_std={ctrl_len['fold_std']:.4f}")
    print(f"  global base rate (no model): AUC=0.5000 (by definition)")

    print("\n" + "=" * 100)
    print("PART B: EVER-BREAK PREDICTION, STRICT 5-FOLD OOF")
    print("=" * 100)
    all_results = {}
    for rep_name, cols in representations.items():
        X = df[cols].fillna(0.0).values
        print(f"\n--- representation: {rep_name} ({len(cols)} features) ---")
        for model_name in ["logistic", "xgboost", "knn"]:
            res = oof_auc(X, y, model_name)
            all_results[(rep_name, model_name)] = res
            print(f"  {model_name:10s}  OOF AUC={res['auc']:.4f}  AP={res['ap']:.4f}  "
                  f"fold_AUCs={[f'{a:.3f}' for a in res['fold_aucs']]}  fold_std={res['fold_std']:.4f}")

    best_key = max(all_results, key=lambda k: all_results[k]["auc"])
    best_auc = all_results[best_key]["auc"]
    print(f"\n>>> BEST: {best_key} with OOF AUC={best_auc:.4f} <<<")

    if best_auc <= 0.53:
        verdict = "AUC<=0.53 across representations -- STRONG EVIDENCE AGAINST a useful process-family " \
                  "prior. Per instructions, close this branch: do not proceed to Parts C-G."
    elif best_auc < 0.55:
        verdict = "borderline (0.53-0.55) -- weak signal, proceed cautiously to Part C with reduced scope"
    else:
        verdict = "AUC>=0.55 -- real signal, continue to Parts C-G"
    print(f">>> VERDICT: {verdict} <<<")

    out = df[["ever_break"]].copy()
    for (rep_name, model_name), res in all_results.items():
        out[f"proba_{rep_name}_{model_name}"] = res["proba"]
    out.to_parquet("artifacts/history_prior_part_b_oof_preds.parquet")
    print(f"\nsaved OOF predictions -> artifacts/history_prior_part_b_oof_preds.parquet")


if __name__ == "__main__":
    main()

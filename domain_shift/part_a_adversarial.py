"""Part A: adversarial validation -- does history alone distinguish
train-domain series from competition test-domain series? domain=1 is
the 100-series Data/X_test.reduced.parquet sample (the only genuine
test-domain data available in this project); domain=0 is all 10,000
train series. Severely imbalanced (100:10000) -- every AUC estimate
here has real sampling uncertainty from the small test-domain n, flagged
explicitly rather than over-interpreted either direction.

Run: python -m domain_shift.part_a_adversarial
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED = 0
N_FOLDS = 5

PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]
A_EXTRA_COLS = [f"ar_coef_{i}" for i in range(8)] + [
    "innovation_scale", "mad", "q10", "q25", "q75", "q90",
]
C_SPECTRAL_COLS = ["freq_low_energy", "freq_mid_energy", "freq_high_energy", "dominant_freq", "dominant_freq_power"]
B_WHITENED_COLS = [
    "wb_acf_lag1", "wb_absacf_lag1", "wb_sqacf_lag1", "wb_acf_lag2", "wb_absacf_lag2", "wb_sqacf_lag2",
    "wb_acf_lag3", "wb_absacf_lag3", "wb_sqacf_lag3", "wb_acf_lag5", "wb_absacf_lag5", "wb_sqacf_lag5",
    "wb_scale_persistence", "wb_scale_q10", "wb_scale_q75", "wb_scale_q90", "wb_scale_iqr",
    "pit_hist_chi2", "pit_tail_rate_low", "pit_tail_rate_high",
]


def bootstrap_auc_ci(y, proba, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    y, proba = np.asarray(y), np.asarray(proba)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        try:
            aucs.append(roc_auc_score(y[idx], proba[idx]))
        except ValueError:
            continue
    return np.percentile(aucs, [2.5, 50, 97.5])


def load_domain_df():
    phen_train = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
    extra_train = pd.read_parquet("artifacts/historical_prior_representations.parquet")
    phen_test = pd.read_parquet("artifacts/test_reduced_phenotype.parquet")
    extra_test = pd.read_parquet("artifacts/test_reduced_representations.parquet")

    train_df = phen_train.join(extra_train, how="inner")
    train_df["domain"] = 0
    test_df = phen_test.join(extra_test, how="inner")
    test_df["domain"] = 1

    df = pd.concat([train_df, test_df])
    return df


def oof_domain_auc(X: np.ndarray, y: np.ndarray, model_name: str):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    if model_name == "logistic":
        X = StandardScaler().fit_transform(X)
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                   subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                                   tree_method="hist", eval_metric="logloss",
                                   scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
    proba = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, proba)
    ci = bootstrap_auc_ci(y, proba)
    return auc, ci, proba


def main():
    df = load_domain_df()
    y = df["domain"].values
    print(f"{len(df)} total series ({(y==0).sum()} train-domain, {(y==1).sum()} test-domain)")

    representations = {
        "A_phenotype": PHENOTYPE_COLS,
        "B_whitened": B_WHITENED_COLS,
        "C_spectral": C_SPECTRAL_COLS,
        "D_combined": PHENOTYPE_COLS + A_EXTRA_COLS + B_WHITENED_COLS + C_SPECTRAL_COLS,
    }

    print("\n" + "=" * 100)
    print("PART A: ADVERSARIAL VALIDATION (domain=1 -> test-reduced, domain=0 -> train)")
    print("=" * 100)
    results = {}
    for rep_name, cols in representations.items():
        X = df[cols].fillna(0.0).values
        print(f"\n--- {rep_name} ({len(cols)} features) ---")
        for model_name in ["logistic", "xgboost"]:
            auc, ci, proba = oof_domain_auc(X, y, model_name)
            results[(rep_name, model_name)] = {"auc": auc, "ci": ci, "proba": proba}
            print(f"  {model_name:10s}  domain AUC={auc:.4f}  bootstrap 95% CI=[{ci[0]:.4f}, {ci[2]:.4f}]  "
                  f"(n_test_domain={int(y.sum())})")

    best_key = max(results, key=lambda k: results[k]["auc"])
    best_auc = results[best_key]["auc"]
    print(f"\n>>> BEST: {best_key} domain AUC={best_auc:.4f} <<<")
    if best_auc <= 0.55:
        verdict = "little evidence of useful shift"
    elif best_auc <= 0.60:
        verdict = "mild shift; inspect carefully"
    elif best_auc <= 0.70:
        verdict = "meaningful shift"
    else:
        verdict = "severe distribution mismatch"
    print(f">>> VERDICT: {verdict} (n_test_domain=100 -- treat with appropriate caution either direction) <<<")

    df_out = df[["domain"]].copy()
    for (rep_name, model_name), res in results.items():
        df_out[f"p_domain1_{rep_name}_{model_name}"] = res["proba"]
    df_out.to_parquet("artifacts/adversarial_validation.parquet")
    print(f"\nsaved -> artifacts/adversarial_validation.parquet")


if __name__ == "__main__":
    main()

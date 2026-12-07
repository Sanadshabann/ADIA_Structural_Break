"""Fits the S1 XGBoost model from a list of (hist, online, y) triples --
train() is allowed multiple passes over the data (unlike infer()), so this
reuses the existing tested *batch* feature-computation code directly
(s1/, bocpd/, whitening/) rather than driving the streaming state objects,
which is both simpler and faster for training.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from bocpd.model import BOCPD, historical_prior
from s1.features import FAMILIES, build_features, historical_stats
from s1.preprocessing import expanding_rescale
from whitening.features import build_whitening_features
from whitening.model import build_whitening_stream_full, historical_whitening_fit

HAZARD_LAMBDA = 1000
KAPPA0_CAP = 100
SEED = 0

S1_COLS = [c for fam in FAMILIES.values() for c in fam]
FEATURE_COLS = S1_COLS + ["bocpd_score", "rel_t", "log_rel_t"] + [
    "whiten_cusum", "whiten_tail_diff_2sigma", "whiten_tail_diff_3sigma",
    "whiten_roll_mean_32", "whiten_roll_mean_128", "whiten_roll_var_32", "whiten_roll_var_128",
    "scale_ratio", "scale_log_diff",
]

XGB_PARAMS = dict(
    n_estimators=200, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=SEED,
    tree_method="hist", eval_metric="logloss",
)


def _series_features(hist: np.ndarray, online: np.ndarray) -> pd.DataFrame:
    hist_r, online_r = expanding_rescale(hist, online)
    online_r_series = pd.Series(online_r)

    hs = historical_stats(hist_r)
    s1_df = build_features(online_r_series, hs)

    mu0, kappa0, alpha0, beta0 = historical_prior(hist, KAPPA0_CAP)
    bocpd_model = BOCPD(mu0, kappa0, alpha0, beta0, HAZARD_LAMBDA)
    bocpd_scores = np.array([bocpd_model.update(float(x)) for x in online])

    w_fit = historical_whitening_fit(hist)
    z_pit, sigma_hat = build_whitening_stream_full(online, w_fit)
    sigma_hist_ref = float(np.sqrt(w_fit["last_var"]))
    whiten_df = build_whitening_features(z_pit, s1_df.index, sigma_hat, sigma_hist_ref)

    n = len(online)
    rel_t = np.arange(n, dtype=np.float64)

    df = pd.concat([s1_df, whiten_df], axis=1)
    df["bocpd_score"] = bocpd_scores
    df["rel_t"] = rel_t
    df["log_rel_t"] = np.log1p(rel_t)
    return df


def train_s1(series: list[tuple]) -> xgb.XGBClassifier:
    """`series`: list of (hist, online, y) numpy-array triples."""
    frames = []
    for hist, online, y in series:
        hist = np.asarray(hist)
        online = np.asarray(online)
        df = _series_features(hist, online)
        df["target"] = np.asarray(y)
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    clf = xgb.XGBClassifier(**XGB_PARAMS)
    clf.fit(full_df[FEATURE_COLS], full_df["target"])
    return clf

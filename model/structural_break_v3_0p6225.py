"""train()/infer() for the ADIA Structural Break Challenge (Real Time
Edition), matching the streaming interface in Challenge_doc.md.

v3: the full research-validated pipeline (0.6225 TS-AUC locally) -- S1
(expanding_rescale-preprocessed multiscale/distribution/dependence/
sequential/residual/tail-mass features) + BOCPD + rel_t + AR/EWMA/PIT
whitening (model/s1_full_state.py), blended at a fixed weight with S2-B
(CNN-historical-encoder GRU, model/gru_state.py). Supersedes the v1/v2
baseline (model/features.py's IncrementalFeaturizer), which is unused now.

Every streaming component here was checked point-by-point against the
batch research code before being wired in -- see scripts/verify_*.py and
docs/preprocessing_results.md for the full equivalence-testing trail
(component-level, not just final-score comparison; this is how several
real bugs -- silent float32->float64 promotion, a CUSUM running-minimum
seeding bug, a pandas-NaN-handling bug -- were caught before ever
reaching this file).

infer() is forced onto CPU throughout (model/gru_state.py's DEVICE, and
XGBoost's CPU-based tree_method="hist" predict): the platform's
determinism requirement (identical output on a 10%-data rerun, 1e-8
tolerance) is safer to guarantee on CPU than across GPU runs, which can
select different cuDNN algorithms run-to-run.
"""
import json
import os

import joblib
import numpy as np
import torch

from model.gru_state import GRUState, load_model_and_scaler
from model.gru_training import train_gru
from model.s1_full_state import S1FullState
from model.s1_training import train_s1

S1_MODEL_FILENAME = "s1_xgb_model.joblib"
GRU_SUBDIR = "gru"
METADATA_FILENAME = "metadata.json"
ALPHA = 0.8  # S1 weight in the final blend; retuned via a dense sweep, see docs/preprocessing_results.md

# Single process by default; the platform allows raising this since inference
# only needs per-series sequential state (see docs/eda_findings.md sec. 7).
INFER_PARALLELISM = 1


def train(datasets, model_directory_path: str, random_state: int = 0) -> None:
    """`datasets` yields (x_historical, x_online, y_online) per training
    series -- train() may consume x_online/y_online more than once (unlike
    infer()), so this uses the batch/vectorized research feature code
    directly rather than driving the streaming state objects."""
    series = [(np.asarray(h), np.asarray(o), np.asarray(y)) for h, o, y in datasets]
    print(f"[train] {len(series)} series received")

    print("[train] fitting S1 (XGBoost)...")
    s1_model = train_s1(series)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] fitting S2-B (GRU) on device={device}...")
    gru_model, gru_scaler, online_dim, ctx_dim = train_gru(series, device)

    os.makedirs(model_directory_path, exist_ok=True)
    joblib.dump(s1_model, os.path.join(model_directory_path, S1_MODEL_FILENAME))

    gru_dir = os.path.join(model_directory_path, GRU_SUBDIR)
    os.makedirs(gru_dir, exist_ok=True)
    torch.save(gru_model.state_dict(), os.path.join(gru_dir, "model.pt"))
    joblib.dump(gru_scaler, os.path.join(gru_dir, "scaler.joblib"))
    joblib.dump({"online_dim": online_dim, "ctx_dim": ctx_dim}, os.path.join(gru_dir, "config.joblib"))

    with open(os.path.join(model_directory_path, METADATA_FILENAME), "w") as f:
        json.dump({"alpha": ALPHA, "random_state": random_state}, f)

    print(f"[train] saved to {model_directory_path}")


def infer(datasets, model_directory_path: str):
    """`datasets` yields (x_historical, x_online) per test series, `x_online`
    revealed one point at a time and readable only once. Yields None once
    to signal readiness, then one score per consumed point."""
    s1_model = joblib.load(os.path.join(model_directory_path, S1_MODEL_FILENAME))
    gru_model, gru_scaler = load_model_and_scaler(os.path.join(model_directory_path, GRU_SUBDIR))
    with open(os.path.join(model_directory_path, METADATA_FILENAME)) as f:
        alpha = json.load(f)["alpha"]

    yield  # Mark as ready

    for x_historical, x_online in datasets:
        hist = np.asarray(x_historical)

        s1_state = S1FullState(hist)
        gru_state = GRUState(hist, gru_model, gru_scaler)

        for x in x_online:
            feats = s1_state.update(x)
            vec = np.array([s1_state.feature_vector(feats)], dtype=np.float64)
            s1_score = s1_model.predict_proba(vec)[0, 1]
            s2_score = gru_state.update(x)

            score = alpha * s1_score + (1 - alpha) * s2_score
            yield float(score)

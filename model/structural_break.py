"""train()/infer() for the ADIA Structural Break Challenge (Real Time Edition).

v4 (2026-09-30): the Stage-8.1 research best, validation TS-AUC 0.6435
(docs/reference_likelihood_encoder.md, docs/orthogonal_features.md):

  s1    = 0.2 * XGBoost + 0.4 * CatBoost + 0.4 * ExtraTrees
          on 177 features = the 39 ported S1 features (model/s1_full_state.py)
          + 138 SSA / MiniROCKET / complexity features (model/ortho_state.py)
  ens   = 0.95 * s1 + 0.05 * S2 (CNN-encoder GRU, model/gru_state.py)
  score = 0.75 * ens + 0.25 * mean(3 Stage-8 reference-conditioned encoders,
          model/stage8_state.py)

Every streaming component was verified against its batch research
counterpart (scripts/verify_*.py): S1 features (earlier port), orthogonal
features (max |diff| 4.8e-7), Stage-8 encoders (max |diff| 1.7e-4 vs fp32
batch), fast ExtraTrees predictor (scripts/verify_final_pipeline.py).

TRAINING. The models are trained locally (GPU for the Stage-8 synthetic
pretraining) by the committed research code and shipped as weights; per the
competition rules this submission is run with "No training", and train()
documents / assembles the artifacts:
  scripts/train_final_trees.py, scripts/train_final_et.py   XGB / CatBoost / ExtraTrees
  model/gru_training.py (S2-B v2, artifacts/model_gru_v2)
  stage8/prep.py; stage8/model.py pretrain_variant no_hardneg '{"hard":false}';
  stage8/model.py finetune pre_no_hardneg 6 standard {0,1,2}
  scripts/build_final_bundle.py   collects everything into one directory
infer() is CPU-only and deterministic (no randomness; single-threaded torch).
"""
import json
import os
import shutil

import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostClassifier

from model.fast_et import FastET
from model.gru_state import GRUState, load_model_and_scaler
from model.ortho_state import OrthoState
from model.s1_full_state import S1FullState
from model.stage8_state import Stage8State, load_models
from whitening.model import historical_whitening_fit

BUNDLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "final_model")
INFER_PARALLELISM = 4  # ~7.9 ms/pt single-process -> ~11h for 5M pts; 4 procs ~2.8h


def train(datasets, model_directory_path: str, random_state: int = 0) -> None:
    """Assembles the locally trained artifacts (see module docstring for the
    training scripts that produce them) into model_directory_path."""
    for _ in datasets:  # consume the iterator; training happens in the scripts above
        pass
    if os.path.isdir(BUNDLE) and os.path.abspath(model_directory_path) != os.path.abspath(BUNDLE):
        shutil.copytree(BUNDLE, model_directory_path, dirs_exist_ok=True)
    # in the submission workspace the bundle already lives in model_directory_path (resources/)
    assert os.path.exists(os.path.join(model_directory_path, "weights.json")), "trained artifacts missing"


class _Models:
    def __init__(self, d):
        with open(os.path.join(d, "weights.json")) as f:
            self.w = json.load(f)
        with open(os.path.join(d, "feature_cols.json")) as f:
            self.cols = json.load(f)
        self.ortho_cols = self.cols[39:]
        self.xgb = xgb.Booster()
        self.xgb.load_model(os.path.join(d, "xgb.json"))
        self.xgb.set_param({"nthread": 1})
        self.cat = CatBoostClassifier()
        self.cat.load_model(os.path.join(d, "cat.cbm"))
        self.et = FastET(os.path.join(d, "et_trees.npz"))
        self.gru, self.gru_scaler = load_model_and_scaler(os.path.join(d, "gru"))
        self.s8 = load_models([os.path.join(d, "stage8", f) for f in self.w["stage8_models"]])


def infer(datasets, model_directory_path: str):
    # One CPU thread per process: the platform runs INFER_PARALLELISM separate processes and
    # warns that BLAS thread pools over-allocate cores (Challenge_doc.md, "Known issues").
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    torch.set_num_threads(1)
    M = _Models(model_directory_path)
    w = M.w
    yield  # ready

    for x_historical, x_online in datasets:
        hist = np.asarray(x_historical)
        s1_state = S1FullState(hist)
        ortho = OrthoState(hist, historical_whitening_fit(hist)["z_pit_hist"])
        gru = GRUState(hist, M.gru, M.gru_scaler)
        s8 = Stage8State(hist, M.s8)
        vec = np.empty(len(M.cols), np.float32)
        for x in x_online:
            feats = s1_state.update(x)
            vec[:39] = s1_state.feature_vector(feats)
            o = ortho.update(x, s1_state.last_z_pit)
            vec[39:] = [o[c] for c in M.ortho_cols]
            p_xgb = float(M.xgb.inplace_predict(vec[None, :])[0])
            p_cat = float(M.cat.predict(vec, prediction_type="Probability", thread_count=1)[1])
            p_et = M.et.predict(vec)
            s1 = w["xgb"] * p_xgb + w["cat"] * p_cat + w["et"] * p_et
            ens = w["s1"] * s1 + w["s2"] * gru.update(x)
            yield float(w["ens"] * ens + w["s8"] * s8.update(x))

"""Incremental (true streaming) inference for S2-B(v2)
(artifacts/model_gru_v2): the production GRU, raw-value input (the
whitened-input variant, v3, was rejected -- see docs/preprocessing_results.md).

Invariants enforced (per external review):
- historical CNN encoding runs exactly once per series (in __init__).
- GRU hidden state persists across .update() calls *within* a series but
  is never shared across series (a fresh GRUState object per series).
- model.eval() + torch.no_grad() throughout -- no dropout/gradient state.
- online feature computation reuses OnlineFeatureState
  (model_gru/features.py), already verified bit-exact against the batch
  reference on real (float32) data.
- the GRU is stepped one timestep at a time via nn.GRU's own (input, h_0)
  call signature -- mathematically identical to the batched
  pack_padded_sequence path used in training/research, not a
  reimplementation of the recurrence.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.features import OnlineFeatureState, historical_stats  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402

DEVICE = "cpu"  # CPU for bit-reproducibility; avoids any GPU-kernel batching differences


def load_model_and_scaler(model_directory_path=None):
    """`model_directory_path` defaults to the research artifact dir for
    backward-compat with the verification scripts; model/structural_break.py's
    infer() always passes the platform-provided directory explicitly."""
    model_dir = Path(model_directory_path) if model_directory_path is not None else Path("artifacts/model_gru_v2")
    config = joblib.load(model_dir / "config.joblib")
    model = CausalGRUDetectorWithEncoder(
        config["online_dim"], config["ctx_dim"], embedding_dim=64, hidden_size=64, num_layers=1
    )
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    scaler = joblib.load(model_dir / "scaler.joblib")
    return model, scaler


class GRUState:
    def __init__(self, x_historical, model, scaler):
        self.model = model
        self.scaler = scaler
        hist = np.asarray(x_historical, dtype=np.float64)

        ctx = historical_stats(hist)
        ctx_scaled = scaler.transform_context(ctx)

        with torch.no_grad():
            hist_t = torch.tensor(hist, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # [1, L]
            hist_len_t = torch.tensor([len(hist)], device=DEVICE)
            z_h = model.encoder(hist_t, hist_len_t)  # [1, embedding_dim]
        ctx_t = torch.tensor(ctx_scaled, dtype=torch.float32, device=DEVICE).unsqueeze(0)  # [1, ctx_dim]
        self.c_h = torch.cat([z_h, ctx_t], dim=-1)  # [1, embedding_dim + ctx_dim], fixed for this series

        self.online_state = OnlineFeatureState()
        self.h = None  # GRU hidden state; None -> nn.GRU defaults to zeros on first call

    @torch.no_grad()
    def update(self, x: float) -> float:
        feats = self.online_state.update(float(x))  # 16-dim raw, verified exact with float() cast
        feats_scaled = self.scaler.transform_online(feats.reshape(1, -1))  # [1, online_dim]
        feats_t = torch.tensor(feats_scaled, dtype=torch.float32, device=DEVICE)
        v_t = torch.cat([feats_t, self.c_h], dim=-1).unsqueeze(1)  # [1, 1, input_size]

        out, self.h = self.model.gru(v_t, self.h)  # out: [1, 1, hidden_size]
        logit = self.model.head(out.squeeze(1)).squeeze(-1)  # [1]
        return float(torch.sigmoid(logit).item())

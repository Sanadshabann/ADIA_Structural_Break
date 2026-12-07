"""Generates golden GRU (S2-B v2) per-point predictions for the 50 golden
series, via the batch/DataLoader research path -- forced onto CPU
explicitly (not final_ensemble_v2.py's CUDA-if-available default), so the
reference is device-consistent with the CPU streaming port
(model/gru_state.py) and isn't contaminated by an unrelated ~1e-5 CPU/GPU
kernel-implementation noise floor (confirmed and traced: CPU-batch vs
CPU-streaming agree to ~1e-7, GPU-batch vs CPU-streaming only to ~1e-5).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402

DATA = "Data"
DEVICE = "cpu"
OUT_PATH = Path("frozen_oracle/golden_traces_s2.parquet")


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    golden_ids = np.load("frozen_oracle/golden_ids.npy", allow_pickle=True)

    scaler = joblib.load("artifacts/model_gru_v2/scaler.joblib")
    val_ds = SeriesDataset(golden_ids, X, y, scaler=scaler, include_hist=True)
    # batch_size=1 deliberately: pack_padded_sequence with multiple
    # different-length sequences batched together (as final_ensemble_v2.py
    # does for efficiency, batch_size=64) can select different matrix-
    # multiply kernel/reduction paths than a lone sequence -- confirmed
    # empirically as the dominant source of the ~1e-5 discrepancy against
    # the streaming port (itself always effectively batch-of-1). Using
    # batch_size=1 here removes that confound so this reference isolates
    # genuine streaming-port correctness, not an unrelated batching artifact.
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate)

    config = joblib.load("artifacts/model_gru_v2/config.joblib")
    model = CausalGRUDetectorWithEncoder(
        config["online_dim"], config["ctx_dim"], embedding_dim=64, hidden_size=64, num_layers=1
    )
    model.load_state_dict(torch.load("artifacts/model_gru_v2/model.pt", map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()

    rows = []
    with torch.no_grad():
        for batch in val_loader:
            online_feats = batch["online_feats"].to(DEVICE)
            context = batch["context"].to(DEVICE)
            hist_padded = batch["hist_padded"].to(DEVICE)
            hist_lengths = batch["hist_lengths"].to(DEVICE)
            lengths = batch["lengths"]
            logits = model(online_feats, context, hist_padded, hist_lengths, lengths)
            probs = torch.sigmoid(logits).cpu().numpy()
            for i, sid in enumerate(batch["ids"]):
                length = lengths[i].item()
                for j in range(length):
                    rows.append((sid, batch["times"][i, j], probs[i, j]))

    df = pd.DataFrame(rows, columns=["id", "time", "s2_score"]).set_index(["id", "time"])
    df.to_parquet(OUT_PATH)
    print(f"saved {df.shape} -> {OUT_PATH} (device={DEVICE})")


if __name__ == "__main__":
    main()

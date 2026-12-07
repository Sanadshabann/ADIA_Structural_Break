"""Embeds each series' historical segment via the already-trained
synth_pretrain encoder, as a candidate retrieval key richer than the
hand-crafted 17-dim phenotype vector. Samples K sub-windows matching the
encoder's pretraining length distribution (40-300) rather than embedding
the whole (much longer, distribution-mismatched) history in one pass,
and averages their embeddings into one 32-dim per-series fingerprint."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synth_pretrain.model import SynthEncoder  # noqa: E402

DATA = "Data"
DEVICE = "cpu"
K_WINDOWS = 10
WINDOW_LEN = 200
SEED = 0


@torch.no_grad()
def embed_series(model, hist: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(hist)
    w = min(WINDOW_LEN, n)
    starts = rng.integers(0, max(n - w, 0) + 1, size=K_WINDOWS)
    windows = np.stack([hist[s:s + w] for s in starts]).astype(np.float32)
    m = windows.mean(axis=1, keepdims=True)
    s = windows.std(axis=1, keepdims=True) + 1e-8
    windows = (windows - m) / s
    x = torch.from_numpy(windows)
    mask = torch.ones_like(x)
    emb = model.embed(x, mask).cpu().numpy()
    return emb.mean(axis=0)


def main():
    rng = np.random.default_rng(SEED)
    model = SynthEncoder(hidden=32)
    model.load_state_dict(torch.load("synth_pretrain/artifacts/encoder.pt", map_location=DEVICE, weights_only=True))
    model.eval()

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values

    rows = {}
    for i, sid in enumerate(all_ids):
        hist = X.loc[sid].loc[X.loc[sid].period == 1, "value"].values
        if len(hist) < 20:
            continue
        rows[sid] = embed_series(model, hist, rng)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(all_ids)}")

    df = pd.DataFrame(rows).T
    df.columns = [f"synth_emb_{i}" for i in range(df.shape[1])]
    df.index.name = "id"
    out_path = Path("artifacts/synth_embeddings.parquet")
    df.to_parquet(out_path)
    print(f"Built {df.shape} -> {out_path}")


if __name__ == "__main__":
    main()

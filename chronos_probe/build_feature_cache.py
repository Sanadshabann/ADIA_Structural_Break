"""Follow-up to diagnostic.py's negative standalone result: test Chronos
embeddings as a *supplementary* XGBoost feature instead, the same pattern
that worked for BOCPD (near-random alone, +0.019 as a feature) and the
Kaggle-forum features. A full per-step embedding is computationally
infeasible (would need one Chronos call per online step per series), so
this computes the historical-vs-online-so-far embedding distance only at a
handful of checkpoint lengths per series (causal: checkpoint L only uses
online[:L]) and forward-fills between checkpoints -- the same staleness
trade-off rolling-window features already have.

Forced to CPU regardless of CUDA availability: the S2-B GRU retrain is
using the GPU right now, and two concurrent CUDA jobs are known to crash
both under this project's WSL2 GPU passthrough (see memory/session notes).

Run: python chronos_probe/build_feature_cache.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chronos import ChronosPipeline  # noqa: E402

DATA = "Data"
DEVICE = "cpu"
HIST_WINDOW = 512
CHECKPOINTS = (8, 16, 32, 64, 128, 256, 512, 750)


def embed_one(pipeline, arr: np.ndarray) -> torch.Tensor:
    t = torch.tensor(arr, dtype=torch.float32)
    embeds, _ = pipeline.embed([t])
    return embeds[0].mean(dim=0)


def main(sample_n: int | None = None):
    print(f"Loading Chronos (device={DEVICE})...")
    pipeline = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-tiny", device_map=DEVICE, torch_dtype=torch.float32
    )

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    t0 = time.perf_counter()
    rows = []
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values[-HIST_WINDOW:]
        online = s.loc[s.period == 2, "value"]
        online_vals = online.values
        online_times = online.index.values
        n = len(online_vals)

        hist_emb = embed_one(pipeline, hist)

        checkpoints = [c for c in CHECKPOINTS if c < n] + [n]
        checkpoint_feats = {}
        for L in checkpoints:
            online_emb = embed_one(pipeline, online_vals[:L])
            dist_l2 = float(torch.norm(hist_emb - online_emb).item())
            dist_cos = float(torch.nn.functional.cosine_similarity(hist_emb, online_emb, dim=0).item())
            checkpoint_feats[L] = (dist_l2, dist_cos)

        cp_list = sorted(checkpoint_feats.keys())
        series_rows = []
        cp_idx = -1  # -1 means no checkpoint reached yet (would need lookahead)
        for t_idx in range(n):
            step = t_idx + 1  # checkpoint L covers online[:L], i.e. after seeing `step` points
            while cp_idx + 1 < len(cp_list) and cp_list[cp_idx + 1] <= step:
                cp_idx += 1
            if cp_idx == -1:
                dist_l2, dist_cos = 0.0, 0.0  # causal: no checkpoint reached yet
            else:
                dist_l2, dist_cos = checkpoint_feats[cp_list[cp_idx]]
            series_rows.append((sid, online_times[t_idx], dist_l2, dist_cos))
        rows.extend(series_rows)

        if (i + 1) % 100 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    df = pd.DataFrame(
        rows, columns=["id", "time", "chronos_dist_l2", "chronos_dist_cos"]
    ).set_index(["id", "time"])

    out_dir = Path("chronos_probe/cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    out_path = out_dir / f"features{suffix}.parquet"
    df.to_parquet(out_path)
    print(f"saved {df.shape} in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

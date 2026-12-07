"""Lean diagnostic: does a frozen Chronos embedding distance (historical
segment vs. the final window of the online segment) separate broken from
non-broken series at all? A fast sanity check before building a full
per-step causal scorer -- if this shows nothing, per-step embedding-distance
scoring won't either.

Not a per-step TS-AUC evaluation (uses one fixed comparison point: the end
of each series' online segment) -- just tests whether the signal exists.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chronos import ChronosPipeline  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SERIES = 300
HIST_WINDOW = 512
ONLINE_WINDOW = 64


def main():
    print(f"Loading Chronos (device={DEVICE})...")
    pipeline = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-tiny", device_map=DEVICE, torch_dtype=torch.float32
    )
    print(f"model_context_length={pipeline.model_context_length}")

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    rng = np.random.default_rng(0)
    ids = rng.choice(y_index.index.values, size=N_SERIES, replace=False)

    labels, distances = [], []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values[-HIST_WINDOW:]
        online = s.loc[s.period == 2, "value"].values
        if len(online) < ONLINE_WINDOW:
            continue
        final_window = online[-ONLINE_WINDOW:]

        hist_t = torch.tensor(hist, dtype=torch.float32)
        online_t = torch.tensor(final_window, dtype=torch.float32)
        embeds, _ = pipeline.embed([hist_t, online_t])
        # embeds: [2, seq_len, hidden] (padded to common length)
        hist_mean, online_mean = embeds[0].mean(dim=0), embeds[1].mean(dim=0)
        hist_last, online_last = embeds[0, -1], embeds[1, -1]
        dist_mean = float(torch.norm(hist_mean - online_mean).item())
        dist_last = float(torch.norm(hist_last - online_last).item())
        dist_cos = float(torch.nn.functional.cosine_similarity(hist_mean, online_mean, dim=0).item())

        broke = int(y_index.loc[sid, "tau_index"] != -1)
        labels.append(broke)
        distances.append((dist_mean, dist_last, dist_cos))

    labels = np.array(labels)
    distances = np.array(distances)
    print(f"\nn={len(labels)}, break rate={labels.mean():.3f}")
    for i, name in enumerate(["mean_pool_L2", "last_token_L2", "mean_pool_cosine"]):
        d = distances[:, i]
        auc = roc_auc_score(labels, d)
        print(f"  {name:18s} AUC={auc:.4f}  broke={d[labels==1].mean():.4f}  no_break={d[labels==0].mean():.4f}")


if __name__ == "__main__":
    main()

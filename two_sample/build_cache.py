"""Batch (research-phase) extraction of per-step, per-scale discrepancy
features from the trained TwoSampleModel: for each online step t and each
window scale w, compare the current window (online ending at t) against
K cached historical reference-window embeddings (computed once per
series), aggregated via mean (never max, per the established running-
extremum anti-pattern -- see docs/preprocessing_results.md). Causal:
before w-1 points have been observed at a given scale, the feature is 0
(no lookahead).

Batch/vectorized for efficiency (all windows for a given series+scale
encoded in one forward pass via a sliding-window view) -- this is the
research-testing phase; a true streaming/incremental port only happens if
this proves to add value as a supplementary feature (the established
two-phase pattern in this project).

Run: python -m two_sample.build_cache [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from two_sample.model import TwoSampleModel, window_summary_stats  # noqa: E402
from two_sample.pair_sampling import WINDOW_SIZES, N_HIST_REF_WINDOWS  # noqa: E402

DATA = "Data"
DEVICE = "cpu"  # research-phase batch extraction; CPU keeps this simple/reproducible
MODEL_PATH = Path("two_sample/artifacts/model.pt")


def _load_model() -> TwoSampleModel:
    model = TwoSampleModel()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


@torch.no_grad()
def _embed_windows(model: TwoSampleModel, windows: np.ndarray) -> torch.Tensor:
    """windows: [N, w] (all same length w). Returns [N, embed_dim*2]."""
    stats = np.stack([window_summary_stats(row) for row in windows]).astype(np.float32)
    stats_t = torch.from_numpy(stats)
    padded_t = torch.from_numpy(windows.astype(np.float32))
    lengths_t = torch.full((len(windows),), windows.shape[1], dtype=torch.long)
    return model.encoder(stats_t, padded_t, lengths_t)


@torch.no_grad()
def series_discrepancy_features(model: TwoSampleModel, hist: np.ndarray, online: np.ndarray,
                                 seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_online = len(online)
    n_hist = len(hist)
    feats = {f"twosample_disp_{w}": np.zeros(n_online, dtype=np.float32) for w in WINDOW_SIZES}

    for w in WINDOW_SIZES:
        if n_hist < w or n_online < w:
            continue
        hist_starts = rng.integers(0, n_hist - w + 1, size=N_HIST_REF_WINDOWS)
        ref_windows = np.stack([hist[s:s + w] for s in hist_starts])
        ref_emb = _embed_windows(model, ref_windows)  # [K, D]

        cur_windows = np.lib.stride_tricks.sliding_window_view(online, w)  # [n_online-w+1, w]
        cur_emb = _embed_windows(model, cur_windows)  # [n_online-w+1, D]

        comp = torch.cat([
            (cur_emb.unsqueeze(1) - ref_emb.unsqueeze(0)).abs(),
            cur_emb.unsqueeze(1) * ref_emb.unsqueeze(0),
        ], dim=-1)  # [n_online-w+1, K, 4*embed_dim]
        logits = model.head(comp).squeeze(-1)  # [n_online-w+1, K]
        disc = torch.sigmoid(logits).mean(dim=1).numpy()  # mean over K refs, never max

        feats[f"twosample_disp_{w}"][w - 1:] = disc

    idx = np.arange(n_online)
    return pd.DataFrame(feats, index=idx)


def main(sample_n: int | None = None):
    model = _load_model()

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    t0 = time.perf_counter()
    frames = []
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        online = online_rows.values

        df = series_discrepancy_features(model, hist, online, seed=i)
        df.index = online_rows.index
        frames.append(df)

        if (i + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])
    out_path = Path("two_sample/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    data.to_parquet(out_path / f"features{suffix}.parquet")
    elapsed = time.perf_counter() - t0
    print(f"Built {data.shape} in {elapsed:.1f}s -> {out_path}/features{suffix}.parquet")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

"""Kill Switch #2 (real data): use the synthetic-pretrained encoder's
embeddings to build a causal discrepancy feature on REAL series --
current window vs. K standardized historical reference windows, mean-
aggregated (never max), zero before the window is filled. Same
convention as two_sample/build_cache.py. If this doesn't add value on
top of S1 at a meaningfully large effect size, the representation-
learning premise dies even though Kill Switch #1 passed."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synth_pretrain.model import SynthEncoder  # noqa: E402

DATA = "Data"
DEVICE = "cpu"
WINDOW_SIZES = (8, 16, 32, 64, 128, 256)
N_HIST_REF_WINDOWS = 8


def _load_model() -> SynthEncoder:
    model = SynthEncoder(hidden=32)
    model.load_state_dict(torch.load("synth_pretrain/artifacts/encoder.pt", map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


def _standardize(windows: np.ndarray) -> np.ndarray:
    m = windows.mean(axis=1, keepdims=True)
    s = windows.std(axis=1, keepdims=True) + 1e-8
    return (windows - m) / s


@torch.no_grad()
def _embed(model, windows: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(windows.astype(np.float32))
    mask = torch.ones_like(x)
    return model.embed(x, mask).cpu().numpy()


@torch.no_grad()
def series_synth_features(model, hist: np.ndarray, online: np.ndarray, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_online, n_hist = len(online), len(hist)
    feats = {f"synth_disp_{w}": np.zeros(n_online, dtype=np.float32) for w in WINDOW_SIZES}

    for w in WINDOW_SIZES:
        if n_hist < w or n_online < w:
            continue
        hist_starts = rng.integers(0, n_hist - w + 1, size=N_HIST_REF_WINDOWS)
        ref_windows = _standardize(np.stack([hist[s:s + w] for s in hist_starts]))
        ref_emb = _embed(model, ref_windows)
        ref_mean = ref_emb.mean(axis=0)

        cur_windows = np.lib.stride_tricks.sliding_window_view(online, w).copy()
        cur_windows = _standardize(cur_windows)
        cur_emb = _embed(model, cur_windows)
        disc = np.linalg.norm(cur_emb - ref_mean[None, :], axis=1)
        feats[f"synth_disp_{w}"][w - 1:] = disc

    return pd.DataFrame(feats, index=np.arange(n_online))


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
        df = series_synth_features(model, hist, online, seed=int(sid))
        df.index = online_rows.index
        frames.append(df)
        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i+1}/{len(all_ids)} ({elapsed:.1f}s, {elapsed/(i+1)*len(all_ids):.0f}s projected)")

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])
    out_path = Path("synth_pretrain/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    data.to_parquet(out_path / f"features{suffix}.parquet")
    print(f"Built {data.shape} in {time.perf_counter()-t0:.1f}s -> {out_path}/features{suffix}.parquet")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

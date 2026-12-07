"""Batch build of the raw-AR-residual feature block for all series.

Run: python -m raw_ar_features.build_cache [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raw_ar_features.features import build_raw_ar_features  # noqa: E402

DATA = "Data"


def main(sample_n: int | None = None):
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
        df = build_raw_ar_features(hist, online, online_rows.index)
        frames.append(df)
        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i+1}/{len(all_ids)} ({elapsed:.1f}s, {elapsed/(i+1)*len(all_ids):.0f}s projected)", flush=True)

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])
    out_path = Path("raw_ar_features/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    data.to_parquet(out_path / f"features{suffix}.parquet")
    print(f"Built {data.shape} in {time.perf_counter()-t0:.1f}s -> {out_path}/features{suffix}.parquet")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

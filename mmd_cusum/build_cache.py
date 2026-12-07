"""Build the MMD-CUSUM feature matrix for all series (marginal + dependence
detectors on the whitened stream), cached for use as a supplementary
feature set alongside S1/BOCPD/whitening.

Run: python mmd_cusum/build_cache.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream  # noqa: E402
from mmd_cusum.model import historical_mmd_fit, build_mmd_streams  # noqa: E402
from mmd_cusum.features import build_mmd_features  # noqa: E402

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

        wfit = historical_whitening_fit(hist)
        z_pit = build_whitening_stream(online, wfit)
        mfit = historical_mmd_fit(wfit["z_pit_hist"])
        marg_mmd2, dep_mmd2 = build_mmd_streams(z_pit, mfit)
        feat_df = build_mmd_features(marg_mmd2, dep_mmd2, online_rows.index)
        frames.append(feat_df)

        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])

    out_path = Path("mmd_cusum/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    data.to_parquet(out_path / f"features{suffix}.parquet")
    elapsed = time.perf_counter() - t0
    print(f"Built {data.shape} in {elapsed:.1f}s -> {out_path}/features{suffix}.parquet")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

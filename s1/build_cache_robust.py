"""Same as build_cache.py, same model/feature code (s1/features.py,
unmodified) -- only the input preprocessing changes: robust (median/IQR)
rescaling instead of trusting the incoming mean/std standardization
(s1/preprocessing.py). Isolates a preprocessing choice from any
feature/model change.

Run: python s1/build_cache_robust.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import build_features, get_all_columns, historical_stats  # noqa: E402
from s1.preprocessing import robust_rescale  # noqa: E402

DATA = "Data"
CACHE_DIR = Path("s1/cache")


def main(sample_n: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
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

        hist_r, online_r = robust_rescale(hist, online)
        online_r = pd.Series(online_r, index=online_rows.index)

        hs = historical_stats(hist_r)
        feat_df = build_features(online_r, hs)
        frames.append(feat_df)
        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    feats = pd.concat(frames, keys=all_ids, names=["id", "time"])
    y_sub = y.loc[y.index.get_level_values("id").isin(all_ids)]
    data = feats.join(y_sub, how="inner")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    out_path = CACHE_DIR / f"features_robust{suffix}.parquet"
    data.to_parquet(out_path)
    elapsed = time.perf_counter() - t0
    print(f"Built {data.shape} feature matrix in {elapsed:.1f}s -> {out_path}")
    print(f"Columns: {get_all_columns()}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

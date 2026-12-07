"""Builds two_sample discrepancy features for exactly the 2000 series used
in two_sample/train.py (persisted in split_ids.npz), so the incremental-
value test can be restricted to the strict-OOF 400 val series -- avoids
wasting time computing all 10k when only this subset is needed for the
correctness-critical test."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from two_sample.build_cache import _load_model, series_discrepancy_features

DATA = "Data"


def main():
    model = _load_model()
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    split = np.load("two_sample/artifacts/split_ids.npz")
    all_ids = np.concatenate([split["train_ids"], split["val_ids"]])

    t0 = time.perf_counter()
    frames = []
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        online = online_rows.values

        df = series_discrepancy_features(model, hist, online, seed=int(sid))
        df.index = online_rows.index
        frames.append(df)

        if (i + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])
    out_path = Path("two_sample/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path / "features_2000.parquet")
    elapsed = time.perf_counter() - t0
    print(f"Built {data.shape} in {elapsed:.1f}s -> {out_path}/features_2000.parquet")


if __name__ == "__main__":
    main()

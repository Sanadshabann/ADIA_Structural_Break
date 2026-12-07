"""Build the AR+EWMA+PIT whitening feature matrix for all series, cached
to disk for use as a supplementary feature set alongside S1/BOCPD (the
same pattern as bocpd/build_cache.py).

Run: python whitening/build_cache.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream_full  # noqa: E402
from whitening.features import build_whitening_features  # noqa: E402

DATA = "Data"


def main(sample_n: int | None = None, scale_mode: str = "ewma"):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    t0 = time.perf_counter()
    frames = []
    orders = []
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        online = online_rows.values

        fit = historical_whitening_fit(hist, scale_mode=scale_mode)
        orders.append(fit["order"])
        z_pit, sigma_hat = build_whitening_stream_full(online, fit)
        sigma_hist_ref = np.sqrt(fit["last_var"])
        feat_df = build_whitening_features(z_pit, online_rows.index, sigma_hat, sigma_hist_ref)
        frames.append(feat_df)

        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])

    out_path = Path("whitening/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    mode_suffix = "" if scale_mode == "ewma" else f"_{scale_mode}"
    suffix = f"{mode_suffix}_{sample_n}" if sample_n else mode_suffix
    data.to_parquet(out_path / f"features{suffix}.parquet")
    elapsed = time.perf_counter() - t0
    orders = np.array(orders)
    print(f"Built {data.shape} in {elapsed:.1f}s -> {out_path}/features{suffix}.parquet")
    print(f"AR order distribution: {np.bincount(orders)}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    scale_mode = sys.argv[2] if len(sys.argv) > 2 else "ewma"
    main(sample_n, scale_mode)

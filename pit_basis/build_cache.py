"""Batch (research-phase) build of PIT-orthogonal score-test features
(pit_basis/) for all series -- reuses the existing production whitening
fit (EWMA scale, current default) purely to get the PIT stream u_t =
Phi(z_pit_t), then derives the Legendre-basis marginal (Variant A) and
dependence/copula (Variant B) features from it.

Run: python -m pit_basis.build_cache [sample_n] [variant]
  variant in {marginal, dependence, both} (default: both)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream_full  # noqa: E402
from pit_basis.features import build_pit_marginal_features, build_pit_dependence_features  # noqa: E402

DATA = "Data"


def main(sample_n: int | None = None, variant: str = "both"):
    assert variant in ("marginal", "dependence", "both")
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    t0 = time.perf_counter()
    frames_a, frames_b = [], []
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        online = online_rows.values

        fit = historical_whitening_fit(hist, scale_mode="ewma")
        z_pit, _ = build_whitening_stream_full(online, fit)
        u = norm.cdf(z_pit)

        if variant in ("marginal", "both"):
            frames_a.append(build_pit_marginal_features(u, online_rows.index))
        if variant in ("dependence", "both"):
            frames_b.append(build_pit_dependence_features(u, online_rows.index))

        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    out_path = Path("pit_basis/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    if frames_a:
        data_a = pd.concat(frames_a, keys=all_ids, names=["id", "time"])
        data_a.to_parquet(out_path / f"marginal{suffix}.parquet")
        print(f"Built marginal {data_a.shape} -> {out_path}/marginal{suffix}.parquet")
    if frames_b:
        data_b = pd.concat(frames_b, keys=all_ids, names=["id", "time"])
        data_b.to_parquet(out_path / f"dependence{suffix}.parquet")
        print(f"Built dependence {data_b.shape} -> {out_path}/dependence{suffix}.parquet")

    elapsed = time.perf_counter() - t0
    print(f"Total: {elapsed:.1f}s")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    variant = sys.argv[2] if len(sys.argv) > 2 else "both"
    main(sample_n, variant)

"""Like build_cache.py, but also stores BOCPD's MAP run-length position and
posterior entropy alongside the score -- richer byproducts of the same
recursion, testing whether they add value beyond the single score column
(see docs/different_approaches_results.md for why the raw score alone
already helps as a supplementary XGBoost feature)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bocpd.model import BOCPD, historical_prior  # noqa: E402

DATA = "Data"
HAZARD_LAMBDA = 1000
KAPPA0_CAP = 100


def main(sample_n: int | None = None):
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
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        mu0, kappa0, alpha0, beta0 = historical_prior(hist, KAPPA0_CAP)
        model = BOCPD(mu0, kappa0, alpha0, beta0, HAZARD_LAMBDA)
        for t, x in zip(online_rows.index.values, online_rows.values):
            score = model.update(float(x))
            stats = model.stats()
            rows.append((sid, t, score, stats["map_frac"], stats["entropy"]))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(all_ids)} ({time.perf_counter() - t0:.1f}s)")

    df = pd.DataFrame(
        rows, columns=["id", "time", "bocpd_score", "bocpd_map_frac", "bocpd_entropy"]
    ).set_index(["id", "time"])
    out_path = Path("bocpd/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    df.to_parquet(out_path / f"scores_v2{suffix}.parquet")
    print(f"saved {df.shape} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

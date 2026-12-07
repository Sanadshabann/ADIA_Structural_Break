"""Same as build_cache.py, same BOCPD model/recursion (bocpd/model.py,
unmodified) -- only the input preprocessing changes: robust (median/IQR)
rescaling instead of trusting the incoming mean/std standardization
(s1/preprocessing.py::robust_rescale, same function used for the winning
S1 preprocessing variant, see docs/preprocessing_results.md).

Motivation: BOCPD's Normal-Inverse-Gamma prior is fit on the raw historical
segment the same way S1's mean/std z-scoring was -- a few large historical
spikes could inflate its prior variance (beta0/alpha0) exactly the way they
inflated S1's std-based scale, plausibly contributing to BOCPD's own
cross-sectional baseline noise (docs/different_approaches_results.md notes
this as BOCPD's main standalone weakness).

Run: python bocpd/build_cache_robust.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bocpd.model import BOCPD, historical_prior  # noqa: E402
from s1.preprocessing import robust_rescale  # noqa: E402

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
        online = online_rows.values

        hist_r, online_r = robust_rescale(hist, online)

        mu0, kappa0, alpha0, beta0 = historical_prior(hist_r, KAPPA0_CAP)
        model = BOCPD(mu0, kappa0, alpha0, beta0, HAZARD_LAMBDA)
        for t, x in zip(online_rows.index.values, online_r):
            rows.append((sid, t, model.update(float(x))))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(all_ids)} ({time.perf_counter() - t0:.1f}s)")

    df = pd.DataFrame(rows, columns=["id", "time", "bocpd_score"]).set_index(["id", "time"])
    out_path = Path("bocpd/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    df.to_parquet(out_path / f"scores_robust{suffix}.parquet")
    print(f"saved {df.shape} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

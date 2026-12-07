"""Builds extended representation-A + representation-B features for all
10k series. Run: python -m historical_prior.build_cache [sample_n]"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from historical_prior.representations import build_all_representations  # noqa: E402
from pseudo_null.safety_checks import check_feature_matrix  # noqa: E402

DATA = "Data"


def main(sample_n: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    t0 = time.perf_counter()
    rows = {}
    for i, sid in enumerate(all_ids):
        hist = X.loc[sid].loc[X.loc[sid].period == 1, "value"].values
        rows[sid] = build_all_representations(hist)
        if (i + 1) % 1000 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i+1}/{len(all_ids)} ({elapsed:.1f}s, {elapsed/(i+1)*len(all_ids):.0f}s projected)", flush=True)

    df = pd.DataFrame(rows).T
    df.index.name = "id"
    check_feature_matrix(df, name="historical_prior_representations")

    out_path = Path("artifacts/historical_prior_representations.parquet")
    df.to_parquet(out_path)
    print(f"\nBuilt {df.shape} in {time.perf_counter()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

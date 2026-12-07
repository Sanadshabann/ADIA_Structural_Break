"""Equivalence check: model/ortho_state.py (streaming) vs orthogonal/cache
(batch research features) on validation series, all 138 ssa/rocket/cplx
columns, one point at a time. Also reports per-update latency.
Run: python scripts/verify_ortho_state.py [n_series]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.ortho_state import OrthoState  # noqa: E402
from whitening.model import build_whitening_stream_full, historical_whitening_fit  # noqa: E402


def main(n_series=12):
    cols = [c for c in json.loads(Path("artifacts/final/feature_cols.json").read_text())
            if c.startswith(("ssa_", "rocket_", "cplx_"))]
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    ids = [int(i) for i in np.random.default_rng(0).choice(val_ids, n_series, replace=False)]
    X = pd.read_parquet("Data/X_train.parquet", filters=[("id", "in", ids)])
    cache = pd.concat([pd.read_parquet(f"orthogonal/cache/{f}.parquet", filters=[("id", "in", ids)])
                       for f in ("ssa", "rocket", "cplx")], axis=1)
    maxdiff = pd.Series(0.0, index=cols)
    n_pts, lat = 0, []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online = s.loc[s.period == 2, "value"].values
        fit = historical_whitening_fit(hist)
        z_on, _ = build_whitening_stream_full(online, fit)
        st = OrthoState(hist, fit["z_pit_hist"])
        rows = []
        for x, z in zip(online, z_on):
            t0 = time.perf_counter()
            rows.append(st.update(x, z))
            lat.append(time.perf_counter() - t0)
        got = pd.DataFrame(rows)[cols].to_numpy()
        ref = cache.loc[sid][cols].to_numpy()
        d = np.abs(got - ref)
        maxdiff = np.maximum(maxdiff, pd.Series(d.max(axis=0), index=cols))
        n_pts += len(online)
    print(f"{len(ids)} series, {n_pts} points; per-update latency median {np.median(lat) * 1e3:.2f} ms, "
          f"p95 {np.percentile(lat, 95) * 1e3:.2f} ms")
    print(f"max |diff| overall {maxdiff.max():.2e}; columns > 1e-6: {(maxdiff > 1e-6).sum()}; > 1e-3: {(maxdiff > 1e-3).sum()}")
    print(maxdiff.sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)

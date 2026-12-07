"""Equivalence check: model/stage8_state.py (CPU streaming, one point at a time)
vs the fp32 batch val predictions of the 3 no-replay Stage-8 fine-tuned seeds
(artifacts/stage8/ft_pre_no_hardneg*_fp32.parquet), averaged.
Run: python scripts/verify_stage8_state.py [n_series]"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.stage8_state import Stage8State, load_models  # noqa: E402

TAGS = ["ft_pre_no_hardneg", "ft_pre_no_hardneg_seed1", "ft_pre_no_hardneg_seed2"]


def main(n_series=8):
    torch.set_num_threads(1)
    models = load_models([f"stage8/cache/{t}.pt" for t in TAGS])
    ref = sum(pd.read_parquet(f"artifacts/stage8/{t}_fp32.parquet").set_index(["id", "rel_t"])["score"]
              for t in TAGS) / len(TAGS)
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    ids = [int(i) for i in np.random.default_rng(1).choice(val_ids, n_series, replace=False)]
    X = pd.read_parquet("Data/X_train.parquet", filters=[("id", "in", ids)])
    diffs, lat, n = [], [], 0
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online = s.loc[s.period == 2, "value"].values
        st = Stage8State(hist, models)
        got = []
        for x in online:
            t0 = time.perf_counter()
            got.append(st.update(x))
            lat.append(time.perf_counter() - t0)
        exp = ref.loc[sid].sort_index().to_numpy()
        diffs.append(np.abs(np.array(got) - exp))
        n += len(online)
    d = np.concatenate(diffs)
    print(f"{len(ids)} series, {n} points: |streaming - batch fp32| max {d.max():.2e} mean {d.mean():.2e} "
          f"p99 {np.percentile(d, 99):.2e}")
    print(f"per-point latency (3 models) median {np.median(lat) * 1e3:.2f} ms, p95 {np.percentile(lat, 95) * 1e3:.2f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)

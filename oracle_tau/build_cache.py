"""Batch (research-phase) build of known-boundary ("oracle-tau") features
for the ceiling experiment (oracle_tau/). For break series, the candidate
boundary c is the TRUE tau (oracle information). For no-break series, c
is a "fake tau" resampled (with replacement) from the empirical tau_index
distribution of real break series, clipped to this series' own online
length -- matching the true tau/post-length distribution, per external
review. Rows are generated only from c onward (the domain this
experiment evaluates); target=1 for all post-tau rows on break series
(c IS tau, so every returned row is genuinely post-break), target=0
everywhere on no-break series (there's genuinely no change at the fake
boundary).

Run: python -m oracle_tau.build_cache [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream_full  # noqa: E402
from oracle_tau.features import build_oracle_tau_features  # noqa: E402

DATA = "Data"
SEED = 0


def main(sample_n: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    break_taus = y_index.loc[y_index.index.isin(all_ids)]
    break_taus = break_taus.loc[break_taus.tau_index != -1, "tau_index"].values
    fake_rng = np.random.default_rng(SEED)

    t0 = time.perf_counter()
    frames = []
    used_ids = []
    n_dropped = 0
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        online = online_rows.values
        n_online = len(online)

        tau = int(y_index.loc[sid, "tau_index"])
        is_break = tau != -1
        if is_break:
            c = tau
        else:
            c = None
            for _ in range(20):
                cand = int(fake_rng.choice(break_taus))
                if 0 <= cand < n_online - 1:
                    c = cand
                    break
            if c is None:
                c = n_online // 3

        if c >= n_online - 1:
            n_dropped += 1
            continue

        fit = historical_whitening_fit(hist, scale_mode="ewma")
        z_pit_online, _ = build_whitening_stream_full(online, fit)
        z_pit_hist = fit["z_pit_hist"]

        feat_df = build_oracle_tau_features(z_pit_hist, z_pit_online, c, online_rows.index)
        feat_df["target"] = 1 if is_break else 0
        frames.append(feat_df)
        used_ids.append(sid)

        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    print(f"dropped {n_dropped} series (no valid candidate boundary)")
    data = pd.concat(frames, keys=used_ids, names=["id", "time"])

    out_path = Path("oracle_tau/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    data.to_parquet(out_path / f"features{suffix}.parquet")
    elapsed = time.perf_counter() - t0
    print(f"Built {data.shape} in {elapsed:.1f}s -> {out_path}/features{suffix}.parquet")
    print(f"target rate: {data['target'].mean():.4f}  n_break_series={sum(1 for s in used_ids if y_index.loc[s,'tau_index']!=-1)}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

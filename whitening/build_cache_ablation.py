"""Builds, in one pass per series: the three whitening-pipeline ablation
stages (AR only, AR+EWMA, AR+EWMA+PIT -- each with the same derived
feature recipe from whitening/features.py, prefixed by stage) plus the
explicit scale-process features (whitening/scale_features.py).

Run: python whitening/build_cache_ablation.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.ablation import historical_ablation_fit, build_ablation_streams  # noqa: E402
from whitening.features import build_whitening_features, FEATURE_COLS as WHITEN_FEATURE_COLS  # noqa: E402
from whitening.scale_features import build_scale_features  # noqa: E402

DATA = "Data"
STAGES = ["z_ar_only", "z_ar_ewma", "z_ar_ewma_pit"]


def main(sample_n: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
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
        idx = online_rows.index

        fit = historical_ablation_fit(hist)
        streams = build_ablation_streams(online, fit)

        stage_dfs = []
        for stage in STAGES:
            feat_df = build_whitening_features(streams[stage], idx)
            feat_df.columns = [f"{stage}__{c}" for c in feat_df.columns]
            stage_dfs.append(feat_df)

        sigma_hist_ref = np.sqrt(fit["last_var"])
        scale_df = build_scale_features(streams["sigma_hat"], sigma_hist_ref, idx)

        frames.append(pd.concat(stage_dfs + [scale_df], axis=1))

        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    data = pd.concat(frames, keys=all_ids, names=["id", "time"])

    out_path = Path("whitening/cache")
    out_path.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    data.to_parquet(out_path / f"ablation{suffix}.parquet")
    elapsed = time.perf_counter() - t0
    print(f"Built {data.shape} in {elapsed:.1f}s -> {out_path}/ablation{suffix}.parquet")
    print(f"Columns: {list(data.columns)}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

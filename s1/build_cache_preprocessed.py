"""Generic runner for preprocessing-track experiments: same model/feature
code (s1/features.py, unmodified) -- only the input preprocessing changes
(s1/preprocessing.py). One script for all variants instead of duplicating
build_cache_robust.py per variant.

Run: python s1/build_cache_preprocessed.py <variant> [sample_n]
  variant in {robust, winsorize, log_transform, rank_gaussian}
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import build_features, get_all_columns, historical_stats  # noqa: E402
from s1 import preprocessing as pp  # noqa: E402

DATA = "Data"
CACHE_DIR = Path("s1/cache")

VARIANTS = {
    "robust": pp.robust_rescale,
    "winsorize": pp.winsorize,
    "log_transform": pp.log_transform,
    "rank_gaussian": pp.rank_gaussian,
    "ewm_rescale": pp.ewm_rescale,
    "detrend": pp.detrend,
    "diff_transform": pp.diff_transform,
    "trimmed_rescale": pp.trimmed_rescale,
    "robust_winsorize": pp.robust_winsorize,
    "rolling_vol_normalize": pp.rolling_vol_normalize,
    "yeo_johnson": pp.yeo_johnson,
    "quantile_winsorize": pp.quantile_winsorize,
    "expanding_rescale": pp.expanding_rescale,
    "median_center_only": pp.median_center_only,
    "iqr_scale_only": pp.iqr_scale_only,
    "robust_detrend": pp.robust_detrend,
    "expanding_ewm_rescale": pp.expanding_ewm_rescale,
}


def main(variant: str, sample_n: int | None = None):
    preprocess_fn = VARIANTS[variant]

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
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

        hist_p, online_p = preprocess_fn(hist, online)
        online_p = pd.Series(online_p, index=online_rows.index)

        hs = historical_stats(hist_p)
        feat_df = build_features(online_p, hs)
        frames.append(feat_df)
        if (i + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  [{variant}] {i + 1}/{len(all_ids)} series ({elapsed:.1f}s elapsed, "
                  f"{elapsed / (i + 1) * len(all_ids):.0f}s projected total)")

    feats = pd.concat(frames, keys=all_ids, names=["id", "time"])
    y_sub = y.loc[y.index.get_level_values("id").isin(all_ids)]
    data = feats.join(y_sub, how="inner")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{sample_n}" if sample_n else ""
    out_path = CACHE_DIR / f"features_{variant}{suffix}.parquet"
    data.to_parquet(out_path)
    elapsed = time.perf_counter() - t0
    print(f"[{variant}] Built {data.shape} in {elapsed:.1f}s -> {out_path}")


if __name__ == "__main__":
    variant = sys.argv[1]
    sample_n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(variant, sample_n)

"""Build the Stage-6 orthogonal feature caches, one parquet per family
(orthogonal/cache/<family>.parquet, indexed (id, time) like every other
cache). Parallel over series; chunks are spilled to disk so the parent
never holds all ~250 columns x 5M rows at once.

Run: python -m orthogonal.build_cache [sample_n] [n_procs]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orthogonal.features import FAMILIES, series_features  # noqa: E402
from pseudo_null.safety_checks import check_feature_matrix  # noqa: E402
from whitening.model import build_whitening_stream_full, historical_whitening_fit  # noqa: E402

OUT = Path("orthogonal/cache")
CHUNK = 500
_SERIES = {}


_FAMS = FAMILIES


def _work(sid):
    hist, online, times = _SERIES[sid]
    fit = historical_whitening_fit(hist)
    z_on, _ = build_whitening_stream_full(online, fit)
    feats = series_features(hist, online, fit["z_pit_hist"], z_on, families=_FAMS)
    idx = pd.MultiIndex.from_arrays([np.full(len(times), sid), times], names=["id", "time"])
    return {fam: pd.DataFrame(cols, index=idx) for fam, cols in feats.items()}


def main(sample_n=None, n_procs=28, families=FAMILIES):
    global _FAMS
    _FAMS = tuple(families)
    X = pd.read_parquet("Data/X_train.parquet")
    ids = pd.read_parquet("Data/y_train_index.parquet").index.values
    if sample_n:
        ids = np.random.default_rng(0).choice(ids, size=sample_n, replace=False)
    for sid, s in X[X.index.get_level_values("id").isin(ids)].groupby(level="id"):
        on = s[s.period == 2]
        _SERIES[sid] = (s.loc[s.period == 1, "value"].values, on["value"].values,
                        on.index.get_level_values("time").values)
    del X
    ids = [i for i in ids if i in _SERIES]

    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(n_procs) as pool:
        for c in range(0, len(ids), CHUNK):
            if all((tmp / f"{fam}_{c:06d}.parquet").exists() for fam in _FAMS):
                continue  # resume: chunk already spilled by an earlier run
            parts = pool.map(_work, ids[c: c + CHUNK], chunksize=4)
            for fam in _FAMS:
                pd.concat([p[fam] for p in parts]).to_parquet(tmp / f"{fam}_{c:06d}.parquet")
            done = min(c + CHUNK, len(ids))
            el = time.time() - t0
            print(f"  {done}/{len(ids)} series  {el:.0f}s  (proj {el / done * len(ids):.0f}s)", flush=True)

    suffix = f"_{sample_n}" if sample_n else ""
    for fam in _FAMS:
        files = sorted(tmp.glob(f"{fam}_*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
        check_feature_matrix(df, name=fam, raise_on_fail=False)
        df.to_parquet(OUT / f"{fam}{suffix}.parquet")
        for f in files:
            f.unlink()
        print(f"{fam}: {df.shape} -> {OUT / f'{fam}{suffix}.parquet'}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "0" else None,
         int(sys.argv[2]) if len(sys.argv) > 2 else 28,
         sys.argv[3].split(",") if len(sys.argv) > 3 else FAMILIES)

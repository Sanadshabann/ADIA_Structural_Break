"""Port step 1b: ExtraTrees retrain with a LEAN loader (~5GB peak instead of
~8GB). scripts/train_final_trees.py's pandas load()/join path was repeatedly
killed by the Windows-commit guard. Here every feature cache is read column-
block-wise straight into pre-allocated float32 train/val arrays; the caches'
(id, time) columns are asserted identical first, so this is equivalent to the
inner-join loader (same rows, same order, same feature_cols.json order).
Checks the model reproduces the saved Stage-6 ExtraTrees val predictions.
Run: python scripts/train_final_et.py"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_final_trees import OUT, export_et  # noqa: E402

CACHES = ["s1/cache/features_expanding_rescale.parquet", "bocpd/cache/scores.parquet",
          "whitening/cache/features.parquet", "orthogonal/cache/ssa.parquet",
          "orthogonal/cache/rocket.parquet", "orthogonal/cache/cplx.parquet"]


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    cols = json.loads((OUT / "feature_cols.json").read_text())
    key = pq.read_table(CACHES[0], columns=["id", "time"])
    ids, tm = key["id"].to_numpy(), key["time"].to_numpy()
    for c in CACHES[1:]:
        k = pq.read_table(c, columns=["id", "time"])
        assert np.array_equal(k["id"].to_numpy(), ids) and np.array_equal(k["time"].to_numpy(), tm), c
    del key
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    vm = np.isin(ids, val_ids)
    tr = ~vm
    # rel_t / log_rel_t exactly as scripts.learning_curve_and_weighting.load()
    first = np.r_[True, ids[1:] != ids[:-1]]
    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(ids)), 0))
    rel = (tm - tm[grp_start]).astype(np.float64)
    derived = {"rel_t": rel, "log_rel_t": np.log1p(rel)}
    where = {}
    for c in CACHES:
        for name in pq.read_schema(c).names:
            where.setdefault(name, c)
    Xtr = np.empty((int(tr.sum()), len(cols)), np.float32)
    Xva = np.empty((int(vm.sum()), len(cols)), np.float32)
    by_cache = {}
    for j, name in enumerate(cols):
        by_cache.setdefault(where.get(name, "derived"), []).append((j, name))
    for c, items in by_cache.items():
        if c == "derived":
            for j, name in items:
                a = derived[name].astype(np.float32)
                Xtr[:, j], Xva[:, j] = a[tr], a[vm]
            continue
        tbl = pq.read_table(c, columns=[n for _, n in items])
        for j, name in items:
            a = tbl[name].to_numpy().astype(np.float32)
            Xtr[:, j], Xva[:, j] = a[tr], a[vm]
        del tbl
        gc.collect()
    tgt = pq.read_table(CACHES[0], columns=["target"])["target"].to_numpy().astype(np.int8)
    ytr = tgt[tr]
    ref_rows = np.load(OUT / "val_X_first2000rows.npy")
    assert np.array_equal(ref_rows, Xva[:2000]), "lean loader rows differ from the join loader"
    log(f"lean X built and matches the join loader: train {Xtr.shape}, val {Xva.shape}")
    m = ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=4, max_samples=0.5, bootstrap=True,
                             random_state=0)
    m.fit(Xtr, ytr)
    export_et(m)
    p = m.predict_proba(Xva)[:, 1]
    np.save(OUT / "et_val_first2000_sklearn.npy", p[:2000])
    import pandas as pd
    ref = pd.read_parquet("artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet")["new_ExtraTrees"].to_numpy()
    log(f"et val max|diff| vs saved Stage-6 preds {np.abs(p - ref).max():.2e}")


if __name__ == "__main__":
    main()

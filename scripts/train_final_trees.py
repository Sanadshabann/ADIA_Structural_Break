"""Port step 1: retrain and SAVE the Stage-6 tree learners (the research runs
only saved val predictions) on base-39 + ssa+rocket+cplx (177 cols), same
canonical 8000-series train split and hyperparameters as
scripts/stage6_ensemble.py, and verify they reproduce the saved val preds.

Saves to artifacts/final/:
  xgb.json          XGBoost booster
  cat.cbm           CatBoost model
  et_trees.npz      ExtraTrees flattened (feature, threshold, left, right,
                    p1 leaf value, tree offsets) for a fast pure-numpy
                    single-row predictor (sklearn predict_proba is ~4ms/row)
  feature_cols.json exact column order

Run: python scripts/train_final_trees.py
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_orthogonal_families import BASE_COLS, PARAMS  # noqa: E402
from scripts.learning_curve_and_weighting import load  # noqa: E402
from scripts.stage65 import Val, profile  # noqa: E402

OUT = Path("artifacts/final")
FAMS = ("ssa", "rocket", "cplx")


def export_et(m):
    feats, thr, left, right, val, offs = [], [], [], [], [], [0]
    for est in m.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        p1 = v[:, 1] / v.sum(axis=1)
        feats.append(t.feature.astype(np.int32))
        thr.append(t.threshold.astype(np.float64))
        left.append(t.children_left.astype(np.int32))
        right.append(t.children_right.astype(np.int32))
        val.append(p1.astype(np.float64))
        offs.append(offs[-1] + t.node_count)
    np.savez(OUT / "et_trees.npz", feature=np.concatenate(feats), threshold=np.concatenate(thr),
             left=np.concatenate(left), right=np.concatenate(right), p1=np.concatenate(val),
             offsets=np.array(offs, dtype=np.int64))


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    V = Val()
    ids = data.index.get_level_values("id")
    vm = ids.isin(V.index.get_level_values("id").unique())
    assert data.index[vm].equals(V.index)
    tr = ~vm
    fam_cols = [[c for c in pq.read_schema(f"orthogonal/cache/{f}.parquet").names if c not in ("id", "time")]
                for f in FAMS]
    cols = BASE_COLS + [c for fc in fam_cols for c in fc]
    (OUT / "feature_cols.json").write_text(json.dumps(cols))
    Xtr = np.empty((int(tr.sum()), len(cols)), np.float32)
    Xva = np.empty((int(vm.sum()), len(cols)), np.float32)
    c0 = 0

    def put(a):
        nonlocal c0
        Xtr[:, c0:c0 + a.shape[1]] = a[tr]
        Xva[:, c0:c0 + a.shape[1]] = a[vm]
        c0 += a.shape[1]

    put(data[BASE_COLS].to_numpy(np.float32))
    ytr = data["target"].to_numpy(np.int8)[tr]
    index = data.index
    del data
    gc.collect()
    for f, fc in zip(FAMS, fam_cols):
        df = pd.read_parquet(f"orthogonal/cache/{f}.parquet", columns=fc)
        if not df.index.equals(index):
            df = df.reindex(index)
        put(df.to_numpy(np.float32))
        del df
        gc.collect()
    assert c0 == len(cols)
    np.save(OUT / "val_X_first2000rows.npy", Xva[:2000])  # for predictor equivalence tests
    log(f"{len(cols)} cols; train {Xtr.shape}")

    ref = pd.read_parquet("artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet")
    et_only = "--et-only" in sys.argv  # xgb/cat already saved; fresh process keeps ET's peak memory low
    if et_only:
        return fit_et(Xtr, ytr, Xva, V, ref, log)
    dtr = xgb.QuantileDMatrix(Xtr, label=ytr)
    bst = xgb.train({**PARAMS, "seed": 0}, dtr, num_boost_round=200)
    bst.save_model(str(OUT / "xgb.json"))
    p = bst.inplace_predict(Xva)
    del dtr
    log(f"xgb val {profile(V, p)['ts_auc']:.4f}  max|diff| vs saved {np.abs(p - ref['new_xgb'].to_numpy()).max():.2e}")

    m = CatBoostClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, l2_leaf_reg=5, random_state=0,
                           verbose=False, thread_count=28)
    m.fit(Xtr, ytr)
    m.save_model(str(OUT / "cat.cbm"))
    p = m.predict_proba(Xva)[:, 1]
    del m
    log(f"cat val {profile(V, p)['ts_auc']:.4f}  max|diff| vs saved {np.abs(p - ref['new_CatBoost-deep'].to_numpy()).max():.2e}")

    fit_et(Xtr, ytr, Xva, V, ref, log)


def fit_et(Xtr, ytr, Xva, V, ref, log):
    m = ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=4, max_samples=0.5, bootstrap=True,
                             random_state=0)
    m.fit(Xtr, ytr)
    export_et(m)
    p = m.predict_proba(Xva)[:, 1]
    np.save(OUT / "et_val_first2000_sklearn.npy", p[:2000])
    log(f"et  val {profile(V, p)['ts_auc']:.4f}  max|diff| vs saved {np.abs(p - ref['new_ExtraTrees'].to_numpy()).max():.2e}")
    log("done")


if __name__ == "__main__":
    main()

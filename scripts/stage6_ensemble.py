"""Stage 6 step 3: does the orthogonal-block S1 gain survive into the full
research-best ensemble (Stage 0.75: XGB 0.1 + CatBoost-deep 0.4 +
ExtraTrees 0.2 + RandomForest 0.3, blended with S2 at alpha=0.90 ->
0.6260)?

Retrains the same 4 base learners, same configs, on base-39 + the chosen
orthogonal block, on the canonical Stage-0.75 split. Reports (a) each
learner vs its old 39-col score, (b) the 4-way at the OLD weights, (c) a
re-searched 4-way weight simplex + S2 alpha -- the old weights were also
tuned on this val set, so (c) vs 0.6260 is a like-for-like comparison.

Run: python scripts/stage6_ensemble.py [block, default ssa+rocket+cplx]
"""
import gc
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_orthogonal_families import BASE_COLS, PARAMS  # noqa: E402
from scripts.learning_curve_and_weighting import load  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

OLD_WEIGHTS = {"xgb": 0.1, "CatBoost-deep": 0.4, "ExtraTrees": 0.2, "RandomForest": 0.3}
OLD_S2_ALPHA = 0.90


def main(block, search=True):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)  # noqa: E731
    data = load()
    blk = pd.concat([pd.read_parquet(f"orthogonal/cache/{f}.parquet") for f in block.split("+")], axis=1)
    fcols = list(blk.columns)
    cols = BASE_COLS + fcols
    X = np.hstack([data[BASE_COLS].to_numpy(np.float32), blk.reindex(data.index).to_numpy(np.float32)])
    del blk
    y = data["target"].to_numpy(np.int8)

    old = pd.read_parquet("artifacts/ensemble_diversity_stage3_val_preds.parquet")
    s2 = pd.read_parquet("artifacts/meta_gru_base_val.parquet")["s2_score"]
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    ids = data.index.get_level_values("id")
    vm, tm = ids.isin(val_ids), ~ids.isin(val_ids)
    val_index = data.index[vm]
    assert old.index.equals(val_index), "val split / row order differs from the Stage-0.75 preds"
    Xtr, Xva, ytr = X[tm], X[vm], y[tm]
    del X
    gc.collect()
    target = old["target"]
    s2 = s2.reindex(val_index)
    auc = lambda s: ts_auc(pd.DataFrame({"score": np.asarray(s), "target": target.values}, index=val_index), "score")  # noqa: E731
    log(f"{len(cols)} cols ({len(fcols)} orthogonal: {block}); train {Xtr.shape}, val {Xva.shape}")

    new = {}
    dtr = xgb.QuantileDMatrix(Xtr, label=ytr)
    new["xgb"] = xgb.train({**PARAMS, "seed": 0}, dtr, num_boost_round=200).inplace_predict(Xva)
    del dtr
    log(f"xgb            {auc(old['xgb']):.4f} -> {auc(new['xgb']):.4f}")

    m = CatBoostClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, l2_leaf_reg=5,
                           random_state=0, verbose=False, thread_count=28)
    m.fit(Xtr, ytr)
    new["CatBoost-deep"] = m.predict_proba(Xva)[:, 1]
    del m
    log(f"CatBoost-deep  {auc(old['CatBoost-deep']):.4f} -> {auc(new['CatBoost-deep']):.4f}")

    m = ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=28, max_samples=0.5,
                             bootstrap=True, random_state=0)
    m.fit(Xtr, ytr)
    new["ExtraTrees"] = m.predict_proba(Xva)[:, 1]
    del m
    log(f"ExtraTrees     {auc(old['ExtraTrees']):.4f} -> {auc(new['ExtraTrees']):.4f}")

    m = RandomForestClassifier(n_estimators=150, max_depth=10, max_features="sqrt", min_samples_leaf=5,
                               n_jobs=28, max_samples=0.5, random_state=0)
    m.fit(Xtr, ytr)
    new["RandomForest"] = m.predict_proba(Xva)[:, 1]
    del m
    gc.collect()
    log(f"RandomForest   {auc(old['RandomForest']):.4f} -> {auc(new['RandomForest']):.4f}")

    out = pd.DataFrame({f"new_{k}": v for k, v in new.items()}, index=val_index)
    out["target"] = target.values
    out.to_parquet(f"artifacts/stage6_ensemble_val_preds_{block.replace('+', '_')}.parquet")

    def ens(src, w, a):
        s1 = sum(wk * np.asarray(src[k]) for k, wk in w.items())
        return a * s1 + (1 - a) * s2.values

    old_best = auc(ens(old, OLD_WEIGHTS, OLD_S2_ALPHA))
    log(f"OLD ensemble (old weights, a={OLD_S2_ALPHA}): {old_best:.4f}")
    for a in (0.8, 0.85, 0.9, 0.95, 1.0):
        log(f"NEW learners @ old weights, a={a}: {auc(ens(new, OLD_WEIGHTS, a)):.4f}")

    if not search:
        return
    names = list(new)
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=4) if abs(sum(w) - 1) < 1e-9]
    s1_best = max(grid, key=lambda w: auc(sum(wk * new[k] for k, wk in zip(names, w))))
    w_best = dict(zip(names, s1_best))
    log(f"NEW S1 4-way best weights {w_best}: {auc(ens(new, w_best, 1.0)):.4f}")
    res = {a: auc(ens(new, w_best, a)) for a in np.arange(0.7, 1.001, 0.05)}
    a_best = max(res, key=res.get)
    log(f"NEW full ensemble: a={a_best:.2f} -> {res[a_best]:.4f}   (old research best {old_best:.4f}, "
        f"delta {res[a_best] - old_best:+.4f})")


if __name__ == "__main__":
    # python scripts/stage6_ensemble.py [--no-search] block [block ...]  (runs blocks sequentially)
    args = [a for a in sys.argv[1:] if a != "--no-search"]
    for b in args or ["ssa+rocket+cplx"]:
        main(b, search="--no-search" not in sys.argv)
        gc.collect()

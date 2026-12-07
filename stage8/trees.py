"""Stage 8 Part I #3 / update Part G: frozen Stage-8 comparison embeddings (64-d)
as extra tree features on top of the Stage-6 feature set (base-39 +
ssa+rocket+cplx = 177 cols).

Same learners/configs as the 0.6316 ensemble (XGB / CatBoost-deep / ExtraTrees;
RandomForest has weight 0 in the retuned blend and is skipped), same canonical
split, frozen retuned weights (xgb .2 / cat .4 / ET .4) + S2 at alpha .95, so
the ONLY change vs 0.6316 is the added embedding columns.

Leakage note: embeddings from a FINE-TUNED model were trained on train-split
labels, so on training rows they are in-sample -- trees will over-trust them,
biasing this test AGAINST fine-tuned embeddings. Zero-shot embeddings are
label-free.

Run: python -m stage8.trees <emb tag> [emb tag ...]   (artifacts/stage8/emb_<tag>.parquet)
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_orthogonal_families import BASE_COLS, PARAMS  # noqa: E402
from scripts.learning_curve_and_weighting import load  # noqa: E402
from scripts.stage65 import Val, pairwise, profile  # noqa: E402

W = {"xgb": 0.2, "CatBoost-deep": 0.4, "ExtraTrees": 0.4}
OUT = Path("results/stage8_trees.json")


def run(tag):
    t0 = time.time()
    log = lambda m: print(f"[{tag} {time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    # Lean assembly (2026-09-29): the first version (pandas concat + hstack + slicing copies,
    # ~14GB peak) took the WSL VM down via Windows commit exhaustion. Fill pre-allocated
    # float32 train/val matrices one column block at a time instead (~9GB peak).
    data = load()
    V = Val()
    ids = data.index.get_level_values("id")
    vm = ids.isin(V.index.get_level_values("id").unique())
    assert data.index[vm].equals(V.index)
    tr = ~vm
    fams = ("ssa", "rocket", "cplx")
    import pyarrow.parquet as pq
    fam_cols = [[c for c in pq.read_schema(f"orthogonal/cache/{f}.parquet").names if c not in ("id", "time")]
                for f in fams]
    ecols = [c for c in pq.read_schema(f"artifacts/stage8/emb_{tag}.parquet").names if c.startswith("s8e_")]
    C = len(BASE_COLS) + sum(map(len, fam_cols)) + len(ecols)
    Xtr = np.empty((int(tr.sum()), C), np.float32)
    Xva = np.empty((int(vm.sum()), C), np.float32)
    c0 = 0

    def put(a):
        nonlocal c0
        Xtr[:, c0:c0 + a.shape[1]] = a[tr]
        Xva[:, c0:c0 + a.shape[1]] = a[vm]
        c0 += a.shape[1]

    put(data[BASE_COLS].to_numpy(np.float32))
    ytr = data["target"].to_numpy(np.int8)[tr]
    key = pd.MultiIndex.from_arrays([ids, data["rel_t"].to_numpy().astype(np.int64)])
    index = data.index
    del data
    gc.collect()
    for f in fams:
        df = pd.read_parquet(f"orthogonal/cache/{f}.parquet")
        if not df.index.equals(index):
            df = df.reindex(index)
        put(df.to_numpy(np.float32))
        del df
        gc.collect()
    emb = pd.read_parquet(f"artifacts/stage8/emb_{tag}.parquet", columns=["id", "rel_t"] + ecols)
    E = emb.set_index(["id", "rel_t"])[ecols].reindex(key).to_numpy(np.float32)
    del emb
    assert not np.isnan(E).any(), "embedding rows missing"
    put(E)
    del E
    gc.collect()
    assert c0 == C
    log(f"{Xtr.shape[1]} cols (+{len(ecols)} embedding); train {Xtr.shape}")
    s6 = pd.read_parquet("artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet")
    old = {k: s6[f"new_{k}"].to_numpy() for k in W}
    new = {}
    dtr = xgb.QuantileDMatrix(Xtr, label=ytr)
    new["xgb"] = xgb.train({**PARAMS, "seed": 0}, dtr, num_boost_round=200).inplace_predict(Xva)
    del dtr
    log(f"xgb {profile(V, old['xgb'])['ts_auc']:.4f} -> {profile(V, new['xgb'])['ts_auc']:.4f}")
    m = CatBoostClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, l2_leaf_reg=5, random_state=0,
                           verbose=False, thread_count=16)
    m.fit(Xtr, ytr)
    new["CatBoost-deep"] = m.predict_proba(Xva)[:, 1]
    del m
    log(f"cat {profile(V, old['CatBoost-deep'])['ts_auc']:.4f} -> {profile(V, new['CatBoost-deep'])['ts_auc']:.4f}")
    m = ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=8, max_samples=0.5, bootstrap=True,
                             random_state=0)
    m.fit(Xtr, ytr)
    new["ExtraTrees"] = m.predict_proba(Xva)[:, 1]
    del m, Xtr
    gc.collect()
    log(f"ET  {profile(V, old['ExtraTrees'])['ts_auc']:.4f} -> {profile(V, new['ExtraTrees'])['ts_auc']:.4f}")
    base = 0.95 * sum(w * old[k] for k, w in W.items()) + 0.05 * V.s2
    cand = 0.95 * sum(w * new[k] for k, w in W.items()) + 0.05 * V.s2
    b, c = profile(V, base)["ts_auc"], profile(V, cand)["ts_auc"]
    pw = pairwise(V, base, cand)["all"]
    log(f"ENSEMBLE 0.6316-config: {b:.4f} -> {c:.4f} ({c - b:+.4f})  net {pw['net']:+.5f} eff {pw['corrective_eff']:.3f}")
    pd.DataFrame({f"new_{k}": v for k, v in new.items()}, index=V.index).to_parquet(
        f"artifacts/stage8/trees_emb_{tag}_val_preds.parquet")
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[tag] = {"base": b, "with_emb": c, "delta": c - b, "pairwise": pw,
                "learners": {k: [profile(V, old[k])["ts_auc"], profile(V, new[k])["ts_auc"]] for k in W}}
    OUT.write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)
        gc.collect()

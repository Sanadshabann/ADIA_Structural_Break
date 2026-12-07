"""End-to-end check of the v4 submission (model/structural_break.py):
1. FastET vs sklearn predict_proba on 2000 saved val rows.
2. infer() driven exactly like the platform (single-pass generators, one score
   per point) on N canonical-val series; every score compared with the offline
   composite built from the verified saved predictions:
     0.75 * (0.95 * (0.2 xgb + 0.4 cat + 0.4 et) + 0.05 * s2) + 0.25 * mean(stage-8 fp32)
3. TS-AUC of both on that subset, per-point latency, determinism on a rerun.
Run: python scripts/verify_final_pipeline.py [n_series]"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.fast_et import FastET  # noqa: E402
from model.structural_break import BUNDLE, infer  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

S8 = ["ft_pre_no_hardneg", "ft_pre_no_hardneg_seed1", "ft_pre_no_hardneg_seed2"]


def offline_composite():
    s6 = pd.read_parquet("artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet")
    s2 = pd.read_parquet("artifacts/meta_gru_base_val.parquet")["s2_score"].reindex(s6.index)
    s1 = 0.2 * s6["new_xgb"] + 0.4 * s6["new_CatBoost-deep"] + 0.4 * s6["new_ExtraTrees"]
    tt = s6.index.get_level_values("time").to_numpy()
    rel = tt - pd.Series(tt, index=s6.index).groupby(level="id").transform("min").to_numpy()
    key = pd.MultiIndex.from_arrays([s6.index.get_level_values("id"), rel])
    s8 = sum(pd.read_parquet(f"artifacts/stage8/{t}_fp32.parquet").set_index(["id", "rel_t"])["score"]
             .reindex(key).to_numpy() for t in S8) / len(S8)
    comp = 0.75 * (0.95 * s1 + 0.05 * s2) + 0.25 * s8
    return pd.DataFrame({"offline": comp.to_numpy(), "target": s6["target"].to_numpy()}, index=s6.index)


def run(ids, X):
    def datasets():
        for sid in ids:
            s = X.loc[sid]
            hist = s.loc[s.period == 1, "value"]
            vals = s.loc[s.period == 2, "value"].tolist()

            def gen(v=vals):
                yield from v
            yield hist, gen()
    g = infer(datasets(), BUNDLE)
    next(g)
    out, t0 = [], time.perf_counter()
    for sc in g:
        out.append(sc)
    return np.array(out), time.perf_counter() - t0


def main(n=20):
    et = FastET(Path(BUNDLE) / "et_trees.npz")
    Xv = np.load("artifacts/final/val_X_first2000rows.npy")
    sk = np.load("artifacts/final/et_val_first2000_sklearn.npy")
    fe = np.array([et.predict(r) for r in Xv])
    print(f"FastET vs sklearn: max |diff| {np.abs(fe - sk).max():.2e}", flush=True)

    comp = offline_composite()
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    ids = [int(i) for i in np.random.default_rng(2).choice(val_ids, n, replace=False)]
    X = pd.read_parquet("Data/X_train.parquet", filters=[("id", "in", ids)])
    scores, secs = run(ids, X)
    sub = comp.loc[ids]
    assert len(scores) == len(sub), (len(scores), len(sub))
    d = np.abs(scores - sub["offline"].to_numpy())
    print(f"{n} series / {len(scores)} points: |stream - offline| max {d.max():.2e} mean {d.mean():.2e}; "
          f"latency {secs / len(scores) * 1e3:.2f} ms/pt -> {secs / len(scores) * 5e6 / 3600:.1f} h for 5M pts "
          f"(single process)", flush=True)
    df = sub.assign(stream=scores)
    print(f"TS-AUC on subset: stream {ts_auc(df, 'stream'):.4f} vs offline {ts_auc(df, 'offline'):.4f}", flush=True)
    s2, _ = run(ids[:4], X)
    print(f"determinism rerun (4 series): max |diff| {np.abs(s2 - scores[:len(s2)]).max():.2e}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)

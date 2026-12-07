"""Research Stage 6 evaluation: each orthogonal family (orthogonal/cache/)
added as ONE block to the frozen 39-feature S1 XGBoost, never
concatenated at this stage. 3 seeds per arm (baseline and each family) so
a delta is judged against seed noise, not a single draw.

Reports per family: full-scale TS-AUC delta (per seed + mean), gain-
importance share of the block, max |Spearman| of each block column vs
the 39 base columns, mean ranking error by break-age bin, and per-series
ranking error on Stage 1's high-detectability-but-baseline-failure set
(overall_detect_score >= 0.70 & err_baseline >= 0.55, the make_plots.py
definition).

Run: python scripts/eval_orthogonal_families.py [family ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orthogonal.features import FAMILIES  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402
from scripts.learning_curve_and_weighting import load  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from s1.features import FAMILIES as S1_FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

SEEDS = (0, 1, 2)
BASE_COLS = [c for fam in S1_FAMILIES.values() for c in fam] + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
AGE_BINS = [("pos_age_0-15", 0, 16), ("pos_age_16-63", 16, 64),
            ("pos_age_64-255", 64, 256), ("pos_age_256+", 256, 10 ** 9)]
OUT_PREDS = "artifacts/stage6_orthogonal_val_preds.parquet"
OUT_JSON = "results/stage6_orthogonal.json"


PARAMS = dict(objective="binary:logistic", eta=0.05, max_depth=5, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", device="cuda", eval_metric="logloss")


def fit_predict(dtrain, Xva, cols, seed):
    """Native-API equivalent of the XGBClassifier config used throughout
    (n_estimators=200 etc.). Takes a prebuilt QuantileDMatrix + float32 val
    array: the pandas-slice path peaked near the 24GB WSL limit on the
    108-col combination arm and took the whole VM down."""
    bst = xgb.train({**PARAMS, "seed": seed}, dtrain, num_boost_round=200)
    gain = pd.Series(bst.get_score(importance_type="total_gain"))
    gain.index = [cols[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k for k in gain.index]
    gain = gain.reindex(cols).fillna(0.0)
    return bst.inplace_predict(Xva), gain


def build_arrays(Xb, blk, index, train_mask, val_mask, y):
    """Float32 train/val arrays built once per arm, intermediates freed eagerly."""
    X = Xb if blk is None else np.hstack([Xb, blk.reindex(index).to_numpy(np.float32)])
    Xtr, Xva = X[train_mask], X[val_mask]
    del X
    dtrain = xgb.QuantileDMatrix(Xtr, label=y[train_mask])
    del Xtr
    return dtrain, Xva


def age_report(val, score):
    d = val[["target", "rel_t", "since_break"]].copy()
    d["score"] = score
    d["err"] = ranking_errors(d, "score").values
    has_break = d.groupby(level="id")["target"].transform("max") == 1
    rep = {
        "neg_no_break_series": d.loc[~has_break, "err"].mean(),
        "neg_pre_break": d.loc[has_break & (d["target"] == 0), "err"].mean(),
    }
    for name, lo, hi in AGE_BINS:
        m = (d["target"] == 1) & (d["since_break"] >= lo) & (d["since_break"] < hi)
        rep[name] = d.loc[m, "err"].mean()
    per_series = d.groupby(level="id")["err"].mean()
    return rep, per_series


def main(families):
    t0 = time.time()
    data = load()
    ids = data.index.get_level_values("id")
    all_ids = ids.unique().values
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(all_ids, groups=all_ids))
    train_mask, val_mask = ids.isin(all_ids[tr]), ids.isin(all_ids[va])

    stage1 = pd.read_parquet("artifacts/intrinsic_detectability_matrix_scored.parquet")
    hf_ids = stage1.index[(stage1["overall_detect_score"] >= 0.70) & (stage1["err_baseline"] >= 0.55)]
    hf_ids = hf_ids[np.isin(hf_ids, all_ids[va])]
    print(f"Stage-1 high-detect/baseline-fail series in val: {len(hf_ids)}", flush=True)

    val_base = data.loc[val_mask]
    preds = pd.DataFrame({"target": val_base["target"]}, index=val_base.index)
    results = {}
    if Path(OUT_JSON).exists() and Path(OUT_PREDS).exists():  # resume an interrupted run
        results = json.loads(Path(OUT_JSON).read_text())
        prev = pd.read_parquet(OUT_PREDS)
        preds = preds.join(prev.drop(columns="target"))
        print(f"resuming: already have {list(results)}", flush=True)

    y = data["target"].to_numpy(np.float32)
    Xb = data[BASE_COLS].to_numpy(np.float32)

    def run_arm(name, blk, cols):
        dtrain, Xva = build_arrays(Xb, blk, data.index, train_mask, val_mask, y)
        aucs, gains = [], []
        for seed in SEEDS:
            p, g = fit_predict(dtrain, Xva, cols, seed)
            preds[f"{name}_s{seed}"] = p
            aucs.append(ts_auc(preds[["target"]].assign(score=p), "score"))
            gains.append(g)
            print(f"  {name:10s} seed={seed} TS-AUC={aucs[-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        seed_mean = preds[[f"{name}_s{s}" for s in SEEDS]].mean(axis=1)
        return aucs, sum(gains) / len(gains), seed_mean, Xva

    if "base" in results:
        base_aucs = results["base"]["aucs"]
    else:
        print("=== baseline (39 cols) ===", flush=True)
        base_aucs, _, base_mean, _ = run_arm("base", None, BASE_COLS)
        base_age, base_ps = age_report(val_base, base_mean)
        results["base"] = {"aucs": base_aucs, "mean": float(np.mean(base_aucs)),
                           "seedavg_auc": ts_auc(preds[["target"]].assign(score=base_mean), "score"),
                           "age": base_age, "hf_err": float(base_ps.reindex(hf_ids).mean())}

    for fam in [f for f in families if f not in results]:
        # "ssa+spec" = combination arm (Stage-6 step 2, only once a single family passes)
        blk = pd.concat([pd.read_parquet(f"orthogonal/cache/{f}.parquet") for f in fam.split("+")], axis=1)
        fcols = list(blk.columns)
        assert blk.index.isin(data.index).all() and len(blk) == len(data), (fam, len(blk), len(data))
        print(f"=== {fam} (+{len(fcols)} cols) ===", flush=True)
        aucs, gain, fmean, Xva = run_arm(fam, blk, BASE_COLS + fcols)
        del blk
        age, ps = age_report(val_base, fmean)

        rows = np.random.default_rng(0).choice(len(Xva), 200_000, replace=False)
        samp = pd.DataFrame(Xva[rows], columns=BASE_COLS + fcols).rank()
        del Xva
        corr = samp.corr().loc[fcols, BASE_COLS].abs()
        max_corr = corr.max(axis=1)
        top_gain = (gain[fcols] / gain.sum()).sort_values(ascending=False)

        deltas = [a - b for a, b in zip(aucs, base_aucs)]
        results[fam] = {
            "n_cols": len(fcols), "aucs": aucs, "deltas": deltas, "mean_delta": float(np.mean(deltas)),
            "seedavg_auc": ts_auc(preds[["target"]].assign(score=fmean), "score"),
            "gain_share": float(gain[fcols].sum() / gain.sum()),
            "top_cols": {k: float(v) for k, v in top_gain.head(8).items()},
            "max_abs_spearman_median": float(max_corr.median()),
            "max_abs_spearman_top_cols": {k: float(max_corr[k]) for k in top_gain.head(8).index},
            "age": age, "hf_err": float(ps.reindex(hf_ids).mean()),
        }
        r = results[fam]
        print(f"  -> mean delta {r['mean_delta']:+.4f}  per-seed {[f'{x:+.4f}' for x in deltas]}  "
              f"gain_share={r['gain_share']:.3f}  med max|rho|={r['max_abs_spearman_median']:.2f}  "
              f"hf_err {results['base']['hf_err']:.3f}->{r['hf_err']:.3f}", flush=True)
        del samp
        preds.to_parquet(OUT_PREDS)
        Path(OUT_JSON).write_text(json.dumps(results, indent=2, default=float))

    print("\n=== age-bin mean ranking error (seed-avg preds) ===")
    print(pd.DataFrame({k: v["age"] for k, v in results.items()}).round(4).to_string())
    print(f"saved -> {OUT_PREDS}, {OUT_JSON}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(FAMILIES))

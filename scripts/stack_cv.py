"""Stage 9C prototype: learned stacking of component scores vs the fixed blend.

Meta-features per (series, step): XGB / CatBoost / ExtraTrees (Stage-6 177 feats),
S2 GRU, the 3 Stage-8 no-replay encoders (fp32), their mean, rel_t, log1p(rel_t).
Meta-model: shallow XGBoost (logistic). Honest estimate: 5-fold series-level CV
on the canonical val set (fit on 4 folds, predict the 5th), pooled OOF TS-AUC,
compared with the fixed 0.6435 blend on the same rows.
Run: python scripts/stack_cv.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.stage65 import Val, profile  # noqa: E402
from scripts.stage75_gated import Sub  # noqa: E402

S8 = ["ft_pre_no_hardneg", "ft_pre_no_hardneg_seed1", "ft_pre_no_hardneg_seed2"]


def main():
    V = Val()
    s6 = pd.read_parquet("artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet")
    assert s6.index.equals(V.index)
    key = pd.MultiIndex.from_arrays([V.index.get_level_values("id"), V.rel])
    s8 = [pd.read_parquet(f"artifacts/stage8/{t}_fp32.parquet").set_index(["id", "rel_t"])["score"].reindex(key)
          .to_numpy() for t in S8]
    F = pd.DataFrame({"xgb": s6["new_xgb"].to_numpy(), "cat": s6["new_CatBoost-deep"].to_numpy(),
                      "et": s6["new_ExtraTrees"].to_numpy(), "s2": V.s2,
                      "s8a": s8[0], "s8b": s8[1], "s8c": s8[2], "s8m": np.mean(s8, 0),
                      "rel": V.rel.astype(float), "lrel": np.log1p(V.rel)})
    fixed = 0.75 * (0.95 * (0.2 * F.xgb + 0.4 * F.cat + 0.4 * F.et) + 0.05 * F.s2) + 0.25 * F.s8m
    sid = V.index.get_level_values("id").to_numpy()
    ids = np.unique(sid)
    fold = {s: i % 5 for i, s in enumerate(np.random.default_rng(0).permutation(ids))}
    f = np.array([fold[s] for s in sid])
    y = V.y
    variants = {
        "meta_all": ["xgb", "cat", "et", "s2", "s8a", "s8b", "s8c", "rel", "lrel"],
        "meta_noTime": ["xgb", "cat", "et", "s2", "s8a", "s8b", "s8c"],
        "meta_compact": ["xgb", "cat", "et", "s2", "s8m", "lrel"],
    }
    for name, cols in variants.items():
        oof = np.zeros(len(F))
        for k in range(5):
            tr, te = f != k, f == k
            m = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=1.0, min_child_weight=50, tree_method="hist", random_state=0)
            m.fit(F.loc[tr, cols], y[tr])
            oof[te] = m.predict_proba(F.loc[te, cols])[:, 1]
        per = [profile(Sub(f == k), oof)["ts_auc"] - profile(Sub(f == k), fixed.to_numpy())["ts_auc"] for k in range(5)]
        print(f"{name:14s} OOF TS-AUC {profile(V, oof)['ts_auc']:.4f} vs fixed blend {profile(V, fixed.to_numpy())['ts_auc']:.4f}"
              f"  per-fold delta {[round(d, 4) for d in per]}", flush=True)


if __name__ == "__main__":
    main()

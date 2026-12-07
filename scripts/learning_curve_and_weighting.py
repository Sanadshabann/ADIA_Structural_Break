"""Research Stage 5 diagnostic: is S1 data-limited, and is its training
objective misaligned with TS-AUC?

(1) Learning curve: the SAME 39-feature XGBoost (0.6211 config) trained on
    12.5/25/50/100% of the train-fold series, scored on the fixed 2000-series
    val split. A still-steep slope at 100% means more (augmented / 2025-
    edition) training series is the lever; a flat one closes that door.
(2) Row weighting at 100% data (never tried -- every model so far used
    uniform row weights):
    - ts_balanced: per-rel_t class balancing (pos rows weighted by n_neg(t),
      neg rows by n_pos(t), then normalised) -- the pointwise surrogate of
      TS-AUC's pair counting.
    - fresh_ramp_k: positive rows with 0 <= t - tau < k ramp linearly from
      1/k to 1 -- rows right after a break are near-undetectable label noise.
Same split/seed as scripts/test_alt_models_full.py, so the uniform/100%
row should reproduce ~0.6211 (GPU hist may differ slightly; the in-script
baseline is the comparison anchor, not the historical number)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
OUT = "artifacts/stage5_learning_curve_val_preds.parquet" if "--skip-curve" not in sys.argv else "artifacts/stage5_fresh_ramp_val_preds.parquet"


def load():
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])
    # rel_t of first positive row per series = tau (NaN for no-break series)
    first_pos = data["rel_t"].where(data["target"] == 1).groupby(level="id").transform("min")
    data["since_break"] = data["rel_t"] - first_pos  # NaN for negatives
    return data


def weights_ts_balanced(df):
    y = df["target"].to_numpy()
    g = df.groupby("rel_t")["target"]
    n_pos = g.transform("sum").to_numpy()
    n_all = g.transform("size").to_numpy()
    n_neg = n_all - n_pos
    w = np.where(y == 1, n_neg, n_pos).astype(np.float64)
    return w / w.mean()


def weights_fresh_ramp(df, k):
    sb = df["since_break"].to_numpy()
    w = np.ones(len(df))
    fresh = (df["target"].to_numpy() == 1) & (sb >= 0) & (sb < k)
    w[fresh] = (sb[fresh] + 1.0) / k
    return w / w.mean()


def fit_predict(train, val, cols, w=None):
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", device="cuda", eval_metric="logloss",
    )
    model.fit(train[cols], train["target"], sample_weight=w)
    return model.predict_proba(val[cols])[:, 1]


def main():
    t0 = time.time()
    data = load()
    print(f"loaded {data.shape} in {time.time() - t0:.0f}s", flush=True)

    all_ids = data.index.get_level_values("id").unique().values
    tr_idx, va_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[tr_idx], all_ids[va_idx]
    cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)

    ids = data.index.get_level_values("id")
    val = data[ids.isin(val_ids)]
    out = pd.DataFrame({"target": val["target"]}, index=val.index)
    results = []

    def record(name, n_series, score):
        out[name] = score
        auc = ts_auc(out[["target"]].assign(score=score), "score")
        results.append((name, n_series, auc))
        print(f"  {name:28s} n_train_series={n_series:5d}  TS-AUC={auc:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(train_ids)
    fracs = [] if "--skip-curve" in sys.argv else [0.125, 0.25, 0.5, 1.0]
    print("=== learning curve (uniform weights) ===", flush=True)
    for frac in fracs:
        sub_ids = perm[: int(round(frac * len(perm)))]
        train = data[ids.isin(sub_ids)]
        record(f"uniform_frac{frac}", len(sub_ids), fit_predict(train, val, cols))

    print("=== row weighting (100% data) ===", flush=True)
    train = data[ids.isin(train_ids)]
    if "--skip-curve" not in sys.argv:
        record("ts_balanced", len(train_ids), fit_predict(train, val, cols, weights_ts_balanced(train)))
    for k in [8, 32, 128]:
        record(f"fresh_ramp_{k}", len(train_ids), fit_predict(train, val, cols, weights_fresh_ramp(train, k)))

    out.to_parquet(OUT)
    print("\n=== summary ===")
    for name, n, auc in results:
        print(f"{name:28s} {n:5d}  {auc:.4f}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()

"""Phase 1 -- generates pseudo-online runs from guaranteed-clean history
and scores them with the CURRENT FROZEN detector, causally, with all
per-series preprocessing refit from pseudo_history only. Scoped to
S1 (XGBoost) ALONE for this validity gate: S1 dominates every blend
weight found this session (0.7-0.9), and it is what `_series_features`
already gives us directly and efficiently; GRU/blend pseudo-scoring is
deferred to Phase 2/3 and ONLY if this gate passes (a documented scope
decision, not an oversight -- see docs/pseudo_null_calibration.md).

Cutpoints: for each series' full clean history (length L), the LAST
4*H points are split into 4 non-overlapping H-length pseudo-online
blocks (k=0 nearest the real online boundary, k=3 furthest), each
preceded by pseudo_history = everything before that block. No future
values, no final online length, no running maxima -- pseudo_history is
always a strict prefix of the real history.

Run: python -m pseudo_null.generate
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.s1_training import _series_features, FEATURE_COLS  # noqa: E402
from pseudo_null.safety_checks import check_feature_matrix  # noqa: E402

DATA = "Data"
H = 128
N_CUTS = 4
MIN_HIST = N_CUTS * H + 50
SEED = 0


def make_pseudo_runs(hist: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Returns [(k, pseudo_history, pseudo_online), ...]."""
    L = len(hist)
    if L < MIN_HIST:
        return []
    runs = []
    for k in range(N_CUTS):
        end = L - k * H
        start = end - H
        pseudo_online = hist[start:end]
        pseudo_history = hist[:start]
        runs.append((k, pseudo_history, pseudo_online))
    return runs


def train_frozen_s1():
    """Retrains S1 XGBoost deterministically on the standard train split
    -- identical hyperparameters/data/seed to the existing frozen
    baseline, so this IS that same model (verified against
    artifacts/meta_gru_base_val.parquet's s1_score below)."""
    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    from s1.features import FAMILIES
    from whitening.features import FEATURE_COLS as WHITEN_COLS

    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    all_ids = data.index.get_level_values("id").unique().values
    train_ids = np.array([i for i in all_ids if i not in set(val_ids)])
    train_mask = data.index.get_level_values("id").isin(train_ids)

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)
    assert feature_cols == FEATURE_COLS, "feature column order mismatch with model.s1_training.FEATURE_COLS"

    clf = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                             tree_method="hist", eval_metric="logloss")
    clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    return clf, val_ids


def main(limit_series: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    print("training frozen S1 (deterministic, matches the existing frozen baseline)...")
    clf, val_ids = train_frozen_s1()
    # sanity check against the existing frozen artifact
    ref = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    ref_sid = val_ids[0]
    s = X.loc[ref_sid]
    hist0, online0 = s.loc[s.period == 1, "value"].values, s.loc[s.period == 2, "value"].values
    check_df = _series_features(hist0, online0)
    my_score = clf.predict_proba(check_df[FEATURE_COLS])[:, 1]
    ref_score = ref.loc[ref_sid, "s1_score"].values
    max_diff = np.max(np.abs(my_score - ref_score))
    print(f"  sanity check vs frozen artifact (series {ref_sid}): max_abs_diff={max_diff:.6f} "
          f"({'OK' if max_diff < 1e-6 else 'MISMATCH -- investigate before trusting anything downstream'})")

    ids = val_ids if limit_series is None else val_ids[:limit_series]
    print(f"\ngenerating pseudo-runs for {len(ids)} series (H={H}, {N_CUTS} cuts each)...")

    t0 = time.perf_counter()
    all_feat_frames = []
    rows_meta = []
    n_skipped = 0
    for i, sid in enumerate(ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        runs = make_pseudo_runs(hist)
        if not runs:
            n_skipped += 1
            continue
        for k, pseudo_hist, pseudo_online in runs:
            feat_df = _series_features(pseudo_hist, pseudo_online)
            feat_df.index = pd.RangeIndex(H)  # pseudo-time t = 0..H-1
            all_feat_frames.append(feat_df)
            rows_meta.append((sid, k, H))
        if (i + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i+1}/{len(ids)} ({elapsed:.1f}s, {elapsed/(i+1)*len(ids):.0f}s projected)", flush=True)

    print(f"skipped {n_skipped} series (history too short for {N_CUTS}x{H} cuts)")
    keys = [(sid, k) for sid, k, _ in rows_meta]
    full_feat = pd.concat(all_feat_frames, keys=keys, names=["id", "cut", "t"])

    check_feature_matrix(full_feat[FEATURE_COLS], name="pseudo_run_features")

    print("\nscoring all pseudo-runs with the frozen S1 model...")
    full_feat["pseudo_score"] = clf.predict_proba(full_feat[FEATURE_COLS])[:, 1]

    out = full_feat[["pseudo_score"]].reset_index()
    out_path = Path("artifacts/pseudo_null_trajectories.parquet")
    out.to_parquet(out_path)
    print(f"\nBuilt {out.shape} pseudo-run trajectory rows in {time.perf_counter()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)

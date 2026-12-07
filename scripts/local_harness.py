"""Local test harness mimicking the platform's streaming contract end to end:
train() on a train split, infer() one point at a time on a held-out split
(no lookahead), score with the exact TS-AUC metric, and check determinism.

Run from the project root: python -m scripts.local_harness
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.structural_break import infer, train  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
MODEL_DIR = "artifacts/model_v1"
DETERMINISM_TOLERANCE = 1e-8


def make_train_datasets(ids, X, y):
    """Yields (x_historical, x_online, y_online) -- x_online/y_online as plain
    lists here since train() is explicitly allowed to consume them more than
    once (unlike infer())."""
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].tolist()
        online = s.loc[s.period == 2, "value"].tolist()
        labels = y.loc[sid, "target"].tolist()
        yield hist, online, labels


def make_infer_datasets(ids, X):
    """x_online is a genuine single-pass generator -- structurally cannot be
    re-read, mirroring "the online segment cannot be read twice"."""
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].tolist()
        online_vals = s.loc[s.period == 2, "value"].tolist()

        def online_gen(vals=online_vals):
            for v in vals:
                yield v

        yield hist, online_gen()


def run_infer(ids, X, model_dir):
    """Drives infer() exactly as the platform would: repeated next() calls,
    one point consumed and one score produced per call."""
    gen = infer(make_infer_datasets(ids, X), model_dir)
    next(gen)  # readiness signal

    scores = []
    t0 = time.perf_counter()
    for score in gen:
        scores.append(score)
    elapsed = time.perf_counter() - t0

    # Reconstruct the (id, time) index in the exact order infer() produced scores.
    online = X[X.period == 2]
    idx = online.loc[ids].index
    assert len(idx) == len(scores), (len(idx), len(scores))
    return pd.Series(scores, index=idx, name="score"), elapsed


def main(sample_n: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(0)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)
        X = X.loc[X.index.get_level_values("id").isin(all_ids)]
        y = y.loc[y.index.get_level_values("id").isin(all_ids)]
        y_index = y_index.loc[all_ids]
    train_ids, val_ids = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(
            all_ids, groups=all_ids
        )
    )
    train_ids, val_ids = all_ids[train_ids], all_ids[val_ids]
    print(f"train ids: {len(train_ids)}, val ids: {len(val_ids)}")

    print("\n[1/4] Training via train()...")
    t0 = time.perf_counter()
    train(make_train_datasets(train_ids, X, y), MODEL_DIR)
    print(f"  done in {time.perf_counter() - t0:.1f}s -> {MODEL_DIR}/model.joblib")

    print("\n[2/4] Running infer() one point at a time on the held-out split...")
    scores, elapsed = run_infer(val_ids, X, MODEL_DIR)
    n_points = len(scores)
    print(f"  {n_points} points in {elapsed:.1f}s ({n_points / elapsed:.0f} pts/s)")

    cloud_scale = 10_000 * 500  # 10k test series x ~500 avg online steps
    est_hours = (cloud_scale / (n_points / elapsed)) / 3600
    print(f"  extrapolated to {cloud_scale:,} points (10k series x ~500 steps): "
          f"~{est_hours:.2f}h single-process (budget: 15h/week)")

    print("\n[3/4] Scoring with exact TS-AUC...")
    val_df = scores.to_frame().join(y, how="inner")
    print(f"  Validation TS-AUC: {ts_auc(val_df, 'score'):.4f}")

    print("\n[4/4] Determinism check (rerun on 10% of the val split)...")
    rng = np.random.default_rng(0)
    subset_ids = rng.choice(val_ids, size=max(1, len(val_ids) // 10), replace=False)
    scores_a, _ = run_infer(subset_ids, X, MODEL_DIR)
    scores_b, _ = run_infer(subset_ids, X, MODEL_DIR)
    max_diff = (scores_a - scores_b).abs().max()
    status = "PASS" if max_diff < DETERMINISM_TOLERANCE else "FAIL"
    print(f"  max |diff| across reruns: {max_diff:.2e} (tolerance {DETERMINISM_TOLERANCE:.0e}) -> {status}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

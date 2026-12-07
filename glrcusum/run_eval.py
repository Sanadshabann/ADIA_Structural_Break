"""Evaluate GLR-CUSUM on the validation split, sweeping window size and slack.
Run: python glrcusum/run_eval.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glrcusum.model import GLRCUSUM  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
SEED = 0


def evaluate(ids, X, y, window, slack):
    rows = []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        model = GLRCUSUM(hist, window=window, slack=slack)
        for t, x in zip(online_rows.index.values, online_rows.values):
            rows.append((sid, t, model.update(float(x))))
    pred_df = pd.DataFrame(rows, columns=["id", "time", "score"]).set_index(["id", "time"])
    val_df = pred_df.join(y, how="inner")
    return ts_auc(val_df, "score")


def main(sample_n: int | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(SEED)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)
        X = X.loc[X.index.get_level_values("id").isin(all_ids)]
        y = y.loc[y.index.get_level_values("id").isin(all_ids)]

    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    val_ids = all_ids[val_idx]
    print(f"val ids: {len(val_ids)}")

    results = []
    for window in [20, 50, 100]:
        for slack in [0.0, 0.1, 0.3]:
            t0 = time.perf_counter()
            auc = evaluate(val_ids, X, y, window, slack)
            elapsed = time.perf_counter() - t0
            print(f"  window={window:4d}  slack={slack:.1f}  TS-AUC={auc:.4f}  ({elapsed:.1f}s)")
            results.append((window, slack, auc))

    best = max(results, key=lambda r: r[2])
    print(f"\nBest: window={best[0]}, slack={best[1]}, TS-AUC={best[2]:.4f}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

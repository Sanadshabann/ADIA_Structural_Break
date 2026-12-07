"""Evaluate BOCPD on the validation split, sweeping hazard_lambda and
kappa0_cap (its only two hyperparameters -- no training in the ML sense).
Run: python bocpd/run_eval.py [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bocpd.model import BOCPD, historical_prior  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
SEED = 0


def run_series(hist: np.ndarray, online: np.ndarray, hazard_lambda: float, kappa0_cap: float) -> np.ndarray:
    mu0, kappa0, alpha0, beta0 = historical_prior(hist, kappa0_cap)
    model = BOCPD(mu0, kappa0, alpha0, beta0, hazard_lambda)
    return np.array([model.update(float(x)) for x in online])


def evaluate(ids, X, y, hazard_lambda, kappa0_cap):
    rows = []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        scores = run_series(hist, online_rows.values, hazard_lambda, kappa0_cap)
        for t, score in zip(online_rows.index.values, scores):
            rows.append((sid, t, score))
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
    for hazard_lambda in [50, 100, 200, 500]:
        for kappa0_cap in [50, 100, 200, 500]:
            t0 = time.perf_counter()
            auc = evaluate(val_ids, X, y, hazard_lambda, kappa0_cap)
            elapsed = time.perf_counter() - t0
            print(f"  hazard_lambda={hazard_lambda:4d}  kappa0_cap={kappa0_cap:4d}  "
                  f"TS-AUC={auc:.4f}  ({elapsed:.1f}s)")
            results.append((hazard_lambda, kappa0_cap, auc))

    best = max(results, key=lambda r: r[2])
    print(f"\nBest: hazard_lambda={best[0]}, kappa0_cap={best[1]}, TS-AUC={best[2]:.4f}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

"""Analyze the best model's (three-way ensemble, 0.5898 TS-AUC) per-series
behavior: which series does it call well vs. badly, and why. Per-series
"quality" = mean absolute error between predicted score and the true 0/1
step-function label y_t -- a simple, interpretable proxy (TS-AUC itself is
cross-sectional, not a per-series metric).

Run: python scripts/analyze_predictions.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402
from scripts.final_ensemble_v2 import s1_bocpd_predictions, s2b_predictions  # noqa: E402

DATA = "Data"
SEED = 0
ALPHA = 0.8  # best from final_ensemble_v2.py sweep
OUT_PATH = Path("artifacts/val_predictions.parquet")


def build_predictions():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    print("Generating S1+BOCPD predictions...")
    s1_pred = s1_bocpd_predictions(train_ids, val_ids)
    print("Generating S2-B predictions...")
    s2_pred = s2b_predictions(val_ids, X, y)

    val_target = y.loc[y.index.get_level_values("id").isin(val_ids)]
    combined = pd.concat([s1_pred, s2_pred], axis=1).join(val_target, how="inner")
    combined["score"] = ALPHA * combined["s1_score"] + (1 - ALPHA) * combined["s2_score"]

    combined.to_parquet(OUT_PATH)
    print(f"saved predictions to {OUT_PATH}, shape={combined.shape}")
    return combined


def main():
    if OUT_PATH.exists():
        print(f"loading cached predictions from {OUT_PATH}")
        combined = pd.read_parquet(OUT_PATH)
    else:
        combined = build_predictions()

    df = combined.reset_index()
    per_series = df.groupby("id").apply(
        lambda g: pd.Series({
            "mae": (g["score"] - g["target"]).abs().mean(),
            "n_points": len(g),
            "has_break": g["target"].max() > 0,
        }),
        include_groups=False,
    )
    per_series = per_series.sort_values("mae")

    print("\n=== Best 5 (lowest MAE) ===")
    print(per_series.head(5))
    print("\n=== Worst 5 (highest MAE) ===")
    print(per_series.tail(5))
    print("\n=== Best 3 break-series, Best 3 no-break series ===")
    print(per_series[per_series.has_break].head(3))
    print(per_series[~per_series.has_break].head(3))
    print("\n=== Worst 3 break-series, Worst 3 no-break series ===")
    print(per_series[per_series.has_break].tail(3))
    print(per_series[~per_series.has_break].tail(3))

    per_series.to_csv("artifacts/per_series_mae.csv")
    print("\nsaved artifacts/per_series_mae.csv")


if __name__ == "__main__":
    main()

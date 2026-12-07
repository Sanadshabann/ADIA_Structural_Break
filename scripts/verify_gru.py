"""Equivalence check for the streaming GRU port (model/gru_state.py)
against golden per-point S2-B(v2) predictions
(frozen_oracle/golden_traces_s2.parquet, generated via the batch/DataLoader
research path)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.gru_state import GRUState, load_model_and_scaler  # noqa: E402

DATA = "Data"


def main():
    golden = pd.read_parquet("frozen_oracle/golden_traces_s2.parquet")
    golden_ids = np.load("frozen_oracle/golden_ids.npy", allow_pickle=True)
    X = pd.read_parquet(f"{DATA}/X_train.parquet")

    model, scaler = load_model_and_scaler()

    max_diff = 0.0
    worst = None
    all_diffs = []
    for sid in golden_ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]

        state = GRUState(hist, model, scaler)
        stream_scores = np.array([state.update(x) for x in online_rows.values])

        golden_s = golden.xs(sid, level="id")["s2_score"].reindex(online_rows.index).values
        diff = np.abs(stream_scores - golden_s)
        all_diffs.append(diff)
        if diff.max() > max_diff:
            max_diff = diff.max()
            worst = sid

    all_diffs = np.concatenate(all_diffs)
    print(f"n_points={len(all_diffs)}")
    print(f"max_abs_diff={all_diffs.max():.2e}  mean_abs_diff={all_diffs.mean():.2e}")
    print(f"n mismatched (>1e-4): {(all_diffs > 1e-4).sum()}")
    print(f"n mismatched (>1e-2): {(all_diffs > 1e-2).sum()}")
    print(f"worst series: {worst}")


if __name__ == "__main__":
    main()

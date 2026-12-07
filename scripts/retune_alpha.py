"""Dense alpha retune around the current best ensemble (S1-whitening+BOCPD+rel_t
blended with S2-B), since the optimal weight likely moved after the tree
gained +0.018 from the whitening features. Reuses cached predictions --
no retraining needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.final_ensemble_v2 import s2b_predictions  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)
    s1_pred = pd.read_parquet("artifacts/s1_whitening_bocpd_time_val_preds.parquet")["s1_score"]
    s2_pred = s2b_predictions(val_ids, X, y)

    val_target = y.loc[y.index.get_level_values("id").isin(val_ids)]
    combined = pd.concat([s1_pred, s2_pred], axis=1).join(val_target, how="inner")

    best = (None, -1)
    for alpha in np.arange(0.60, 1.001, 0.02):
        combined["score"] = alpha * combined["s1_score"] + (1 - alpha) * combined["s2_score"]
        auc = ts_auc(combined, "score")
        print(f"  alpha={alpha:.2f}  TS-AUC={auc:.4f}")
        if auc > best[1]:
            best = (alpha, auc)
    print(f"\nBest: alpha={best[0]:.2f}  TS-AUC={best[1]:.4f}")


if __name__ == "__main__":
    main()

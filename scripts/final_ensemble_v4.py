"""Three-way ensemble rerun folding in the preprocessing-track win:
robust_rescale (median/IQR instead of mean/std, docs/preprocessing_results.md)
applied to S1's features, on top of the rel_t fix and BOCPD score
(scripts/final_ensemble_v3.py's recipe), blended with S2-B's peak-checkpoint
GRU (unchanged from v3 -- preprocessing hasn't been ported to the GRU
pipeline yet, that's the next step, not done tonight)."""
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
    val_ids = np.load("artifacts/s1_robust_bocpd_time_val_ids.npy", allow_pickle=True)

    s1_pred = pd.read_parquet("artifacts/s1_robust_bocpd_time_val_preds.parquet")["s1_score"]

    print("Generating S2-B (peak-checkpoint GRU) predictions on val split...")
    s2_pred = s2b_predictions(val_ids, X, y)

    val_target = y.loc[y.index.get_level_values("id").isin(val_ids)]
    combined = pd.concat([s1_pred, s2_pred], axis=1).join(val_target, how="inner")
    print(f"combined shape: {combined.shape}")

    print(f"\nS1-robust+BOCPD+rel_t alone: TS-AUC={ts_auc(combined.rename(columns={'s1_score':'score'}), 'score'):.4f}")
    print(f"S2-B (peak) alone:           TS-AUC={ts_auc(combined.rename(columns={'s2_score':'score'}), 'score'):.4f}")

    print("\n=== weighted average ensemble ===")
    best = (None, -1)
    for alpha in np.arange(0.0, 1.01, 0.1):
        combined["score"] = alpha * combined["s1_score"] + (1 - alpha) * combined["s2_score"]
        auc = ts_auc(combined, "score")
        print(f"  alpha(S1-robust+BOCPD+rel_t)={alpha:.1f}  TS-AUC={auc:.4f}")
        if auc > best[1]:
            best = (alpha, auc)
    print(f"\nBest: alpha={best[0]:.1f}  TS-AUC={best[1]:.4f}")


if __name__ == "__main__":
    main()

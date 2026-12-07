"""Integration checkpoint (per external review): assemble the complete
feature vector via the streaming S1FullState, score it through the actual
frozen XGBoost model, and confirm the result matches the golden `s1_score`
column bit-for-bit (or within the same traced floating-point noise floor
as the individual components). If this passes, the S1 side of the 0.6225
pipeline is a fully verified, working streaming implementation -- a real
banked milestone even before the harder S2/GRU port starts.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.s1_full_state import S1FullState, FEATURE_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
ORACLE_DIR = Path("frozen_oracle")


def main():
    clf = joblib.load(ORACLE_DIR / "s1_xgb_model.joblib")
    golden_val = pd.read_parquet(ORACLE_DIR / "val_predictions_s1.parquet")
    golden_ids = np.load(ORACLE_DIR / "golden_ids.npy", allow_pickle=True)

    X = pd.read_parquet(f"{DATA}/X_train.parquet")

    rows = []
    for sid in golden_ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]

        state = S1FullState(hist)
        for t, x in zip(online_rows.index.values, online_rows.values):
            feats = state.update(x)
            vec = np.array([state.feature_vector(feats)], dtype=np.float64)
            score = clf.predict_proba(vec)[0, 1]
            rows.append((sid, t, score))

    stream_df = pd.DataFrame(rows, columns=["id", "time", "score"]).set_index(["id", "time"])
    golden_subset = golden_val.loc[golden_val.index.get_level_values("id").isin(golden_ids)]

    merged = stream_df.join(golden_subset[["s1_score", "target"]], how="inner")
    diff = np.abs(merged["score"] - merged["s1_score"])
    print(f"n_points={len(merged)}  max_abs_diff={diff.max():.2e}  mean_abs_diff={diff.mean():.2e}")
    print(f"n mismatched (>1e-5): {(diff > 1e-5).sum()}")

    stream_auc = ts_auc(merged.rename(columns={"score": "s"})[["s", "target"]].rename(columns={"s": "score"}), "score")
    golden_auc = ts_auc(merged.rename(columns={"s1_score": "s"})[["s", "target"]].rename(columns={"s": "score"}), "score")
    print(f"streaming TS-AUC (golden subset): {stream_auc:.4f}")
    print(f"golden TS-AUC (same subset):      {golden_auc:.4f}")


if __name__ == "__main__":
    main()

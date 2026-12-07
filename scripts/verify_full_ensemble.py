"""Final integration checkpoint: the complete streaming pipeline
(S1FullState + GRUState, blended at the frozen alpha) driven one point at
a time per series, compared against the golden ensemble score and TS-AUC
on the golden subset -- the last equivalence check before this becomes
the real model/structural_break.py train()/infer() implementation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.gru_state import GRUState, load_model_and_scaler  # noqa: E402
from model.s1_full_state import S1FullState  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
ORACLE_DIR = Path("frozen_oracle")


def main():
    with open(ORACLE_DIR / "metadata.json") as f:
        alpha = json.load(f)["ensemble_alpha"]

    import joblib
    clf = joblib.load(ORACLE_DIR / "s1_xgb_model.joblib")
    golden_s1 = pd.read_parquet(ORACLE_DIR / "val_predictions_s1.parquet")
    golden_s2 = pd.read_parquet(ORACLE_DIR / "golden_traces_s2.parquet")
    golden_ids = np.load(ORACLE_DIR / "golden_ids.npy", allow_pickle=True)

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    gru_model, gru_scaler = load_model_and_scaler()

    rows = []
    for sid in golden_ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]

        s1_state = S1FullState(hist)
        gru_state = GRUState(hist, gru_model, gru_scaler)

        for t, x in zip(online_rows.index.values, online_rows.values):
            feats = s1_state.update(x)
            vec = np.array([s1_state.feature_vector(feats)], dtype=np.float64)
            s1_score = clf.predict_proba(vec)[0, 1]
            s2_score = gru_state.update(x)
            score = alpha * s1_score + (1 - alpha) * s2_score
            rows.append((sid, t, score, s1_score, s2_score))

    stream_df = pd.DataFrame(
        rows, columns=["id", "time", "score", "s1_score", "s2_score"]
    ).set_index(["id", "time"])

    golden_s1_sub = golden_s1.loc[golden_s1.index.get_level_values("id").isin(golden_ids)]
    golden = golden_s1_sub[["target"]].join(golden_s1_sub["s1_score"].rename("g_s1"), how="inner")
    golden = golden.join(golden_s2["s2_score"].rename("g_s2"), how="inner")
    golden["g_score"] = alpha * golden["g_s1"] + (1 - alpha) * golden["g_s2"]

    merged = stream_df.join(golden[["g_score", "target"]], how="inner")
    diff = np.abs(merged["score"] - merged["g_score"])
    print(f"n_points={len(merged)}")
    print(f"max_abs_diff={diff.max():.2e}  mean_abs_diff={diff.mean():.2e}")
    print(f"n mismatched (>1e-4): {(diff > 1e-4).sum()}")

    stream_auc = ts_auc(merged.rename(columns={"score": "s"})[["s", "target"]].rename(columns={"s": "score"}), "score")
    golden_auc = ts_auc(merged.rename(columns={"g_score": "s"})[["s", "target"]].rename(columns={"s": "score"}), "score")
    print(f"streaming ensemble TS-AUC (golden subset): {stream_auc:.4f}")
    print(f"golden ensemble TS-AUC (same subset):      {golden_auc:.4f}")


if __name__ == "__main__":
    main()

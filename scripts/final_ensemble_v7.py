"""Does S2-B trained with the whitening-augmented input (train_gru_v3.py,
0.5741 alone -- slightly below the original 0.5793) still help the
ensemble via decorrelated errors, the same way BOCPD helped despite weak
standalone AUC? Compares against the current best (S1-whitening+BOCPD+rel_t
alone, 0.6211) blended with S2-B(v3, whitened) instead of S2-B(v2, original)."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def s2b_v3_predictions(val_ids, X, y) -> pd.Series:
    scaler = joblib.load("artifacts/model_gru_v3/scaler.joblib")
    val_ds = SeriesDataset(val_ids, X, y, scaler=scaler, include_hist=True, include_whitening=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate)

    online_dim = val_ds[0]["online_feats"].shape[1]
    ctx_dim = val_ds[0]["context"].shape[0]
    model = CausalGRUDetectorWithEncoder(online_dim, ctx_dim, embedding_dim=64, hidden_size=64, num_layers=1)
    model.load_state_dict(torch.load("artifacts/model_gru_v3/model.pt", map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()

    rows = []
    for batch in val_loader:
        online_feats = batch["online_feats"].to(DEVICE)
        context = batch["context"].to(DEVICE)
        hist_padded = batch["hist_padded"].to(DEVICE)
        hist_lengths = batch["hist_lengths"].to(DEVICE)
        lengths = batch["lengths"]
        logits = model(online_feats, context, hist_padded, hist_lengths, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()
        for i, sid in enumerate(batch["ids"]):
            length = lengths[i].item()
            for j in range(length):
                rows.append((sid, batch["times"][i, j], probs[i, j]))
    df = pd.DataFrame(rows, columns=["id", "time", "s2_score"]).set_index(["id", "time"])
    return df["s2_score"]


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)

    s1_pred = pd.read_parquet("artifacts/s1_whitening_bocpd_time_val_preds.parquet")["s1_score"]

    print("Generating S2-B(v3, whitened-input) predictions on val split...")
    s2_pred = s2b_v3_predictions(val_ids, X, y)

    val_target = y.loc[y.index.get_level_values("id").isin(val_ids)]
    combined = pd.concat([s1_pred, s2_pred], axis=1).join(val_target, how="inner")
    print(f"combined shape: {combined.shape}")

    print(f"\nS1-whitening+BOCPD+rel_t alone: TS-AUC={ts_auc(combined.rename(columns={'s1_score':'score'}), 'score'):.4f}")
    print(f"S2-B(v3, whitened) alone:       TS-AUC={ts_auc(combined.rename(columns={'s2_score':'score'}), 'score'):.4f}")

    print("\n=== weighted average ensemble ===")
    best = (None, -1)
    for alpha in np.arange(0.0, 1.01, 0.1):
        combined["score"] = alpha * combined["s1_score"] + (1 - alpha) * combined["s2_score"]
        auc = ts_auc(combined, "score")
        print(f"  alpha={alpha:.1f}  TS-AUC={auc:.4f}")
        if auc > best[1]:
            best = (alpha, auc)
    print(f"\nBest: alpha={best[0]:.1f}  TS-AUC={best[1]:.4f}")
    print(f"\n(for comparison: S2-B(v2, original) ensemble best was 0.6211-area at alpha~0.78, see docs)")


if __name__ == "__main__":
    main()

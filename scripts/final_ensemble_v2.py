"""Three-way ensemble: S1 (XGBoost, full feature set) + BOCPD score (as an
extra feature in that same XGBoost -- this combination alone already beat
everything else at 0.5855, see docs/different_approaches_results.md) blended
with S2-B (CNN-encoder GRU). The two strongest complementary signals found
so far in this project.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402
from s1.features import FAMILIES  # noqa: E402
from s1.run_ablation import load_cache  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def s1_bocpd_predictions(train_ids, val_ids) -> pd.Series:
    s1_data = load_cache("")
    bocpd_scores = pd.read_parquet("bocpd/cache/scores.parquet")
    data = s1_data.join(bocpd_scores, how="inner")
    feature_cols = [c for fam in FAMILIES.values() for c in fam] + ["bocpd_score"]

    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)

    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])
    scores = clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]
    return pd.Series(scores, index=data.loc[val_mask].index, name="s1_score")


@torch.no_grad()
def s2b_predictions(val_ids, X, y) -> pd.Series:
    scaler = joblib.load("artifacts/model_gru_v2/scaler.joblib")
    val_ds = SeriesDataset(val_ids, X, y, scaler=scaler, include_hist=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate)

    online_dim = val_ds[0]["online_feats"].shape[1]
    ctx_dim = val_ds[0]["context"].shape[0]
    model = CausalGRUDetectorWithEncoder(online_dim, ctx_dim, embedding_dim=64, hidden_size=64, num_layers=1)
    model.load_state_dict(torch.load("artifacts/model_gru_v2/model.pt", map_location=DEVICE, weights_only=True))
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
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    print("Generating S1+BOCPD (XGBoost) predictions on val split...")
    s1_pred = s1_bocpd_predictions(train_ids, val_ids)

    print("Generating S2-B (CNN-encoder GRU) predictions on val split...")
    s2_pred = s2b_predictions(val_ids, X, y)

    val_target = y.loc[y.index.get_level_values("id").isin(val_ids)]
    combined = pd.concat([s1_pred, s2_pred], axis=1).join(val_target, how="inner")
    print(f"combined shape: {combined.shape}")

    print(f"\nS1+BOCPD alone:  TS-AUC={ts_auc(combined.rename(columns={'s1_score':'score'}), 'score'):.4f}")
    print(f"S2-B alone:      TS-AUC={ts_auc(combined.rename(columns={'s2_score':'score'}), 'score'):.4f}")

    print("\n=== weighted average ensemble ===")
    best = (None, -1)
    for alpha in np.arange(0.0, 1.01, 0.1):
        combined["score"] = alpha * combined["s1_score"] + (1 - alpha) * combined["s2_score"]
        auc = ts_auc(combined, "score")
        print(f"  alpha(S1+BOCPD)={alpha:.1f}  TS-AUC={auc:.4f}")
        if auc > best[1]:
            best = (alpha, auc)
    print(f"\nBest: alpha(S1+BOCPD)={best[0]:.1f}  TS-AUC={best[1]:.4f}")


if __name__ == "__main__":
    main()

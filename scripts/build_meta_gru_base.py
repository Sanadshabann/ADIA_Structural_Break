"""Builds the full-scale, genuinely-OOF evidence base for the meta-GRU
temporal-integration experiment (meta_gru/): S1 (current best 39-feature
XGBoost, matching the 0.6211 full-scale result) trained on the standard
~8000-series train split and predicted on the canonical ~2000-series val
split (artifacts/s1_whitening_bocpd_time_val_preds_ids.npy -- the same
val set used throughout this project's final_ensemble_v* / test_*_full.py
scripts), plus S2 (GRU v2, already trained on that same split) via the
existing artifacts/model_gru_v2 checkpoint. Also carries bocpd_score and
whitening scale features needed for the evidence vector.

Neither S1 nor S2 ever saw these val series during their own training --
this whole file is the OOF source the meta-GRU trains and evaluates on.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402
from s1.features import FAMILIES  # noqa: E402
from whitening.features import FEATURE_COLS as WHITEN_COLS  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def s2_predictions(val_ids, X, y) -> pd.Series:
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

    val_ids = np.load("artifacts/s1_whitening_bocpd_time_val_preds_ids.npy", allow_pickle=True)

    s1 = pd.read_parquet("s1/cache/features_expanding_rescale.parquet")
    bocpd = pd.read_parquet("bocpd/cache/scores.parquet")
    whiten = pd.read_parquet("whitening/cache/features.parquet")
    data = s1.join(bocpd, how="inner").join(whiten, how="inner")
    abs_time = data.index.get_level_values("time")
    min_time = abs_time.to_series(index=data.index).groupby(level="id").transform("min")
    data["rel_t"] = (abs_time.to_numpy() - min_time.to_numpy()).astype(np.float64)
    data["log_rel_t"] = np.log1p(data["rel_t"])

    all_ids = data.index.get_level_values("id").unique().values
    train_ids = np.array([i for i in all_ids if i not in set(val_ids)])
    print(f"{len(train_ids)} train / {len(val_ids)} val series")

    s1_cols = [c for fam in FAMILIES.values() for c in fam]
    feature_cols = s1_cols + ["bocpd_score", "rel_t", "log_rel_t"] + list(WHITEN_COLS)

    train_mask = data.index.get_level_values("id").isin(train_ids)
    val_mask = data.index.get_level_values("id").isin(val_ids)

    print("Training S1 (current-best 39-feature) XGBoost on full train split...")
    clf = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        tree_method="hist", eval_metric="logloss",
    )
    clf.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, "target"])

    val_df = data.loc[val_mask, ["bocpd_score", "scale_log_diff", "rel_t", "target"]].copy()
    val_df["s1_score"] = clf.predict_proba(data.loc[val_mask, feature_cols])[:, 1]

    print("Generating S2 (GRU v2) predictions on the SAME val split...")
    s2 = s2_predictions(val_ids, X, y)

    combined = val_df.join(s2.rename("s2_score"), how="inner")
    print(f"combined shape: {combined.shape}")

    print(f"\nS1 alone TS-AUC:  {ts_auc(combined.rename(columns={'s1_score':'score'})[['score','target']], 'score'):.4f}")
    print(f"S2 alone TS-AUC:  {ts_auc(combined.rename(columns={'s2_score':'score'})[['score','target']], 'score'):.4f}")

    best = (None, -1.0)
    for alpha in np.arange(0.0, 1.01, 0.1):
        combined["score"] = alpha * combined["s1_score"] + (1 - alpha) * combined["s2_score"]
        auc = ts_auc(combined[["score", "target"]], "score")
        if auc > best[1]:
            best = (alpha, auc)
    print(f"Best fixed blend: alpha={best[0]:.1f}  TS-AUC={best[1]:.4f}")

    out_path = Path("artifacts/meta_gru_base_val.parquet")
    combined.to_parquet(out_path)
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()

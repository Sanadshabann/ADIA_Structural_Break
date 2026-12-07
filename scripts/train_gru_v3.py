"""Train S2-B with the AR+EWMA+PIT whitening stream added as extra GRU
input channels (model_gru/features.py::whitening_online_features), per an
external review's suggestion: the GRU currently has to implicitly learn
per-series nuisance normalization/dependence structure from raw values;
giving it the already-whitened stream explicitly (the same recipe that
gave the tree +0.018 TS-AUC, confirmed at full scale) might improve it too,
or at least change its errors enough to help the ensemble. Otherwise
identical to train_gru_v2.py (same architecture, same early-stopping).

Run from the project root: python scripts/train_gru_v3.py [sample_n]
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.features import batch_online_features, historical_stats, whitening_online_features  # noqa: E402
from model_gru.model import CausalGRUDetectorWithEncoder  # noqa: E402
from model_gru.scaling import FeatureScaler  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
MODEL_DIR = Path("artifacts/model_gru_v3")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
N_EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
SCALER_FIT_N = 500


def fit_scaler(ids, X, n=SCALER_FIT_N):
    rng = np.random.default_rng(SEED)
    sample_ids = rng.choice(ids, size=min(n, len(ids)), replace=False)
    online_list, ctx_list = [], []
    for sid in sample_ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online = s.loc[s.period == 2, "value"].values
        feats = np.concatenate([batch_online_features(online), whitening_online_features(hist, online)], axis=1)
        online_list.append(feats)
        ctx_list.append(historical_stats(hist))
    return FeatureScaler().fit(online_list, ctx_list)


@torch.no_grad()
def evaluate(model, loader) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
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
    pred_df = pd.DataFrame(rows, columns=["id", "time", "score"]).set_index(["id", "time"])
    return pred_df


def main(sample_n: int | None = None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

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
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]
    print(f"train ids: {len(train_ids)}, val ids: {len(val_ids)}, device: {DEVICE}")

    print("Fitting robust scaler on a training subsample...")
    scaler = fit_scaler(train_ids, X)

    train_ds = SeriesDataset(train_ids, X, y, scaler=scaler, include_hist=True, include_whitening=True)
    val_ds = SeriesDataset(val_ids, X, y, scaler=scaler, include_hist=True, include_whitening=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    online_dim = train_ds[0]["online_feats"].shape[1]
    ctx_dim = train_ds[0]["context"].shape[0]
    print(f"online_dim={online_dim} (16 base + 2 whitening), ctx_dim={ctx_dim}")
    model = CausalGRUDetectorWithEncoder(
        online_dim, ctx_dim, embedding_dim=64, hidden_size=64, num_layers=1
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    val_target = y.copy()

    best_auc, best_epoch, best_state = -1.0, -1, None
    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        t0 = time.perf_counter()
        total_loss, total_count = 0.0, 0
        for batch in train_loader:
            online_feats = batch["online_feats"].to(DEVICE)
            context = batch["context"].to(DEVICE)
            hist_padded = batch["hist_padded"].to(DEVICE)
            hist_lengths = batch["hist_lengths"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            lengths = batch["lengths"]

            logits = model(online_feats, context, hist_padded, hist_lengths, lengths)
            loss_per_elem = bce(logits, labels) * mask
            loss = loss_per_elem.sum() / mask.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss_per_elem.sum().item()
            total_count += mask.sum().item()

        train_loss = total_loss / total_count
        pred_df = evaluate(model, val_loader)
        val_df = pred_df.join(val_target, how="inner")
        val_ts_auc = ts_auc(val_df, "score")
        is_best = val_ts_auc > best_auc
        if is_best:
            best_auc, best_epoch = val_ts_auc, epoch
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        print(
            f"epoch {epoch:2d}  train_bce={train_loss:.4f}  "
            f"val_TS-AUC={val_ts_auc:.4f}  ({time.perf_counter() - t0:.1f}s)"
            f"{'  *best*' if is_best else ''}"
        )

    print(f"best epoch: {best_epoch} (val_TS-AUC={best_auc:.4f}) -- saving that checkpoint, not the final epoch")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODEL_DIR / "model.pt")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump({"online_dim": online_dim, "ctx_dim": ctx_dim}, MODEL_DIR / "config.joblib")
    print(f"saved to {MODEL_DIR}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

"""Train Solution 2, ablation S2-A (docs/modeling_approaches.md): explicit
historical stats + multiscale online features + causal GRU, unconstrained
sigmoid output, plain BCE. Uses the same id-level train/val split
(random_state=0) as scripts/local_harness.py for an apples-to-apples TS-AUC
comparison against Solution 1.

Run from the project root: python scripts/train_gru.py [sample_n]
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
from model_gru.features import batch_online_features, historical_stats  # noqa: E402
from model_gru.model import CausalGRUDetector  # noqa: E402
from model_gru.scaling import FeatureScaler  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
MODEL_DIR = Path("artifacts/model_gru_v1")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
N_EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
SCALER_FIT_N = 500  # series sampled to fit the RobustScaler


def fit_scaler(ids, X, n=SCALER_FIT_N):
    rng = np.random.default_rng(SEED)
    sample_ids = rng.choice(ids, size=min(n, len(ids)), replace=False)
    online_list, ctx_list = [], []
    for sid in sample_ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online = s.loc[s.period == 2, "value"].values
        online_list.append(batch_online_features(online))
        ctx_list.append(historical_stats(hist))
    return FeatureScaler().fit(online_list, ctx_list)


@torch.no_grad()
def evaluate(model, loader) -> tuple[float, pd.DataFrame]:
    model.eval()
    rows = []
    for batch in loader:
        online_feats = batch["online_feats"].to(DEVICE)
        context = batch["context"].to(DEVICE)
        lengths = batch["lengths"]
        logits = model(online_feats, context, lengths)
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

    train_ds = SeriesDataset(train_ids, X, y, scaler=scaler)
    val_ds = SeriesDataset(val_ids, X, y, scaler=scaler)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    online_dim = train_ds[0]["online_feats"].shape[1]
    ctx_dim = train_ds[0]["context"].shape[0]
    model = CausalGRUDetector(online_dim, ctx_dim, hidden_size=64, num_layers=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    val_target = y.copy()

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        t0 = time.perf_counter()
        total_loss, total_count = 0.0, 0
        for batch in train_loader:
            online_feats = batch["online_feats"].to(DEVICE)
            context = batch["context"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            lengths = batch["lengths"]

            logits = model(online_feats, context, lengths)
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
        print(
            f"epoch {epoch:2d}  train_bce={train_loss:.4f}  "
            f"val_TS-AUC={val_ts_auc:.4f}  ({time.perf_counter() - t0:.1f}s)"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "model.pt")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump({"online_dim": online_dim, "ctx_dim": ctx_dim}, MODEL_DIR / "config.joblib")
    print(f"saved to {MODEL_DIR}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

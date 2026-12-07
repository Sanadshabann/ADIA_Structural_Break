"""Fits S2-B(v2) (CausalGRUDetectorWithEncoder, raw-value input -- the
whitened-input variant v3 was rejected, see docs/preprocessing_results.md)
from a list of (hist, online, y) triples. Reuses the exact model/training
logic from scripts/train_gru_v2.py, adapted to source data from in-memory
lists rather than an `X.loc[sid]`-indexed DataFrame (train() receives the
data as a generator of raw arrays, not a pre-built parquet file).
"""
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from model_gru.dataset import collate
from model_gru.features import batch_online_features, historical_stats
from model_gru.model import CausalGRUDetectorWithEncoder
from model_gru.scaling import FeatureScaler
from scripts.metrics import ts_auc

SEED = 0
N_EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
SCALER_FIT_N = 500
VAL_FRACTION = 0.2


class InMemorySeriesDataset(Dataset):
    """Same item structure as model_gru.dataset.SeriesDataset, sourced
    from raw (hist, online, y) arrays instead of an indexed DataFrame --
    every other detail (feature computation, scaling) is identical, so
    model_gru.dataset.collate works unchanged."""

    def __init__(self, series: list[tuple], scaler: FeatureScaler):
        self._items = [self._build_item(i, hist, online, y, scaler) for i, (hist, online, y) in enumerate(series)]

    @staticmethod
    def _build_item(idx, hist, online, y, scaler):
        hist = np.asarray(hist, dtype=np.float64)
        online = np.asarray(online, dtype=np.float64)
        labels = np.asarray(y, dtype=np.float32)

        ctx = historical_stats(hist)
        feats = batch_online_features(online)
        feats = scaler.transform_online(feats)
        ctx = scaler.transform_context(ctx)

        return {
            "id": idx,
            "online_feats": torch.from_numpy(feats),
            "context": torch.from_numpy(ctx.astype(np.float32)),
            "labels": torch.from_numpy(labels),
            "times": np.arange(len(online)),  # synthetic; only used for this function's own internal eval
            "length": len(online),
            "hist": torch.from_numpy(hist.astype(np.float32)),
            "hist_length": len(hist),
        }

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        return self._items[idx]


def _fit_scaler(series: list[tuple], n: int = SCALER_FIT_N) -> FeatureScaler:
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(series), size=min(n, len(series)), replace=False)
    online_list, ctx_list = [], []
    for i in idx:
        hist, online, _ = series[i]
        hist = np.asarray(hist, dtype=np.float64)
        online = np.asarray(online, dtype=np.float64)
        online_list.append(batch_online_features(online))
        ctx_list.append(historical_stats(hist))
    return FeatureScaler().fit(online_list, ctx_list)


@torch.no_grad()
def _evaluate(model, loader, device) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        online_feats = batch["online_feats"].to(device)
        context = batch["context"].to(device)
        hist_padded = batch["hist_padded"].to(device)
        hist_lengths = batch["hist_lengths"].to(device)
        lengths = batch["lengths"]
        logits = model(online_feats, context, hist_padded, hist_lengths, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()
        for i, sid in enumerate(batch["ids"]):
            length = lengths[i].item()
            for j in range(length):
                rows.append((sid, batch["times"][i, j], probs[i, j]))
    return pd.DataFrame(rows, columns=["id", "time", "score"]).set_index(["id", "time"])


def train_gru(series: list[tuple], device: str, verbose: bool = True):
    """`series`: list of (hist, online, y) triples. Returns (model, scaler)."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    idx_train, idx_val = train_test_split(
        np.arange(len(series)), test_size=VAL_FRACTION, random_state=SEED
    )
    train_series = [series[i] for i in idx_train]
    val_series = [series[i] for i in idx_val]

    scaler = _fit_scaler(train_series)

    train_ds = InMemorySeriesDataset(train_series, scaler)
    val_ds = InMemorySeriesDataset(val_series, scaler)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    online_dim = train_ds[0]["online_feats"].shape[1]
    ctx_dim = train_ds[0]["context"].shape[0]
    model = CausalGRUDetectorWithEncoder(
        online_dim, ctx_dim, embedding_dim=64, hidden_size=64, num_layers=1
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    val_target = pd.DataFrame(
        [(i, t, lbl) for i, (_, online, y) in enumerate(val_series) for t, lbl in zip(np.arange(len(online)), y)],
        columns=["id", "time", "target"],
    ).set_index(["id", "time"])

    best_auc, best_state = -1.0, None
    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        t0 = time.perf_counter()
        for batch in train_loader:
            online_feats = batch["online_feats"].to(device)
            context = batch["context"].to(device)
            hist_padded = batch["hist_padded"].to(device)
            hist_lengths = batch["hist_lengths"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            lengths = batch["lengths"]

            logits = model(online_feats, context, hist_padded, hist_lengths, lengths)
            loss_per_elem = bce(logits, labels) * mask
            loss = loss_per_elem.sum() / mask.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        pred_df = _evaluate(model, val_loader, device)
        val_df = pred_df.join(val_target, how="inner")
        val_ts_auc = ts_auc(val_df, "score")
        is_best = val_ts_auc > best_auc
        if is_best:
            best_auc = val_ts_auc
            best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        if verbose:
            print(f"  epoch {epoch:2d}  val_TS-AUC={val_ts_auc:.4f}  ({time.perf_counter()-t0:.1f}s)"
                  f"{'  *best*' if is_best else ''}")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, scaler, online_dim, ctx_dim

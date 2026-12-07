"""PyTorch Dataset for Solution 2 training. Builds per-series (online_feats,
context, labels) using the batch (non-incremental) feature path -- legitimate
here because training sees the full known online segment, unlike inference.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from model_gru.features import batch_online_features, historical_stats, whitening_online_features


class SeriesDataset(Dataset):
    """Precomputes every per-series item once in __init__ rather than in
    __getitem__: historical_stats/batch_online_features/scaler.transform are
    all pure functions of the raw series (and the fixed, already-fitted
    scaler), so recomputing them on every access -- as this used to do --
    redoes identical work on every single epoch for no reason, dominating
    training time (confirmed via py-spy: the training loop was spending its
    time inside historical_stats's scipy.stats.skew call, not in the model)."""

    def __init__(self, ids, X, y=None, scaler=None, include_hist=False, include_whitening=False):
        self.ids = list(ids)
        self.include_hist = include_hist
        self._items = [
            self._build_item(sid, X, y, scaler, include_hist, include_whitening) for sid in self.ids
        ]

    @staticmethod
    def _build_item(sid, X, y, scaler, include_hist, include_whitening=False):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        online = online_rows.values
        # y_train's index is the *absolute* time (continuing from the historical
        # segment), not a 0-based online-step position -- keep it explicitly so
        # eval-time predictions can be joined back to labels correctly.
        times = online_rows.index.values

        ctx = historical_stats(hist)
        feats = batch_online_features(online)
        if include_whitening:
            feats = np.concatenate([feats, whitening_online_features(hist, online)], axis=1)
        if scaler is not None:
            feats = scaler.transform_online(feats)
            ctx = scaler.transform_context(ctx)

        if y is not None:
            labels = y.loc[sid, "target"].values.astype(np.float32)
        else:
            labels = np.zeros(len(online), dtype=np.float32)

        item = {
            "id": sid,
            "online_feats": torch.from_numpy(feats),
            "context": torch.from_numpy(ctx.astype(np.float32)),
            "labels": torch.from_numpy(labels),
            "times": times,
            "length": len(online),
        }
        if include_hist:
            item["hist"] = torch.from_numpy(hist.astype(np.float32))
            item["hist_length"] = len(hist)
        return item

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self._items[idx]


def collate(batch):
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    T = int(lengths.max().item())
    B = len(batch)
    online_dim = batch[0]["online_feats"].shape[1]
    ctx_dim = batch[0]["context"].shape[0]

    online_feats = torch.zeros(B, T, online_dim)
    context = torch.zeros(B, ctx_dim)
    labels = torch.zeros(B, T)
    mask = torch.zeros(B, T)
    times = np.zeros((B, T), dtype=np.int64)
    ids = []

    include_hist = "hist" in batch[0]
    hist_lengths = torch.tensor([b["hist_length"] for b in batch], dtype=torch.long) if include_hist else None
    hist_padded = torch.zeros(B, int(hist_lengths.max().item())) if include_hist else None

    for i, b in enumerate(batch):
        length = b["length"]
        online_feats[i, :length] = b["online_feats"]
        context[i] = b["context"]
        labels[i, :length] = b["labels"]
        mask[i, :length] = 1.0
        times[i, :length] = b["times"]
        ids.append(b["id"])
        if include_hist:
            hist_padded[i, : b["hist_length"]] = b["hist"]

    out = {
        "online_feats": online_feats,
        "context": context,
        "labels": labels,
        "mask": mask,
        "lengths": lengths,
        "times": times,
        "ids": ids,
    }
    if include_hist:
        out["hist_padded"] = hist_padded
        out["hist_lengths"] = hist_lengths
    return out

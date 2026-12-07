"""Kill Switch #1 for the spatial/CNN moonshot: before building the full
causal streaming version, test the EASIEST possible framing -- does a
2D time x quantile-bin image of the WHOLE online segment (non-causal,
whole-series) even separate break from no-break series at all? If a
small 2D CNN can't beat a trivial baseline on this easy version, the
harder causal per-timestep version isn't worth building.

Run: python -m spatial_cnn.quick_test
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spatial_cnn.features import build_time_quantile_image, historical_quantile_edges  # noqa: E402

DATA = "Data"
SEED = 0
N_SERIES = 3000
N_TIME_BINS = 32
N_QUANTILE_BINS = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Small2DCNN(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = self.pool(h).flatten(1)
        return self.head(h).squeeze(-1)


def main():
    rng = np.random.default_rng(SEED)
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    ids = rng.choice(all_ids, size=N_SERIES, replace=False)

    print("building images...")
    t0 = time.perf_counter()
    images, labels = [], []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online = s.loc[s.period == 2, "value"].values
        if len(hist) < 30 or len(online) < 30:
            continue
        edges = historical_quantile_edges(hist, N_QUANTILE_BINS)
        img = build_time_quantile_image(online, edges, N_TIME_BINS)
        images.append(img)
        labels.append(1 if y_index.loc[sid, "tau_index"] != -1 else 0)
    images = np.stack(images)
    labels = np.array(labels, dtype=np.float32)
    print(f"  {len(images)} images built in {time.perf_counter()-t0:.1f}s, break rate={labels.mean():.3f}")

    ids_kept = ids[:len(images)]
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(
        np.arange(len(images)), groups=ids_kept))

    x_train = torch.from_numpy(images[train_idx]).unsqueeze(1).to(DEVICE)
    y_train = torch.from_numpy(labels[train_idx]).to(DEVICE)
    x_val = torch.from_numpy(images[val_idx]).unsqueeze(1).to(DEVICE)
    y_val = labels[val_idx]

    model = Small2DCNN(hidden=16).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()

    n = len(x_train)
    best_auc = -1.0
    for epoch in range(1, 41):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            logits = model(x_train[idx])
            loss = bce(logits, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val).cpu().numpy()
        val_auc = roc_auc_score(y_val, val_logits)
        best_auc = max(best_auc, val_auc)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:2d}  loss={total_loss/(n//128+1):.4f}  val_AUC={val_auc:.4f}  (best={best_auc:.4f})")

    print(f"\nfinal: best whole-series break-detection AUC from 2D image+CNN = {best_auc:.4f} (chance=0.5)")
    print("(this is the EASY non-causal whole-series version -- if this is weak, the causal per-timestep "
          "streaming version will be weaker still)")


if __name__ == "__main__":
    main()

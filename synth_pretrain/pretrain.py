"""Kill Switch #1: pretrain SynthEncoder on synthetic change detection
from clean historical segments -- can it even separate synthetic change
types from each other? If not, the representation-learning premise is
dead before touching real labels at all.

Run: python -m synth_pretrain.pretrain
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synth_pretrain.generator import sample_synthetic_example, TRANSFORM_TYPES  # noqa: E402
from synth_pretrain.model import SynthEncoder  # noqa: E402

DATA = "Data"
SEED = 0
N_EXAMPLES_TRAIN = 40000
N_EXAMPLES_VAL = 8000
BATCH_SIZE = 256
N_EPOCHS = 15
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_examples(hist_pool, n, rng):
    windows, has_change, type_idx = [], [], []
    n_series = len(hist_pool)
    attempts = 0
    while len(windows) < n and attempts < n * 3:
        attempts += 1
        hist = hist_pool[rng.integers(0, n_series)]
        ex = sample_synthetic_example(hist, rng)
        if ex is None:
            continue
        w, hc, ti, _ = ex
        windows.append(w.astype(np.float32))
        has_change.append(hc)
        type_idx.append(ti)
    return windows, np.array(has_change, dtype=np.float32), np.array(type_idx, dtype=np.int64)


def collate(windows, has_change, type_idx, device):
    lengths = [len(w) for w in windows]
    max_len = max(lengths)
    B = len(windows)
    x = torch.zeros(B, max_len)
    mask = torch.zeros(B, max_len)
    for i, w in enumerate(windows):
        L = len(w)
        # standardize each window (zero mean, unit std) so the task is about SHAPE, not raw scale
        wm, ws = w.mean(), w.std() + 1e-8
        x[i, :L] = torch.from_numpy((w - wm) / ws)
        mask[i, :L] = 1.0
    return (x.to(device), mask.to(device), torch.from_numpy(has_change).to(device),
            torch.from_numpy(type_idx).to(device))


def main():
    rng = np.random.default_rng(SEED)
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    train_ids = rng.choice(all_ids, size=4000, replace=False)

    print("loading clean historical segments...")
    hist_pool = [X.loc[sid].loc[X.loc[sid].period == 1, "value"].values for sid in train_ids]
    hist_pool_train = hist_pool[:3200]
    hist_pool_val = hist_pool[3200:]

    print("generating synthetic examples...")
    t0 = time.perf_counter()
    train_windows, train_hc, train_ti = build_examples(hist_pool_train, N_EXAMPLES_TRAIN, rng)
    val_windows, val_hc, val_ti = build_examples(hist_pool_val, N_EXAMPLES_VAL, rng)
    print(f"  {len(train_windows)} train / {len(val_windows)} val examples ({time.perf_counter()-t0:.1f}s)")
    print(f"  has_change rate: train={train_hc.mean():.3f} val={val_hc.mean():.3f}")

    model = SynthEncoder(hidden=32).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    n = len(train_windows)
    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        perm = rng.permutation(n)
        total_loss, n_batches = 0.0, 0
        t0 = time.perf_counter()
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            x, mask, hc, ti = collate([train_windows[j] for j in idx], train_hc[idx], train_ti[idx], DEVICE)
            change_logit, type_logits = model(x, mask)
            loss = bce(change_logit, hc)
            change_mask = hc == 1
            if change_mask.any():
                loss = loss + ce(type_logits[change_mask], ti[change_mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            x, mask, hc, ti = collate(val_windows, val_hc, val_ti, DEVICE)
            change_logit, type_logits = model(x, mask)
            change_prob = torch.sigmoid(change_logit).cpu().numpy()
            change_auc = roc_auc_score(val_hc, change_prob)
            change_mask = (val_hc == 1)
            type_acc = (type_logits[change_mask].argmax(dim=1).cpu().numpy() == val_ti[change_mask]).mean()
        print(f"  epoch {epoch:2d}  loss={total_loss/n_batches:.4f}  "
              f"val_change_AUC={change_auc:.4f}  val_type_acc={type_acc:.4f} (chance={1/len(TRANSFORM_TYPES):.3f})  "
              f"({time.perf_counter()-t0:.1f}s)")

    out_dir = Path("synth_pretrain/artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "encoder.pt")
    print(f"saved -> {out_dir}/encoder.pt")


if __name__ == "__main__":
    main()

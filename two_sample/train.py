"""Trains TwoSampleModel on window pairs sampled from a subset of series.
Reports pairwise same/different-regime classification AUC as a fast
diagnostic (not the real target metric -- see two_sample/extract_features.py
for turning this into per-step discrepancy features tested the way BOCPD
was, which is the actual test that matters).

Run: python -m two_sample.train [sample_n]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from two_sample.dataset import PairDataset, collate  # noqa: E402
from two_sample.model import TwoSampleModel  # noqa: E402
from two_sample.pair_sampling import sample_pairs_for_dataset  # noqa: E402

DATA = "Data"
SEED = 0
N_EPOCHS = 8
BATCH_SIZE = 512
LR = 1e-3


def main(sample_n: int | None = None):
    import pandas as pd

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    all_ids = y_index.index.values
    if sample_n is not None:
        rng = np.random.default_rng(SEED)
        all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    def build_series(ids):
        out = []
        for sid in ids:
            s = X.loc[sid]
            hist = s.loc[s.period == 1, "value"].values
            online = s.loc[s.period == 2, "value"].values
            tau_index = int(y_index.loc[sid, "tau_index"])
            out.append((hist, online, tau_index))
        return out

    t0 = time.perf_counter()
    train_series = build_series(train_ids)
    val_series = build_series(val_ids)
    print(f"built {len(train_series)} train / {len(val_series)} val series ({time.perf_counter()-t0:.1f}s)")

    t0 = time.perf_counter()
    train_pairs = sample_pairs_for_dataset(train_series, seed=SEED)
    val_pairs = sample_pairs_for_dataset(val_series, seed=SEED + 1)
    print(f"sampled {len(train_pairs)} train / {len(val_pairs)} val pairs ({time.perf_counter()-t0:.1f}s)")

    train_loader = DataLoader(PairDataset(train_pairs), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(PairDataset(val_pairs), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TwoSampleModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_state = None

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        t0 = time.perf_counter()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            logits = model(
                batch["stats_a"].to(device), batch["padded_a"].to(device), batch["len_a"].to(device),
                batch["stats_b"].to(device), batch["padded_b"].to(device), batch["len_b"].to(device),
            )
            loss = bce(logits, batch["labels"].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    batch["stats_a"].to(device), batch["padded_a"].to(device), batch["len_a"].to(device),
                    batch["stats_b"].to(device), batch["padded_b"].to(device), batch["len_b"].to(device),
                )
                all_logits.append(logits.cpu().numpy())
                all_labels.append(batch["labels"].numpy())
        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels)
        val_auc = roc_auc_score(all_labels, all_logits)
        print(f"  epoch {epoch:2d}  train_loss={total_loss/n_batches:.4f}  "
              f"val_pairwise_AUC={val_auc:.4f}  ({time.perf_counter()-t0:.1f}s)")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out_dir = Path("two_sample/artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model_final.pt")
    torch.save(best_state, out_dir / "model.pt")
    print(f"best val_pairwise_AUC={best_val_auc:.4f} -> saved as {out_dir}/model.pt "
          f"(final-epoch state also saved as model_final.pt)")

    # persist exact OOF split so downstream feature/incremental-value tests
    # can guarantee no series seen during training is used for evaluation
    np.savez(out_dir / "split_ids.npz", train_ids=train_ids, val_ids=val_ids)
    print(f"saved split ids ({len(train_ids)} train / {len(val_ids)} val) -> {out_dir}/split_ids.npz")

    return model


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

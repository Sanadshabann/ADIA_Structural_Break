"""Trains the meta-GRU temporal-evidence-integration model (Experiment 1,
per external review) on the genuinely-OOF evidence base
(artifacts/meta_gru_base_val.parquet, built by scripts/build_meta_gru_base.py
-- S1/S2 predictions from models that never saw these series during
their own training).

Nested split: the ~2000-series OOF val set is split again 80/20 into
meta-train/meta-val, so the meta-GRU is evaluated on series its own
inputs (S1, S2) were OOF for AND that the meta-GRU itself never trained
on.

Saves the checkpoint with the best meta-VAL TS-AUC (not the final epoch
-- established lesson from the two-sample model this session), for each
point on a tiny hidden-dim grid (16, 32).

Run: python -m meta_gru.train
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meta_gru.dataset import MetaGRUDataset, collate  # noqa: E402
from meta_gru.model import MetaGRU, masked_bce_per_series  # noqa: E402
from meta_gru.features import FEATURE_NAMES  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
N_EPOCHS = 500
PATIENCE = 60
BATCH_SIZE = 128
LR = 1e-3
HIDDEN_GRID = (32,)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, loader):
    model.eval()
    rows = []
    for batch in loader:
        logits = model(batch["features"].to(DEVICE))
        probs = torch.sigmoid(logits).cpu().numpy()
        for i, sid in enumerate(batch["ids"]):
            L = batch["lengths"][i].item()
            times = batch["times"][i]
            for j in range(L):
                rows.append((sid, times[j], probs[i, j]))
    df = pd.DataFrame(rows, columns=["id", "time", "score"]).set_index(["id", "time"])
    return df


def evaluate_auc(model, loader, target_df):
    pred = predict(model, loader)
    combined = pred.join(target_df[["target"]], how="inner")
    return ts_auc(combined, "score"), combined


def train_one(hidden_dim, train_loader, val_loader, val_target_df):
    model = MetaGRU(input_dim=len(FEATURE_NAMES), hidden_dim=hidden_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_auc, best_state, best_epoch = -1.0, None, -1
    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        t0 = time.perf_counter()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            logits = model(batch["features"].to(DEVICE))
            loss = masked_bce_per_series(logits, batch["target"].to(DEVICE), batch["mask"].to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        val_auc, _ = evaluate_auc(model, val_loader, val_target_df)
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"    epoch {epoch:3d}  loss={total_loss/n_batches:.4f}  val_TS-AUC={val_auc:.4f}  "
                  f"(best={best_auc:.4f}@{best_epoch})  ({time.perf_counter()-t0:.1f}s)")
        if epoch - best_epoch >= PATIENCE:
            print(f"    early stop at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    model.load_state_dict(best_state)
    return model, best_auc, best_epoch


def main():
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    all_val_ids = base.index.get_level_values("id").unique().values

    meta_train_idx, meta_val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_val_ids, groups=all_val_ids)
    )
    meta_train_ids, meta_val_ids = all_val_ids[meta_train_idx], all_val_ids[meta_val_idx]
    print(f"{len(meta_train_ids)} meta-train / {len(meta_val_ids)} meta-val series "
          f"(nested split of the S1/S2-OOF val set)")

    train_ds = MetaGRUDataset(meta_train_ids, base)
    val_ds = MetaGRUDataset(meta_val_ids, base)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)
    val_target_df = base.loc[base.index.get_level_values("id").isin(meta_val_ids), ["target"]]

    print(f"\nbaseline fixed-blend TS-AUC on this meta-val subset (for reference):")
    for alpha in (0.0, 0.5, 0.8, 1.0):
        blend = base.loc[base.index.get_level_values("id").isin(meta_val_ids)].copy()
        blend["score"] = alpha * blend["s1_score"] + (1 - alpha) * blend["s2_score"]
        print(f"  alpha={alpha:.1f}  TS-AUC={ts_auc(blend[['score','target']], 'score'):.4f}")

    results = {}
    out_dir = Path("meta_gru/artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    for hidden_dim in HIDDEN_GRID:
        print(f"\n=== training MetaGRU hidden_dim={hidden_dim} ===")
        model, best_auc, best_epoch = train_one(hidden_dim, train_loader, val_loader, val_target_df)
        print(f"  best val TS-AUC={best_auc:.4f} at epoch {best_epoch}")
        results[hidden_dim] = best_auc
        torch.save(model.state_dict(), out_dir / f"model_h{hidden_dim}.pt")

    best_hidden = max(results, key=results.get)
    print(f"\nbest config: hidden_dim={best_hidden}  val TS-AUC={results[best_hidden]:.4f}")
    np.savez(out_dir / "split_ids.npz", meta_train_ids=meta_train_ids, meta_val_ids=meta_val_ids)
    with open(out_dir / "best_config.txt", "w") as f:
        f.write(str(best_hidden))
    print(f"saved -> {out_dir}/")


if __name__ == "__main__":
    main()

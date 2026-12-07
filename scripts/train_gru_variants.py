"""Solution 2 ablations S2-E/F/G/H (docs/modeling_approaches.md): compare
unconstrained / soft-monotonicity / hazard-cumulative scoring on the SAME
architecture (CausalGRUDetector, S2-A's), per the spec's Exp 5 methodology --
isolate the scoring-variant effect from architecture changes. Optionally add
a within-timestep pairwise ranking loss (S2-H) on top of whichever variant.

Run: python scripts/train_gru_variants.py <scoring> [--rank] [sample_n]
  scoring in {unconstrained, soft_mono, hazard}
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.dataset import SeriesDataset, collate  # noqa: E402
from model_gru.features import batch_online_features, historical_stats  # noqa: E402
from model_gru.model import CausalGRUDetector, hazard_cumulative_prob  # noqa: E402
from model_gru.scaling import FeatureScaler  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
N_EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
SCALER_FIT_N = 500
LAMBDA_MONO = 0.1
LAMBDA_RANK = 0.5
RANK_TIMESTEPS_PER_BATCH = 5
RANK_PAIRS_PER_TIMESTEP = 4
EPS = 1e-6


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


def compute_probs(logits: torch.Tensor, scoring: str) -> torch.Tensor:
    if scoring == "hazard":
        return hazard_cumulative_prob(logits)
    return torch.sigmoid(logits)


def bce_loss(probs: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, scoring: str):
    if scoring == "hazard":
        # probs are already post-accumulation probabilities, not logits -- use
        # binary_cross_entropy directly (clamped for stability).
        p = probs.clamp(EPS, 1 - EPS)
        per_elem = F.binary_cross_entropy(p, labels, reduction="none") * mask
    else:
        per_elem = F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * mask
    return per_elem.sum() / mask.sum()


def mono_penalty(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """S2-F: penalize p_t decreasing vs p_{t-1}."""
    diff = probs[:, :-1] - probs[:, 1:]  # positive when p decreases
    pair_mask = mask[:, :-1] * mask[:, 1:]
    penalty = F.relu(diff) * pair_mask
    denom = pair_mask.sum().clamp(min=1.0)
    return penalty.sum() / denom


def ranking_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """S2-H: within-timestep pairwise ranking loss on pre-sigmoid logits.
    Samples a subset of timestep columns and pos/neg pairs per batch for
    tractability (see docs/s2_ablation_results.md for the trade-off)."""
    B, T = logits.shape
    device = logits.device
    losses = []
    cols = torch.randperm(T, device=device)[:RANK_TIMESTEPS_PER_BATCH]
    for t in cols.tolist():
        valid = mask[:, t] > 0
        pos = valid & (labels[:, t] > 0.5)
        neg = valid & (labels[:, t] <= 0.5)
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        if n_pos == 0 or n_neg == 0:
            continue
        pos_idx = pos.nonzero(as_tuple=True)[0]
        neg_idx = neg.nonzero(as_tuple=True)[0]
        k = min(RANK_PAIRS_PER_TIMESTEP, n_pos, n_neg)
        p_sel = pos_idx[torch.randint(0, n_pos, (k,), device=device)]
        n_sel = neg_idx[torch.randint(0, n_neg, (k,), device=device)]
        a_pos = logits[p_sel, t]
        a_neg = logits[n_sel, t]
        losses.append(F.softplus(-(a_pos - a_neg)).mean())
    if not losses:
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, loader, scoring: str) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        online_feats = batch["online_feats"].to(DEVICE)
        context = batch["context"].to(DEVICE)
        lengths = batch["lengths"]
        logits = model(online_feats, context, lengths)
        probs = compute_probs(logits, scoring).cpu().numpy()
        for i, sid in enumerate(batch["ids"]):
            length = lengths[i].item()
            for j in range(length):
                rows.append((sid, batch["times"][i, j], probs[i, j]))
    pred_df = pd.DataFrame(rows, columns=["id", "time", "score"]).set_index(["id", "time"])
    return pred_df


def main(scoring: str, use_rank: bool, sample_n: int | None = None):
    assert scoring in ("unconstrained", "soft_mono", "hazard")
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
    tag = f"{scoring}{'+rank' if use_rank else ''}"
    print(f"[{tag}] train ids: {len(train_ids)}, val ids: {len(val_ids)}, device: {DEVICE}")

    scaler = fit_scaler(train_ids, X)
    train_ds = SeriesDataset(train_ids, X, y, scaler=scaler)
    val_ds = SeriesDataset(val_ids, X, y, scaler=scaler)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    online_dim = train_ds[0]["online_feats"].shape[1]
    ctx_dim = train_ds[0]["context"].shape[0]
    model = CausalGRUDetector(online_dim, ctx_dim, hidden_size=64, num_layers=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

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
            probs = compute_probs(logits, scoring)
            loss = bce_loss(probs, logits, labels, mask, scoring)
            if scoring == "soft_mono":
                loss = loss + LAMBDA_MONO * mono_penalty(probs, mask)
            if use_rank:
                loss = loss + LAMBDA_RANK * ranking_loss(logits, labels, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * mask.sum().item()
            total_count += mask.sum().item()

            if use_rank and DEVICE == "cuda":
                # Ranking loss's per-batch small tensor allocations appear to
                # fragment GPU memory over an epoch on this WSL2 setup,
                # eventually triggering intermittent cuDNN/cuBLAS failures
                # (see docs/pipeline_v1.md). Periodic release mitigates it.
                torch.cuda.empty_cache()

        train_loss = total_loss / total_count
        pred_df = evaluate(model, val_loader, scoring)
        val_df = pred_df.join(val_target, how="inner")
        val_ts_auc = ts_auc(val_df, "score")
        print(
            f"[{tag}] epoch {epoch:2d}  train_loss={train_loss:.4f}  "
            f"val_TS-AUC={val_ts_auc:.4f}  ({time.perf_counter() - t0:.1f}s)"
        )

    out_dir = Path(f"artifacts/model_gru_{scoring}{'_rank' if use_rank else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    joblib.dump(scaler, out_dir / "scaler.joblib")
    print(f"[{tag}] saved to {out_dir}")


if __name__ == "__main__":
    args = sys.argv[1:]
    scoring = args[0]
    use_rank = "--rank" in args
    rest = [a for a in args[1:] if a != "--rank"]
    sample_n = int(rest[0]) if rest else None
    main(scoring, use_rank, sample_n)

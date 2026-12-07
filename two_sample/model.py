"""Siamese matched-window discrepancy model: a shared encoder phi(window)
with two branches -- a DeepSets-style distribution branch (fixed summary
statistics, order-invariant) and a small masked-Conv1d dependence branch
(captures autocorrelation/dependence structure, the regime this
project's own diagnostics suggest dominates the break mixture) -- applied
to both a current window and a historical reference window, compared via
a small MLP head. Genuinely different from the earlier MMD-CUSUM
experiment: MMD-CUSUM was the same "compare windows to history" idea with
a fixed RBF kernel; this uses a *trained*, task-specific embedding.

Variable window length handled via masked pooling (same pattern as
model_gru/historical_encoder.py's HistoricalCNNEncoder) so one shared
model serves every scale.
"""
import numpy as np
import torch
import torch.nn as nn

WINDOW_STATS_DIM = 9  # mean, std, skew-ish, kurt-ish, 5 quantiles
NEG_INF = -1e9


def window_summary_stats(window: np.ndarray) -> np.ndarray:
    """Fixed-size, order-invariant summary of a window -- the DeepSets-lite
    branch's input, computed once per window (cheap, no need for a learned
    permutation-invariant aggregator given how few points a window has)."""
    w = np.asarray(window, dtype=np.float64)
    mean = w.mean()
    std = w.std() + 1e-6
    z = (w - mean) / std
    skew = float((z**3).mean())
    kurt = float((z**4).mean()) - 3.0
    q = np.quantile(w, [0.1, 0.25, 0.5, 0.75, 0.9])
    return np.array([mean, std, skew, kurt, *q], dtype=np.float32)


class DependenceBranch(nn.Module):
    def __init__(self, out_dim: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.proj = nn.Linear(32, out_dim)

    def forward(self, padded: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """padded: [B, L_max] (zero-padded, right-aligned start), lengths: [B]."""
        B, L = padded.shape
        mask = (torch.arange(L, device=padded.device)[None, :] < lengths[:, None]).float()
        x = padded.unsqueeze(1)
        feat = self.conv(x)  # [B, 16, L]
        mask_c = mask.unsqueeze(1)
        avg = (feat * mask_c).sum(dim=2) / mask_c.sum(dim=2).clamp(min=1.0)
        masked_feat = feat.masked_fill(mask_c == 0, NEG_INF)
        mx, _ = masked_feat.max(dim=2)
        pooled = torch.cat([avg, mx], dim=1)  # [B, 32]
        return self.proj(pooled)


class WindowEncoder(nn.Module):
    def __init__(self, embed_dim: int = 16):
        super().__init__()
        self.dist_mlp = nn.Sequential(
            nn.Linear(WINDOW_STATS_DIM, 32), nn.ReLU(),
            nn.Linear(32, embed_dim),
        )
        self.dep_branch = DependenceBranch(embed_dim)

    def forward(self, stats: torch.Tensor, padded: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb_a = self.dist_mlp(stats)
        emb_b = self.dep_branch(padded, lengths)
        return torch.cat([emb_a, emb_b], dim=-1)  # [B, 2*embed_dim]


class TwoSampleModel(nn.Module):
    def __init__(self, embed_dim: int = 16):
        super().__init__()
        self.encoder = WindowEncoder(embed_dim)
        comp_dim = 4 * embed_dim  # |diff| and product, each 2*embed_dim
        self.head = nn.Sequential(
            nn.Linear(comp_dim, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, stats_a, padded_a, len_a, stats_b, padded_b, len_b) -> torch.Tensor:
        emb_a = self.encoder(stats_a, padded_a, len_a)
        emb_b = self.encoder(stats_b, padded_b, len_b)
        comp = torch.cat([torch.abs(emb_a - emb_b), emb_a * emb_b], dim=-1)
        return self.head(comp).squeeze(-1)  # raw logit

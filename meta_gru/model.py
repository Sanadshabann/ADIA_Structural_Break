"""Small causal GRU that integrates an existing low-dimensional evidence
vector (meta_gru/features.py) over time into P(break has occurred by t).
No bidirectionality, no future access -- nn.GRU with batch_first and
right-padding is causal by construction (padding after the real sequence
cannot influence earlier hidden states)."""
import torch
import torch.nn as nn


class MetaGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 16, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, input_dim] (right-padded). Returns logits [B, T]."""
        out, _ = self.gru(x)
        return self.head(out).squeeze(-1)


def masked_bce_per_series(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-series-normalized BCE so long series don't dominate the loss
    purely by having more rows (per external review)."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = bce * mask
    per_series = bce.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return per_series.mean()

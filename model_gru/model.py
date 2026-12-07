"""Causal GRU detector -- Solution 2, ablation S2-A (docs/modeling_approaches.md):
explicit historical stats concatenated with online features at every step
(Option A), unconstrained sigmoid output. Scoring-variant experiments
(soft-monotonicity, hazard accumulation -- S2-F/G) build on `forward`'s raw
logits without changing the architecture.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from model_gru.historical_encoder import HistoricalCNNEncoder


class CausalGRUDetector(nn.Module):
    def __init__(self, online_dim: int, context_dim: int, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=online_dim + context_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, online_feats: torch.Tensor, context: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """online_feats: [B, T, online_dim], context: [B, context_dim],
        lengths: [B] (true, unpadded length per series). Returns raw logits
        [B, T] (pre-sigmoid) -- padded positions are garbage, mask them in the loss."""
        B, T, _ = online_feats.shape
        context_expanded = context.unsqueeze(1).expand(B, T, -1)
        v = torch.cat([online_feats, context_expanded], dim=-1)

        packed = pack_padded_sequence(v, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T)

        return self.head(out).squeeze(-1)


class CausalGRUDetectorWithEncoder(nn.Module):
    """S2-B/C: adds a learned HistoricalCNNEncoder embedding z_H, concatenated
    with the explicit historical stats s_H (c_H = [z_H, s_H]) -- see
    docs/modeling_approaches.md's "hybrid setup is safer" recommendation."""

    def __init__(
        self, online_dim: int, context_dim: int, embedding_dim: int = 64,
        hidden_size: int = 64, num_layers: int = 1,
    ):
        super().__init__()
        self.encoder = HistoricalCNNEncoder(embedding_dim)
        self.gru = nn.GRU(
            input_size=online_dim + context_dim + embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(
        self, online_feats: torch.Tensor, context: torch.Tensor,
        hist_padded: torch.Tensor, hist_lengths: torch.Tensor, lengths: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = online_feats.shape
        z_h = self.encoder(hist_padded, hist_lengths)  # [B, embedding_dim]
        c_h = torch.cat([z_h, context], dim=-1)
        c_h_expanded = c_h.unsqueeze(1).expand(B, T, -1)
        v = torch.cat([online_feats, c_h_expanded], dim=-1)

        packed = pack_padded_sequence(v, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T)

        return self.head(out).squeeze(-1)


def hazard_cumulative_prob(logits: torch.Tensor) -> torch.Tensor:
    """S2-G: interpret sigmoid(logit_t) as instantaneous hazard q_t, accumulate
    via log-survival for numerical stability. Guarantees p_t is non-decreasing
    in t by construction (see docs/modeling_approaches.md 'Monotonicity variants')."""
    log_survival_terms = torch.nn.functional.logsigmoid(-logits)  # log(1 - q_t)
    log_survival = torch.cumsum(log_survival_terms, dim=-1)
    return 1.0 - torch.exp(log_survival)

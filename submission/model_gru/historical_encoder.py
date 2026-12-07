"""S2-B/C (docs/modeling_approaches.md): a learned CNN encoder over the
historical segment, producing a fixed-size embedding z_H. Historical segments
vary in length (1,000-5,000) -- batched via zero-padding, with *masked*
pooling so padding doesn't bias the pooled statistics (plain
AdaptiveAvgPool1d would average in the padding zeros).

Bidirectional/non-causal processing of the historical segment is legitimate
here (unlike the online segment): the entire historical segment is known
up front before online monitoring starts.
"""
import torch
import torch.nn as nn

NEG_INF = -1e9


class HistoricalCNNEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, hist_padded: torch.Tensor, hist_lengths: torch.Tensor) -> torch.Tensor:
        """hist_padded: [B, L_max] (zero-padded), hist_lengths: [B]. Returns
        z_H: [B, embedding_dim]."""
        B, L = hist_padded.shape
        mask = (torch.arange(L, device=hist_padded.device)[None, :] < hist_lengths[:, None]).float()

        x = hist_padded.unsqueeze(1)  # [B, 1, L]
        feat = self.conv(x)  # [B, 64, L]
        mask_c = mask.unsqueeze(1)  # [B, 1, L]

        avg = (feat * mask_c).sum(dim=2) / mask_c.sum(dim=2).clamp(min=1.0)
        masked_feat = feat.masked_fill(mask_c == 0, NEG_INF)
        mx, _ = masked_feat.max(dim=2)

        pooled = torch.cat([avg, mx], dim=1)  # [B, 128]
        return self.proj(pooled)

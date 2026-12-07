"""Small dilated-Conv1d encoder pretrained on synthetic change detection
-- Kill Switch #1: can it even separate synthetic change types from each
other? (Not causal -- this is whole-window pretraining, matching the
two_sample WindowEncoder's non-causal batch-research-phase convention.)"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from synth_pretrain.generator import TRANSFORM_TYPES

N_TYPES = len(TRANSFORM_TYPES)


class SynthEncoder(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=7, padding=6, dilation=2)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=7, padding=12, dilation=4)
        self.head_change = nn.Linear(hidden, 1)
        self.head_type = nn.Linear(hidden, N_TYPES)
        self.hidden = hidden

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x, mask: [B, T]. Returns pooled embedding [B, hidden]."""
        h = x.unsqueeze(1)
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))  # [B, hidden, T]
        mask_e = mask.unsqueeze(1)
        pooled = (h * mask_e).sum(-1) / mask_e.sum(-1).clamp(min=1.0)
        return pooled

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        pooled = self.embed(x, mask)
        return self.head_change(pooled).squeeze(-1), self.head_type(pooled)

"""Dataset/collate for TwoSampleModel training -- wraps the
(current, reference, label) pair list from pair_sampling.py."""
import numpy as np
import torch
from torch.utils.data import Dataset

from two_sample.model import window_summary_stats


class PairDataset(Dataset):
    def __init__(self, pairs: list[dict]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        return {
            "current": np.array(p["current"], dtype=np.float32),
            "reference": np.array(p["reference"], dtype=np.float32),
            "label": float(p["label"]),
        }


def collate(batch: list[dict]) -> dict:
    B = len(batch)
    len_a = torch.tensor([len(b["current"]) for b in batch], dtype=torch.long)
    len_b = torch.tensor([len(b["reference"]) for b in batch], dtype=torch.long)
    max_a, max_b = int(len_a.max()), int(len_b.max())

    padded_a = torch.zeros(B, max_a)
    padded_b = torch.zeros(B, max_b)
    stats_a = torch.zeros(B, 9)
    stats_b = torch.zeros(B, 9)
    labels = torch.zeros(B)

    for i, b in enumerate(batch):
        la, lb = len(b["current"]), len(b["reference"])
        padded_a[i, :la] = torch.from_numpy(b["current"])
        padded_b[i, :lb] = torch.from_numpy(b["reference"])
        stats_a[i] = torch.from_numpy(window_summary_stats(b["current"]))
        stats_b[i] = torch.from_numpy(window_summary_stats(b["reference"]))
        labels[i] = b["label"]

    return {
        "stats_a": stats_a, "padded_a": padded_a, "len_a": len_a,
        "stats_b": stats_b, "padded_b": padded_b, "len_b": len_b,
        "labels": labels,
    }

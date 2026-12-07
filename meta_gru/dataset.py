import numpy as np
import torch
from torch.utils.data import Dataset

from meta_gru.features import build_evidence_features


class MetaGRUDataset(Dataset):
    """base_df: (id, time)-indexed with columns s1_score, s2_score,
    bocpd_score, scale_log_diff, rel_t, target -- one row per series is
    NOT required to be pre-sorted globally, but must be sortable by time
    within each id (guaranteed by the underlying parquet's construction)."""

    def __init__(self, ids, base_df):
        self.ids = list(ids)
        self.base_df = base_df

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        df = self.base_df.xs(sid, level="id").sort_index()
        feats = build_evidence_features(
            df["s1_score"].values, df["s2_score"].values,
            df["bocpd_score"].values, df["scale_log_diff"].values,
            df.index.values.astype(np.float64),
        )
        target = df["target"].values.astype(np.float32)
        return {
            "features": torch.from_numpy(feats),
            "target": torch.from_numpy(target),
            "id": sid,
            "length": len(df),
            "times": df.index.values,
        }


def collate(batch):
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    n_feat = batch[0]["features"].shape[1]
    B = len(batch)

    features = torch.zeros(B, max_len, n_feat)
    target = torch.zeros(B, max_len)
    mask = torch.zeros(B, max_len)
    ids, times = [], []
    for i, b in enumerate(batch):
        L = b["length"]
        features[i, :L] = b["features"]
        target[i, :L] = b["target"]
        mask[i, :L] = 1.0
        ids.append(b["id"])
        times.append(b["times"])
    return {"features": features, "target": target, "mask": mask, "lengths": lengths, "ids": ids, "times": times}

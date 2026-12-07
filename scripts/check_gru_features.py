"""Parity check: model_gru.features.batch_online_features (vectorized, used
for training) must exactly match OnlineFeatureState (incremental, used for
streaming inference) -- any mismatch is a train/inference skew bug."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_gru.features import OnlineFeatureState, batch_online_features  # noqa: E402


def check(x_online, label):
    batch = batch_online_features(x_online)
    state = OnlineFeatureState()
    incremental = np.stack([state.update(float(v)) for v in x_online])
    max_diff = np.max(np.abs(batch - incremental))
    status = "OK" if max_diff < 1e-5 else "MISMATCH"
    print(f"{label}: max abs diff = {max_diff:.2e} -> {status}")
    if status == "MISMATCH":
        idx = np.unravel_index(np.argmax(np.abs(batch - incremental)), batch.shape)
        print(f"  worst at index {idx}: batch={batch[idx]}, incremental={incremental[idx]}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    check(rng.normal(size=200), "random normal, T=200")
    check(rng.standard_t(df=2, size=500), "heavy-tailed t(2), T=500")
    check(rng.normal(size=3), "very short, T=3")
    check(np.concatenate([rng.normal(size=100), rng.normal(loc=3, size=100)]), "mean-shift, T=200")

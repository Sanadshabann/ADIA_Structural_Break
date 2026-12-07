"""Robust (median/IQR) feature scaling for the GRU inputs. Plain mean/std
standardization is a bad fit here: EDA (docs/eda_findings.md sec. 4) found
per-series excess kurtosis up to ~4,784 and raw values up to ~69 std devs --
a few pathological series would otherwise dominate the fitted mean/std.
RobustScaler is fit once on a training subsample and reused for both training
and streaming inference (saved via joblib alongside the model checkpoint).
"""
import numpy as np
from sklearn.preprocessing import RobustScaler

CLIP = 20.0  # post-scale clip, bounds gradients against residual extreme outliers


class FeatureScaler:
    def __init__(self):
        self.online_scaler = RobustScaler()
        self.context_scaler = RobustScaler()

    def fit(self, online_feats_list, context_list) -> "FeatureScaler":
        online_stacked = np.concatenate(online_feats_list, axis=0)
        context_stacked = np.stack(context_list, axis=0)
        self.online_scaler.fit(online_stacked)
        self.context_scaler.fit(context_stacked)
        return self

    def transform_online(self, arr: np.ndarray) -> np.ndarray:
        out = self.online_scaler.transform(arr)
        return np.clip(out, -CLIP, CLIP).astype(np.float32)

    def transform_context(self, arr: np.ndarray) -> np.ndarray:
        out = self.context_scaler.transform(arr.reshape(1, -1))[0]
        return np.clip(out, -CLIP, CLIP).astype(np.float32)

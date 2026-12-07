"""Single-row ExtraTrees predictor over the flattened trees exported by
scripts/train_final_trees.py::export_et. sklearn's predict_proba costs ~4ms per
single row (joblib + validation overhead); a direct traversal is ~10x faster
and returns the same probability (mean over trees of the leaf class-1
fraction, which is what sklearn's forest predict_proba computes)."""
import numpy as np


class FastET:
    def __init__(self, path):
        z = np.load(path)
        self.feature = z["feature"]
        self.threshold = z["threshold"]
        self.left = z["left"]
        self.right = z["right"]
        self.p1 = z["p1"]
        self.roots = z["offsets"][:-1]

    def predict(self, x):
        """x: 1-D float32 feature vector (same order as training)."""
        feat, thr, left, right = self.feature, self.threshold, self.left, self.right
        total = 0.0
        for off in self.roots:
            n = 0
            while left[off + n] != -1:
                n = left[off + n] if x[feat[off + n]] <= thr[off + n] else right[off + n]
            total += self.p1[off + n]
        return total / len(self.roots)

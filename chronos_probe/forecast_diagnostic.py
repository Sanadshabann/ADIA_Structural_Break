"""Genuinely different use of Chronos from diagnostic.py's embedding
distance: use its actual forecasting objective. Forecast a quantile band
for the immediate next `prediction_length` steps from the historical
segment alone, then check whether the ACTUAL first `prediction_length`
online observations fall inside or outside that predicted band.

Motivation: diagnostic.py compared historical vs. the *final* window of
online (embedding distance) and found nothing. This tests the *immediate*
online window instead, via genuine short-horizon forecasting rather than a
repurposed internal representation -- short-horizon forecasts are usually
tight/informative (unlike naively forecasting hundreds of steps ahead,
where uncertainty balloons and any real value looks "unsurprising"). If
this works, it could specifically catch the immediate/early breaks
Finding 2 flagged as this project's biggest blind spot (docs/prediction_analysis.md).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chronos import ChronosPipeline  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SERIES = 500
HIST_CONTEXT = 512
FORECAST_LEN = 64
QUANTILE_LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]


def surprise_score(actual: np.ndarray, quantiles: np.ndarray) -> dict:
    """quantiles: [len(QUANTILE_LEVELS), horizon]. Several candidate scores
    computed on the actual points falling within this forecast horizon."""
    q10, q25, med, q75, q90 = quantiles
    n = len(actual)
    iqr = np.maximum(q75[:n] - q25[:n], 1e-6)
    z = np.abs(actual - med[:n]) / iqr
    exceed_80 = ((actual < q10[:n]) | (actual > q90[:n])).mean()
    return {
        "mean_abs_z": float(z.mean()),
        "max_abs_z": float(z.max()),
        "exceed_80ci_rate": float(exceed_80),
    }


def main(model_name: str = "amazon/chronos-t5-tiny"):
    print(f"Loading {model_name} (device={DEVICE})...")
    pipeline = ChronosPipeline.from_pretrained(model_name, device_map=DEVICE, torch_dtype=torch.float32)

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    rng = np.random.default_rng(0)
    ids = rng.choice(y_index.index.values, size=N_SERIES, replace=False)

    labels, scores = [], []
    for sid in ids:
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values[-HIST_CONTEXT:]
        online = s.loc[s.period == 2, "value"].values
        if len(online) < 8:
            continue
        horizon = min(FORECAST_LEN, len(online))

        hist_t = torch.tensor(hist, dtype=torch.float32)
        with torch.no_grad():
            quantiles, _ = pipeline.predict_quantiles(
                [hist_t], prediction_length=horizon, quantile_levels=QUANTILE_LEVELS
            )
        # quantiles: [1, horizon, n_quantiles] -> [n_quantiles, horizon]
        q = quantiles[0].numpy().T

        actual = online[:horizon]
        broke = int(y_index.loc[sid, "tau_index"] != -1)
        labels.append(broke)
        scores.append(surprise_score(actual, q))

    labels = np.array(labels)
    print(f"\nn={len(labels)}, break rate={labels.mean():.3f}")
    for key in scores[0].keys():
        vals = np.array([s[key] for s in scores])
        auc = roc_auc_score(labels, vals)
        print(f"  {key:18s} AUC={auc:.4f}  broke={vals[labels==1].mean():.4f}  no_break={vals[labels==0].mean():.4f}")


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "amazon/chronos-t5-tiny"
    main(model_name)

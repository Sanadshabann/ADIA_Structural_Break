"""Builds a "historical phenotype" table (per external review's idea #6):
descriptors computed *exclusively* from each series' historical segment
(never touches online/labels), for correlating against per-series model
performance later. If S1 dominates on some historical regime and S2 on
another, or if ranking errors cluster on a specific regime, this table is
what makes that discoverable.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import fit_ar_bic, _ar_residuals  # noqa: E402

DATA = "Data"
ACF_LAGS = (1, 2, 3, 5, 10)
LJUNG_BOX_LAGS = 10


def _acf(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag:
        return 0.0
    a, b = arr[:-lag], arr[lag:]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _ljung_box_stat(arr: np.ndarray, max_lag: int = LJUNG_BOX_LAGS) -> float:
    n = len(arr)
    if n <= max_lag + 1:
        return 0.0
    q = 0.0
    for k in range(1, max_lag + 1):
        rk = _acf(arr, k)
        q += rk**2 / (n - k)
    return float(n * (n + 2) * q)


def _spectral_entropy(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 8:
        return 0.0
    spec = np.abs(np.fft.rfft(arr - arr.mean()))**2
    spec = spec[1:]  # drop DC component
    p = spec / (spec.sum() + 1e-12)
    p = p[p > 0]
    ent = -np.sum(p * np.log(p))
    return float(ent / np.log(len(p) + 1e-12)) if len(p) > 1 else 0.0


def _trend_strength(arr: np.ndarray) -> float:
    n = len(arr)
    t = np.arange(n, dtype=np.float64)
    if n < 3 or arr.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(t, arr)[0, 1]**2)  # R^2 of a linear trend fit


def series_phenotype(hist: np.ndarray) -> dict:
    arr = np.asarray(hist, dtype=np.float64)
    n = len(arr)

    order, coeffs = fit_ar_bic(arr)
    resid = _ar_residuals(arr, order, coeffs, start=order)
    tss = float(np.sum((arr[order:] - arr[order:].mean())**2)) if n > order else 1.0
    rss = float(np.sum(resid**2))
    ar_r2 = 1.0 - rss / max(tss, 1e-9)

    abs_resid = np.abs(resid)
    sq_resid = resid**2

    tail_2sigma = float(np.mean(np.abs(arr) > 2))
    tail_3sigma = float(np.mean(np.abs(arr) > 3))

    return {
        "hist_length": n,
        "ar_order": order,
        "ar_r2": ar_r2,
        **{f"acf_{lag}": _acf(arr, lag) for lag in ACF_LAGS},
        "ljung_box": _ljung_box_stat(arr),
        "acf1_abs_resid": _acf(abs_resid, 1),  # volatility clustering
        "acf1_sq_resid": _acf(sq_resid, 1),  # ARCH-like clustering
        "kurtosis": float(kurtosis(arr)) if n >= 8 else 0.0,
        "skew": float(skew(arr)) if n >= 8 else 0.0,
        "tail_2sigma": tail_2sigma,
        "tail_3sigma": tail_3sigma,
        "spectral_entropy": _spectral_entropy(arr),
        "trend_strength_r2": _trend_strength(arr),
    }


def main(sample_n: int | None = None, out_suffix: str = "", ids_path: str | None = None):
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    if ids_path is not None:
        all_ids = np.load(ids_path, allow_pickle=True)
    else:
        y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
        all_ids = y_index.index.values
        if sample_n is not None:
            rng = np.random.default_rng(0)
            all_ids = rng.choice(all_ids, size=sample_n, replace=False)

    t0 = time.perf_counter()
    rows = []
    for i, sid in enumerate(all_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        rows.append({"id": sid, **series_phenotype(hist)})
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(all_ids)} ({time.perf_counter() - t0:.1f}s)")

    df = pd.DataFrame(rows).set_index("id")
    out_path = Path(f"artifacts/historical_phenotype{out_suffix}.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"Built {df.shape} in {time.perf_counter()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(sample_n)

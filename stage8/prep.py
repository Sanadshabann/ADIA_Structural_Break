"""Stage 8 prep: per-series arrays for GPU-side view construction
(docs/reference_likelihood_encoder.md).

Everything the GPU needs to re-run the EXACT whitening pipeline
(whitening/model.py: AR(BIC, no intercept) -> EWMA variance incl. the
current residual -> ECDF PIT vs sorted historical z -> normal score) on
arbitrary (possibly synthetically altered) query segments, so synthetic and
real queries are processed identically. Plus stored full-length views for
real data, and a history-only phenotype KNN for cross-series hard splices.

Run: python -m stage8.prep
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import (EWMA_HALFLIFE_FRAC, MAX_AR_ORDER, _ar_residuals, _ewma_variance,  # noqa: E402
                             _pit_normal_score, build_whitening_stream_full, historical_whitening_fit)

CACHE = Path("stage8/cache")


def _one(args):
    sid, hist, online = args
    hist = hist.astype(np.float64)
    online = online.astype(np.float64)
    fit = historical_whitening_fit(hist)
    order, coeffs = fit["order"], fit["coeffs"]
    resid_h = _ar_residuals(hist, order, coeffs, start=order)
    halflife = max(len(resid_h) * EWMA_HALFLIFE_FRAC, 5.0)
    init = float(np.var(resid_h[: max(len(resid_h) // 10, 5)])) if len(resid_h) >= 10 else float(np.var(resid_h) + 1e-6)
    var_h = _ewma_variance(resid_h, halflife, init)
    z_pit_on, sigma_on = build_whitening_stream_full(online, fit)
    nh, no = len(hist), len(online)
    x = np.concatenate([hist, online])
    var = np.concatenate([np.full(order, var_h[0]), var_h, sigma_on ** 2])
    pit = np.concatenate([np.zeros(order), fit["z_pit_hist"], z_pit_on])
    mu, sd = hist.mean(), hist.std() + 1e-12
    med = np.median(hist)
    mad = np.median(np.abs(hist - med)) * 1.4826 + 1e-8
    ls_mu = np.log(np.sqrt(var_h)).mean()
    d = (hist - mu) / sd
    a = np.abs(d) - np.abs(d).mean()

    def acf(v, k):
        return float(np.dot(v[:-k], v[k:]) / (np.dot(v, v) + 1e-12))
    pheno = [acf(d, 1), acf(d, 2), acf(d, 5), acf(a, 1), float((d ** 4).mean()), float((d ** 3).mean())]
    alpha = 1 - 0.5 ** (1.0 / max(halflife, 1e-6))
    c8 = np.zeros(MAX_AR_ORDER)
    c8[:order] = coeffs
    return dict(sid=sid, x=x, var=var, pit=pit, nh=nh, no=no, order=order, alpha=alpha, coeffs=c8,
                mu=mu, sd=sd, med=med, mad=mad, ls_mu=ls_mu, zs=fit["z_hist_sorted"], pheno=pheno,
                check=(online[:5], z_pit_on[:5]))


def main():
    X = pd.read_parquet("Data/X_train.parquet")
    tau = pd.read_parquet("Data/y_train_index.parquet")["tau_index"]
    jobs = [(sid, s.loc[s.period == 1, "value"].values, s.loc[s.period == 2, "value"].values)
            for sid, s in X.groupby(level="id")]
    del X
    with Pool(16) as pool:
        res = pool.map(_one, jobs, chunksize=32)
    res.sort(key=lambda r: r["sid"])
    n, L = len(res), max(len(r["x"]) for r in res)
    Z = max(len(r["zs"]) for r in res)
    out = {k: np.zeros((n, L), np.float32) for k in ("x", "var", "pit")}
    zs = np.full((n, Z), np.inf, np.float32)
    meta = np.zeros((n, 5), np.int64)  # sid, nh, no, order, tau_index
    fl = np.zeros((n, 7), np.float64)  # alpha, mu, sd, med, mad, ls_mu, nz
    coeffs = np.zeros((n, MAX_AR_ORDER), np.float64)
    pheno = np.zeros((n, 6), np.float64)
    for i, r in enumerate(res):
        m = len(r["x"])
        for k in ("x", "var", "pit"):
            out[k][i, :m] = r[k]
        zs[i, : len(r["zs"])] = r["zs"]
        meta[i] = (r["sid"], r["nh"], r["no"], r["order"], tau.loc[r["sid"]])
        fl[i] = (r["alpha"], r["mu"], r["sd"], r["med"], r["mad"], r["ls_mu"], len(r["zs"]))
        coeffs[i] = r["coeffs"]
        pheno[i] = r["pheno"]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "series.npz", **out, zs=zs, meta=meta, fl=fl, coeffs=coeffs, pheno=pheno)
    print(f"prep: {n} series, max len {L}, max nz {Z}", flush=True)


if __name__ == "__main__":
    main()

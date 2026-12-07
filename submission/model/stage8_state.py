"""Streaming port of the Stage-8 reference-conditioned likelihood-ratio encoder
(stage8/model.py RefLR, docs/reference_likelihood_encoder.md).

Per series, once (__init__): the float64 whitening fit exactly as
stage8/prep.py (AR-BIC -> EWMA -> ECDF-PIT), the history views
(raw = (x - median)/MAD, pit = in-sample PIT, lsc = log sigma - mean hist log
sigma) stored in float32 as in prep's series.npz, and each model's 48 encoded
history reference tokens.

Per point (update): the new AR residual / EWMA variance / PIT value (float64,
identical recursion to whitening.model.build_whitening_stream_full), the
158-point query window (views + query flag), and a forward pass of each
model; returns the mean probability over the model seeds.

Verified against the fp32 val predictions (stage8/model.py predict_fp32) by
scripts/verify_stage8_state.py.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stage8.model import HWIN, LTOT, NH_TOK, RefLR  # noqa: E402
from whitening.model import (EWMA_HALFLIFE_FRAC, _ar_residuals, _ewma_variance,  # noqa: E402
                             historical_whitening_fit)


def load_models(paths):
    models = []
    for p in paths:
        m = RefLR().eval()
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        models.append(m)
    return models


class Stage8State:
    def __init__(self, x_historical, models):
        hist = np.asarray(x_historical).astype(np.float64)
        fit = historical_whitening_fit(hist)
        self.order, self.coeffs = fit["order"], fit["coeffs"]
        resid_h = _ar_residuals(hist, self.order, self.coeffs, start=self.order)
        halflife = max(len(resid_h) * EWMA_HALFLIFE_FRAC, 5.0)
        init = (float(np.var(resid_h[: max(len(resid_h) // 10, 5)])) if len(resid_h) >= 10
                else float(np.var(resid_h) + 1e-6))
        var_h = _ewma_variance(resid_h, halflife, init)
        self.alpha = 1 - 0.5 ** (1.0 / max(halflife, 1e-6))
        self.var = fit["last_var"]
        self.zs = fit["z_hist_sorted"]
        self.nz = len(self.zs)
        self.nh = len(hist)
        self.med = np.median(hist)
        self.mad = np.median(np.abs(hist - self.med)) * 1.4826 + 1e-8
        self.ls_mu = np.log(np.sqrt(var_h)).mean()
        self.med32, self.mad32, self.ls_mu32 = np.float32(self.med), np.float32(self.mad), np.float32(self.ls_mu)
        cap = self.nh + 1100
        self.x = np.empty(cap, np.float64)
        self.x[: self.nh] = hist
        x32 = hist.astype(np.float32)
        self.views = np.zeros((4, cap), np.float32)  # raw, pit, lsc, query flag
        self.views[0, : self.nh] = (x32 - self.med32) / self.mad32
        pit_h = np.concatenate([np.zeros(self.order), fit["z_pit_hist"]]).astype(np.float32)
        var_all = np.concatenate([np.full(self.order, var_h[0]), var_h]).astype(np.float32)
        self.views[1, : self.nh] = pit_h
        self.views[2, : self.nh] = 0.5 * np.log(np.maximum(var_all, np.float32(1e-8))) - self.ls_mu32
        self.n = self.nh
        # 48 history reference windows (strictly before the online boundary)
        lo, hi = self.order + HWIN + 8, self.nh - 1
        ends = np.round(lo + np.linspace(0, 1, NH_TOK) * (hi - lo)).astype(np.int64)
        hw = np.stack([self.views[:, e - HWIN + 1: e + 1].copy() for e in ends])
        hw[:, 3, :] = 0.0
        self.models = models
        with torch.inference_mode():
            self.H = [m.encode_h(torch.from_numpy(hw)[None]) for m in models]

    def update(self, x):
        p = self.n
        if p >= self.x.shape[0]:
            self.x = np.concatenate([self.x, np.empty(1000)])
            self.views = np.concatenate([self.views, np.zeros((4, 1000), np.float32)], axis=1)
        self.x[p] = float(np.float32(x))  # data arrive as float32 values
        if self.order > 0:
            pred = sum(self.coeffs[k - 1] * self.x[p - k] for k in range(1, self.order + 1))
            r = self.x[p] - pred
        else:
            r = self.x[p]
        self.var = max(self.alpha * r ** 2 + (1 - self.alpha) * self.var, 1e-8)
        z = r / np.sqrt(self.var)
        u = np.searchsorted(self.zs, z, side="left") / (self.nz + 1)
        u = min(max(u, 1.0 / (self.nz + 1)), self.nz / (self.nz + 1))
        self.views[0, p] = (np.float32(self.x[p]) - self.med32) / self.mad32
        self.views[1, p] = np.float32(ndtri(u))
        self.views[2, p] = np.float32(0.5 * np.log(np.float32(self.var))) - self.ls_mu32
        self.views[3, p] = 1.0
        self.n = p + 1
        q = torch.from_numpy(np.ascontiguousarray(self.views[:, p - LTOT + 1: p + 1]))[None]
        nq = torch.tensor([p - self.nh + 1])
        with torch.inference_mode():
            probs = [torch.sigmoid(m(H, q, nq)[0]).item() for m, H in zip(self.models, self.H)]
        return float(np.mean(probs))

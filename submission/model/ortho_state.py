"""Streaming port of the Stage-6 orthogonal feature block (orthogonal/features.py:
SSA, MiniROCKET, complexity; raw + whitened representations; 138 columns).

Batch construction (research): each statistic is computed on the causal window
of the last w stream values ending at a position, z-scored against the same
statistic at ~256 reference positions whose windows lie entirely in history.

Streaming: everything that depends only on history -- the reference-position
mean/std of every statistic, SSA's mean reference singular-value profile,
ROCKET's per-channel bias (historical quantile) and reference PPV mean/std --
is computed ONCE in __init__. Each update() computes only the statistics of
the windows ending at the new point:
  SSA         window eigen-decomposition (w=32..256, L=8)
  complexity  zero-crossing / turning-point / runs statistics on the window
  ROCKET      252 new causal convolution outputs (84 kernels x dilations
              1,4,16), appended to per-channel indicator buffers; PPV = mean
              indicator over the last w positions
Verified against orthogonal/cache/*.parquet by scripts/verify_ortho_state.py.
"""
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orthogonal.features import (_ROCKET_W, EPS, REF_N, REF_OFFSET, ROCKET_DILATIONS,  # noqa: E402
                                 ROCKET_QUANTILES, SSA_L, WINDOWS, Z_CLIP, _entropy)

SSA_NAMES = ["frac1", "frac2", "frac3", "sv_entropy", "part_ratio", "profile_l1"]
CPLX_NAMES = ["zcr", "tp_rate", "runs_z"]


def _ref_positions(nh, w):
    start = REF_OFFSET + w - 1
    return np.linspace(start, nh - 1, num=min(REF_N, nh - start)).astype(np.int64)


def _ssa_q(W, L=SSA_L):
    """W: (n, w) windows -> normalised eigenvalue profile q (n, L), as in features.ssa."""
    W = W - W.mean(axis=1, keepdims=True)
    H = sliding_window_view(W, L, axis=1)
    C = np.einsum("nrl,nrm->nlm", H, H)
    lam = np.clip(np.linalg.eigvalsh(C)[:, ::-1], 0.0, None) + EPS
    return lam / lam.sum(axis=1, keepdims=True)


def _ssa_stats(q, qbar, L=SSA_L):
    return np.column_stack([q[:, 0], q[:, 1], q[:, 2], _entropy(q) / np.log(L), 1.0 / (q ** 2).sum(axis=1),
                            np.abs(q - qbar).sum(axis=1)])


def _cplx_stats(W, center):
    """W: (n, w) windows ending at each position -> (n, 3) [zcr, tp_rate, runs_z],
    identical to features.complexity's cumulative-sum construction."""
    w = W.shape[1]
    s = (W > center).astype(np.float64)
    changes = (s[:, 1:] != s[:, :-1]).sum(axis=1).astype(np.float64)
    n1 = s.sum(axis=1)
    n2 = w - n1
    R = changes + 1
    E = 2 * n1 * n2 / w + 1
    V = 2 * n1 * n2 * (2 * n1 * n2 - w) / (w ** 2 * (w - 1))
    runs_z = np.where(V > 0, (R - E) / np.sqrt(np.maximum(V, EPS)), 0.0)
    tp = ((W[:, 1:-1] - W[:, :-2]) * (W[:, 2:] - W[:, 1:-1]) < 0).sum(axis=1)
    return np.column_stack([changes / (w - 1), tp / (w - 2), runs_z])


def _z(val, mu, sd):
    return np.clip(np.nan_to_num((val - mu) / (sd + 1e-6), nan=0.0), -Z_CLIP, Z_CLIP)


class _Rep:
    """One representation (raw or wht) of one series."""

    def __init__(self, f_hist, tag, center):
        self.tag, self.center = tag, center
        self.nh = len(f_hist)
        cap = self.nh + 1100
        self.f = np.empty(cap, np.float64)
        self.f[: self.nh] = f_hist
        self.n = self.nh
        f = self.f[: self.nh]
        # --- SSA / complexity reference statistics
        self.ssa_ref, self.cplx_ref = {}, {}
        for w in WINDOWS["ssa"]:
            ref = _ref_positions(self.nh, w)
            q = _ssa_q(sliding_window_view(f, w)[ref - w + 1])
            qbar = q.mean(axis=0, keepdims=True)
            st = _ssa_stats(q, qbar)
            self.ssa_ref[w] = (qbar, np.nanmean(st, axis=0), np.nanstd(st, axis=0))
        for w in WINDOWS["cplx"]:
            ref = _ref_positions(self.nh, w)
            st = _cplx_stats(sliding_window_view(f, w)[ref - w + 1], center)
            self.cplx_ref[w] = (np.nanmean(st, axis=0), np.nanstd(st, axis=0))
        # --- ROCKET: history convolutions, per-channel bias, reference PPV stats
        self.bias, self.ind = [], np.zeros((len(ROCKET_DILATIONS) * 84, cap), np.float64)
        qv = np.array([ROCKET_QUANTILES[i % 3] for i in range(84)])
        for g, d in enumerate(ROCKET_DILATIONS):
            span = 8 * d
            S = np.stack([f[k * d: self.nh - span + k * d] for k in range(9)])
            conv = _ROCKET_W @ S  # positions span .. nh-1
            b = np.array([np.quantile(conv[i], qv[i]) for i in range(84)])
            self.bias.append(b)
            self.ind[g * 84:(g + 1) * 84, span:self.nh] = conv > b[:, None]
        self.cs = np.zeros((self.ind.shape[0], cap + 1))
        np.cumsum(self.ind[:, : self.nh], axis=1, out=self.cs[:, 1: self.nh + 1])
        self.rocket_ref = {}
        for w in WINDOWS["rocket"]:
            ref = _ref_positions(self.nh, w)
            ppv = ((self.cs[:, ref + 1] - self.cs[:, ref - w + 1]) / w).T
            self.rocket_ref[w] = (np.nanmean(ppv, axis=0), np.nanstd(ppv, axis=0))
        self.groups = np.repeat(np.arange(len(ROCKET_DILATIONS)), 84)

    def update(self, v, out):
        p = self.n
        if p >= len(self.f):  # grow buffers (online segments longer than expected)
            extra = 1000
            self.f = np.concatenate([self.f, np.empty(extra)])
            self.ind = np.concatenate([self.ind, np.zeros((self.ind.shape[0], extra))], axis=1)
            self.cs = np.concatenate([self.cs, np.zeros((self.cs.shape[0], extra))], axis=1)
        self.f[p] = v
        self.n = p + 1
        f = self.f
        tag = self.tag
        for w in WINDOWS["ssa"]:
            qbar, mu, sd = self.ssa_ref[w]
            z = _z(_ssa_stats(_ssa_q(f[p - w + 1: p + 1][None, :]), qbar)[0], mu, sd)
            for j, name in enumerate(SSA_NAMES):
                out[f"ssa_{tag}_{name}_w{w}"] = z[j]
        for w in WINDOWS["cplx"]:
            mu, sd = self.cplx_ref[w]
            z = _z(_cplx_stats(f[p - w + 1: p + 1][None, :], self.center)[0], mu, sd)
            for j, name in enumerate(CPLX_NAMES):
                out[f"cplx_{tag}_{name}_w{w}"] = z[j]
        for g, d in enumerate(ROCKET_DILATIONS):
            x9 = f[p - 8 * d: p + 1: d]  # f[p-8d], f[p-7d], ..., f[p]
            self.ind[g * 84:(g + 1) * 84, p] = (_ROCKET_W @ x9) > self.bias[g]
        self.cs[:, p + 1] = self.cs[:, p] + self.ind[:, p]
        for w in WINDOWS["rocket"]:
            mu, sd = self.rocket_ref[w]
            ppv = (self.cs[:, p + 1] - self.cs[:, p - w + 1]) / w
            z = np.abs(_z(ppv, mu, sd))
            out[f"rocket_{tag}_meanabs_w{w}"] = z.mean()
            out[f"rocket_{tag}_rms_w{w}"] = np.sqrt((z ** 2).mean())
            out[f"rocket_{tag}_p90_w{w}"] = np.quantile(z, 0.9)
            for g, d in enumerate(ROCKET_DILATIONS):
                out[f"rocket_{tag}_meanabs_d{d}_w{w}"] = z[self.groups == g].mean()


class OrthoState:
    """Per-series streaming state. update(x, z_pit) takes the raw new value and
    its whitened PIT value (from model.whitening_state.WhiteningState, the
    same stream the batch features use) and returns {column: value}."""

    def __init__(self, x_historical, z_pit_hist):
        hist = np.asarray(x_historical)
        self.mu, self.sd = hist.mean(), hist.std() + 1e-12
        raw_h = (hist.astype(np.float64) - self.mu) / self.sd
        wht_h = np.asarray(z_pit_hist, dtype=np.float64)
        self.raw = _Rep(raw_h, "raw", float(np.median(raw_h)))
        self.wht = _Rep(wht_h, "wht", 0.0)

    def update(self, x, z_pit):
        out = {}
        self.raw.update((np.float64(x) - self.mu) / self.sd, out)
        self.wht.update(float(z_pit), out)
        return out

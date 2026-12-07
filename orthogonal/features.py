"""Research Stage 6: orthogonal spectral / SSA / ordinal / complexity /
MiniROCKET feature block (docs/orthogonal_features.md).

Uniform construction for every family: a statistic is computed on the
causal window of the last `w` observations of the full stream
(history + online-so-far) ending at each position. The SAME statistic at
~REF_N reference positions whose windows lie entirely inside the
guaranteed-break-free history gives a per-series null distribution; each
online value is reported as a z-score against it. This makes every
feature cross-sectionally comparable (the thing that sank raw BOCPD
standalone) without hand-tuned normalisation.

No accumulated extrema over elapsed online time anywhere: max/min only
ever appear window-locally or across kernels/bins at a single step.

Two representations per series:
  raw -- series standardised by historical mean/std
  wht -- AR/EWMA/PIT whitened stream (z_pit_hist ++ z_pit online)
"""
from itertools import combinations, permutations
from math import factorial

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

REF_N = 256
REF_OFFSET = 200  # skip the first history points (lets dilated kernels warm up)
Z_CLIP = 20.0
EPS = 1e-12

WINDOWS = {
    "spec": (32, 64, 128, 256),
    "ssa": (32, 64, 128, 256),
    "ord": (16, 32, 64, 128, 256),
    "cplx": (16, 32, 64, 128, 256),
    "rocket": (16, 32, 64, 128, 256),
}
FAMILIES = tuple(WINDOWS)
SSA_L = 8
ORD_DIMS = (3, 4, 5)
ROCKET_DILATIONS = (1, 4, 16)
ROCKET_QUANTILES = (0.25, 0.5, 0.75)

# MiniROCKET's fixed kernel set: length 9, three positions weight 2, rest -1
_ROCKET_W = np.full((84, 9), -1.0)
for _i, _c in enumerate(combinations(range(9), 3)):
    _ROCKET_W[_i, list(_c)] = 2.0

_PERM_LUT = {}
for _d in ORD_DIMS:
    lut = np.full(_d ** _d, -1, dtype=np.int64)
    for _k, _p in enumerate(permutations(range(_d))):
        lut[sum(v * _d ** j for j, v in enumerate(_p))] = _k
    _PERM_LUT[_d] = lut


def _positions(nh, n, w):
    """Reference positions (window fully in history) and online positions,
    as indices into the full stream of length n (online starts at nh)."""
    start = REF_OFFSET + w - 1
    ref = np.linspace(start, nh - 1, num=min(REF_N, nh - start)).astype(np.int64)
    return ref, np.arange(nh, n)


def _zscore(vals, n_ref):
    """vals: (n_ref + n_on, ...) -> z of the online rows vs the ref rows."""
    ref, on = vals[:n_ref], vals[n_ref:]
    mu = np.nanmean(ref, axis=0)
    sd = np.nanstd(ref, axis=0)
    z = (on - mu) / (sd + 1e-6)
    return np.clip(np.nan_to_num(z, nan=0.0), -Z_CLIP, Z_CLIP)


def _windows(f, pos, w):
    return sliding_window_view(f, w)[pos - w + 1]


def _entropy(p, axis=-1):
    return -np.sum(np.where(p > 0, p * np.log(np.maximum(p, EPS)), 0.0), axis=axis)


def _js(p, q):
    m = 0.5 * (p + q)
    return _entropy(m) - 0.5 * (_entropy(p) + _entropy(q))


# --------------------------------------------------------------------- A
def spectral(f, nh, out, tag):
    for w in WINDOWS["spec"]:
        ref, on = _positions(nh, len(f), w)
        pos = np.concatenate([ref, on])
        W = _windows(f, pos, w)
        W = (W - W.mean(axis=1, keepdims=True)) * np.hanning(w)
        P = np.abs(np.fft.rfft(W, axis=1))[:, 1:] ** 2 + EPS
        k = P.shape[1]
        p = P / P.sum(axis=1, keepdims=True)
        freqs = np.arange(1, k + 1) / (2.0 * k)
        pbar = p[: len(ref)].mean(axis=0, keepdims=True)
        stats = np.column_stack([
            _entropy(p) / np.log(k),
            np.exp(np.log(P).mean(axis=1)) / P.mean(axis=1),
            (p * freqs).sum(axis=1),
            p[:, : k // 3].sum(axis=1),
            p[:, 2 * k // 3:].sum(axis=1),
            p.max(axis=1),
            _js(p, pbar),
        ])
        z = _zscore(stats, len(ref))
        for j, name in enumerate(["entropy", "flatness", "centroid", "low", "high", "topfrac", "js"]):
            out[f"spec_{tag}_{name}_w{w}"] = z[:, j]


# --------------------------------------------------------------------- B
def ssa(f, nh, out, tag, windows=WINDOWS["ssa"], L=SSA_L, prefix="ssa"):
    for w in windows:
        ref, on = _positions(nh, len(f), w)
        pos = np.concatenate([ref, on])
        W = _windows(f, pos, w)
        W = W - W.mean(axis=1, keepdims=True)
        H = sliding_window_view(W, L, axis=1)  # (n, w-L+1, L)
        C = np.einsum("nrl,nrm->nlm", H, H)
        lam = np.clip(np.linalg.eigvalsh(C)[:, ::-1], 0.0, None) + EPS
        q = lam / lam.sum(axis=1, keepdims=True)
        qbar = q[: len(ref)].mean(axis=0, keepdims=True)
        stats = np.column_stack([
            q[:, 0], q[:, 1], q[:, 2],
            _entropy(q) / np.log(L),
            1.0 / (q ** 2).sum(axis=1),
            np.abs(q - qbar).sum(axis=1),
        ])
        z = _zscore(stats, len(ref))
        for j, name in enumerate(["frac1", "frac2", "frac3", "sv_entropy", "part_ratio", "profile_l1"]):
            if j < stats.shape[1] and not (L < 4 and name == "frac3"):
                out[f"{prefix}_{tag}_{name}_w{w}"] = z[:, j]


# --------------------------------------------------------------------- C
def _pattern_counts(f, d):
    V = sliding_window_view(f, d)
    ranks = np.argsort(np.argsort(V, axis=1, kind="stable"), axis=1, kind="stable")
    codes = _PERM_LUT[d][(ranks * (d ** np.arange(d))).sum(axis=1)]
    onehot = np.zeros((len(codes), factorial(d)), dtype=np.int32)
    onehot[np.arange(len(codes)), codes] = 1
    C = np.zeros((len(codes) + 1, factorial(d)), dtype=np.int32)
    np.cumsum(onehot, axis=0, out=C[1:])
    return C, codes


def ordinal(f, nh, out, tag):
    counts = {d: _pattern_counts(f, d) for d in ORD_DIMS}
    C4 = counts[4][0]
    hist4 = (C4[nh - 4 + 1] - C4[0]).astype(np.float64)
    hist4 /= hist4.sum()
    C3, codes3 = counts[3]
    mono = np.zeros(len(codes3) + 1)
    mono[1:] = np.cumsum((codes3 == 0) | (codes3 == factorial(3) - 1))
    up = np.zeros(len(f))
    up[1:] = np.cumsum(np.sign(np.diff(f)))
    for w in WINDOWS["ord"]:
        ref, on = _positions(nh, len(f), w)
        pos = np.concatenate([ref, on])
        cols = []
        for d in ORD_DIMS:
            C = counts[d][0]
            cnt = (C[pos - d + 2] - C[pos - w + 1]).astype(np.float64)
            p = cnt / cnt.sum(axis=1, keepdims=True)
            cols.append(_entropy(p) / np.log(factorial(d)))
            if d == 4:
                p4 = p
        cols.append(_js(p4, hist4[None, :]))
        cols.append((up[pos] - up[pos - w + 1]) / (w - 1))
        cols.append((mono[pos - 3 + 2] - mono[pos - w + 1]) / (w - 2))
        z = _zscore(np.column_stack(cols), len(ref))
        for j, name in enumerate(["pe3", "pe4", "pe5", "js4", "updown", "mono3"]):
            out[f"ord_{tag}_{name}_w{w}"] = z[:, j]


# --------------------------------------------------------------------- D
def complexity(f, nh, out, tag, center, windows=WINDOWS["cplx"], prefix="cplx"):
    s = (f > center).astype(np.float64)
    cs_s = np.concatenate([[0.0], np.cumsum(s)])
    ch = np.zeros(len(f))
    ch[1:] = s[1:] != s[:-1]
    cs_ch = np.cumsum(ch)
    tp = np.zeros(len(f))  # turning point at i-1, known at i
    tp[2:] = (f[1:-1] - f[:-2]) * (f[2:] - f[1:-1]) < 0
    cs_tp = np.cumsum(tp)
    for w in windows:
        ref, on = _positions(nh, len(f), w)
        pos = np.concatenate([ref, on])
        changes = cs_ch[pos] - cs_ch[pos - w + 1]
        n1 = cs_s[pos + 1] - cs_s[pos - w + 1]
        n2 = w - n1
        R = changes + 1
        E = 2 * n1 * n2 / w + 1
        V = 2 * n1 * n2 * (2 * n1 * n2 - w) / (w ** 2 * (w - 1))
        runs_z = np.where(V > 0, (R - E) / np.sqrt(np.maximum(V, EPS)), 0.0)
        stats = np.column_stack([
            changes / (w - 1),
            (cs_tp[pos] - cs_tp[pos - w + 2]) / (w - 2),
            runs_z,
        ])
        z = _zscore(stats, len(ref))
        for j, name in enumerate(["zcr", "tp_rate", "runs_z"]):
            out[f"{prefix}_{tag}_{name}_w{w}"] = z[:, j]


# --------------------------------------------------------------------- E
def rocket(f, nh, out, tag, dilations=ROCKET_DILATIONS, windows=WINDOWS["rocket"], prefix="rocket",
           per_dilation=True):
    n = len(f)
    ppv_cs, groups = [], []
    for g, d in enumerate(dilations):
        span = 8 * d
        S = np.stack([f[k * d: n - span + k * d] for k in range(9)])  # (9, n-span)
        conv = np.full((84, n), np.nan)
        conv[:, span:] = _ROCKET_W @ S
        hist_conv = conv[:, span:nh]
        q = np.array([ROCKET_QUANTILES[i % 3] for i in range(84)])
        bias = np.array([np.quantile(hist_conv[i], q[i]) for i in range(84)])
        ind = np.nan_to_num(conv > bias[:, None]).astype(np.float64)
        cs = np.zeros((84, n + 1))
        np.cumsum(ind, axis=1, out=cs[:, 1:])
        ppv_cs.append(cs)
        groups.append(np.full(84, g))
    cs = np.concatenate(ppv_cs)  # (252, n+1)
    groups = np.concatenate(groups)
    for w in windows:
        ref, on = _positions(nh, n, w)
        pos = np.concatenate([ref, on])
        ppv = ((cs[:, pos + 1] - cs[:, pos - w + 1]) / w).T  # (npos, 252)
        z = np.abs(_zscore(ppv, len(ref)))
        out[f"{prefix}_{tag}_meanabs_w{w}"] = z.mean(axis=1)
        out[f"{prefix}_{tag}_rms_w{w}"] = np.sqrt((z ** 2).mean(axis=1))
        out[f"{prefix}_{tag}_p90_w{w}"] = np.quantile(z, 0.9, axis=1)
        if per_dilation:
            for g, d in enumerate(dilations):
                out[f"{prefix}_{tag}_meanabs_d{d}_w{w}"] = z[:, groups == g].mean(axis=1)


# ------------------------------------------------------------ Stage 6.5
def short_block(f, nh, out, tag, center):
    """Compact short-horizon block (docs/orthogonal_features.md, Stage 6.5):
    the Stage-6 block's gain sits at break age >= 64 and fresh breaks got
    slightly worse, consistent with its w=256 columns dominating. Only the
    horizons the Stage-6 block lacks: SSA at w=16 (L=4), complexity at w=8,
    ROCKET restricted to dilations {1,2} (receptive field 9-17) summarised
    over 8-64-step windows."""
    ssa(f, nh, out, tag, windows=(16,), L=4, prefix="short_ssa")
    complexity(f, nh, out, tag, center, windows=(8,), prefix="short_cplx")
    rocket(f, nh, out, tag, dilations=(1, 2), windows=(8, 16, 32, 64), prefix="short_rocket",
           per_dilation=False)


FAMILY_FNS = {"spec": spectral, "ssa": ssa, "ord": ordinal, "rocket": rocket}


def series_features(hist, online, z_pit_hist, z_pit_online, families=FAMILIES):
    """Returns {family: {col: float32 array of len(online)}}."""
    mu, sd = hist.mean(), hist.std() + 1e-12
    reps = {
        "raw": (np.concatenate([hist, online]).astype(np.float64) - mu) / sd,
        "wht": np.concatenate([z_pit_hist, z_pit_online]).astype(np.float64),
    }
    nh = {"raw": len(hist), "wht": len(z_pit_hist)}
    centers = {"raw": float(np.median(reps["raw"][: nh["raw"]])), "wht": 0.0}
    res = {}
    for fam in families:
        cols = {}
        for tag, f in reps.items():
            if fam == "cplx":
                complexity(f, nh[tag], cols, tag, centers[tag])
            elif fam == "short":
                short_block(f, nh[tag], cols, tag, centers[tag])
            else:
                FAMILY_FNS[fam](f, nh[tag], cols, tag)
        res[fam] = {k: v.astype(np.float32) for k, v in cols.items()}
    return res

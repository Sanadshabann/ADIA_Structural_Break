"""Stage 8: amortized reference-conditioned likelihood-ratio encoder
(docs/reference_likelihood_encoder.md).

A small network learns a monotone function of log P(O|CHANGED,H)/P(O|SAME,H):
does the current causal online query O come from the same process as this
series' clean history H? Pretrained on dynamically generated pseudo-tasks cut
from clean histories (label-free), then fine-tuned on real labels.

Views (identical code path for synthetic and real queries):
  raw   (x - hist median) / hist MAD
  pit   exact whitening/model.py pipeline re-run on the GPU (AR no-intercept
        residual -> EWMA var incl. current residual -> ECDF PIT -> ndtri)
  lsc   log conditional scale minus its historical mean
  flag  1 for query (post-boundary) positions, 0 for history context
Tokens: 48 history reference windows (len 32, evenly spaced before the
boundary) and 6 query tokens = TCN features pooled over the last
{all-available<=128, 8, 16, 32, 64, 128} query points, each valid only when
that many query points exist. Q attends to H through 2 cross-attention blocks.

Phases:
  python -m stage8.model selftest
  python -m stage8.model pretrain [steps]
  python -m stage8.model finetune <init: pretrained|scratch> [epochs]
  python -m stage8.model predict <ckpt-tag>        (val preds + gate)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CACHE = Path("stage8/cache")
ART = Path("artifacts/stage8")
DEV = "cuda"
VAL_IDS = "artifacts/s1_whitening_bocpd_time_val_preds_ids.npy"
# Stage 9 scaling knobs (environment, read at import; every run is its own process and
# writes its config next to its checkpoints). Defaults = the Stage-8 model.
import os as _os
LQ, CTX = int(_os.environ.get("S8_LQ", 128)), 30
LTOT = LQ + CTX
NH_TOK, HWIN = int(_os.environ.get("S8_NH", 48)), 32
D_MODEL = int(_os.environ.get("S8_D", 64))
N_BLOCKS = int(_os.environ.get("S8_BLOCKS", 2))
PRE_STEPS = int(_os.environ.get("S8_STEPS", 4000))
SCALES = tuple([0] + [s for s in (8, 16, 32, 64, 128, 256, 512) if s <= LQ])  # 0 = all available (<= LQ)
N_MAX_SYN = max(256, 2 * LQ)
CFG = {"LQ": LQ, "NH_TOK": NH_TOK, "D": D_MODEL, "BLOCKS": N_BLOCKS, "STEPS": PRE_STEPS}
FAMILIES = ("mean", "ramp", "scale", "ar", "ma", "tail", "skew", "sine", "splice")
FAM_P = np.array([0.75 / 8] * 8 + [0.25])


# ================================================================== data
class Data:
    def __init__(self):
        z = np.load(CACHE / "series.npz")
        g = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=DEV)  # noqa: E731
        self.x, self.var, self.pit = g(z["x"]), g(z["var"]), g(z["pit"])
        self.zs = g(z["zs"])
        self.meta = z["meta"]
        self.ids, self.nh, self.no, self.order, self.tau = (self.meta[:, i] for i in range(5))
        fl = z["fl"]
        self.alpha, self.mu, self.sd, self.med, self.mad, self.ls_mu, self.nz = (g(fl[:, i], torch.float64)
                                                                                 for i in range(7))
        self.coeffs = g(z["coeffs"], torch.float64)
        self.nh_t, self.order_t = g(self.nh, torch.long), g(self.order, torch.long)
        val = set(np.load(VAL_IDS, allow_pickle=True).tolist())
        self.val_rows = np.array([i for i, s in enumerate(self.ids) if s in val])
        tr = np.array([i for i, s in enumerate(self.ids) if s not in val])
        np.random.default_rng(0).shuffle(tr)  # same holdout as Stage 7 / 7.5
        self.es_rows, self.fit_rows = tr[: len(tr) // 10], tr[len(tr) // 10:]
        # Pretraining pool: histories of the FIT series only. Through Stage 9A it was all non-val
        # series INCLUDING the 800 checkpoint-selection holdout series; pretraining memorises those
        # histories, inflating holdout TS-AUC (0.645-0.649 holdout vs 0.61-0.62 val for the 9A models)
        # and biasing epoch selection, increasingly with model size. S8_POOL=all restores the old pool.
        self.pre_rows = tr if _os.environ.get("S8_POOL") == "all" else self.fit_rows
        # history-only phenotype KNN among non-val series, for cross-series hard splices
        from sklearn.neighbors import NearestNeighbors
        ph = z["pheno"]
        ph = (ph - ph[tr].mean(0)) / (ph[tr].std(0) + 1e-9)
        nn_ = NearestNeighbors(n_neighbors=21).fit(ph[tr])
        _, idx = nn_.kneighbors(ph)
        self.knn = torch.as_tensor(tr[idx[:, 1:]], device=DEV)  # (N, 20), row indices

    # --- stored views at absolute positions pos (B,P) ---
    def stored(self, rows_t, pos):
        pos = pos.clamp(min=0)
        x = torch.gather(self.x[rows_t], 1, pos)
        v = torch.gather(self.var[rows_t], 1, pos).clamp(min=1e-8)
        p = torch.gather(self.pit[rows_t], 1, pos)
        raw = (x - self.med[rows_t, None].float()) / self.mad[rows_t, None].float()
        lsc = 0.5 * torch.log(v) - self.ls_mu[rows_t, None].float()
        return torch.stack([raw, p, lsc], dim=-1)  # (B,P,3)

    # --- recomputed views for an (altered) query segment starting at b ---
    def recompute(self, rows_t, b, y):
        """y (B,n) query raw values at positions b..b+n-1 (possibly synthetic).
        Re-runs AR residual / EWMA var / ECDF-PIT exactly; float64 recursion."""
        B, n = y.shape
        yd = y.double()
        ctx_pos = b[:, None] + torch.arange(-8, 0, device=DEV)[None, :]
        ctx = torch.gather(self.x[rows_t], 1, ctx_pos.clamp(min=0)).double()
        full = torch.cat([ctx, yd], dim=1)  # (B, 8+n)
        c = self.coeffs[rows_t]  # (B,8), zeros beyond order
        pred = torch.zeros_like(yd)
        for lag in range(1, 9):
            pred += c[:, lag - 1: lag] * full[:, 8 - lag: 8 - lag + n]
        r = yd - pred
        a = self.alpha[rows_t][:, None]
        beta = 1 - a
        v0 = torch.gather(self.var[rows_t], 1, (b - 1)[:, None]).double()
        j = torch.arange(n, device=DEV, dtype=torch.float64)[None, :]
        w = beta ** (-(j + 1))
        v = beta ** (j + 1) * (v0 + torch.cumsum(a * r ** 2 * w, dim=1))
        v = v.clamp(min=1e-8)
        z = (r / torch.sqrt(v)).float()
        nz = self.nz[rows_t][:, None]
        u = torch.searchsorted(self.zs[rows_t], z.contiguous(), side="left").double() / (nz + 1)
        u = torch.minimum(torch.maximum(u, 1 / (nz + 1)), nz / (nz + 1))
        pit = torch.special.ndtri(u).float()
        raw = ((yd - self.med[rows_t, None]) / self.mad[rows_t, None]).float()
        lsc = (0.5 * torch.log(v) - self.ls_mu[rows_t, None]).float()
        return torch.stack([raw, pit, lsc], dim=-1)

    # --- model inputs ---
    def h_windows(self, rows_t, b):
        """(B, 48, 4, 32) history reference windows strictly before b."""
        lo = (self.order_t[rows_t] + HWIN + 8).double()
        hi = (b - 1).double()
        frac = torch.linspace(0, 1, NH_TOK, device=DEV, dtype=torch.float64)[None, :]
        ends = (lo[:, None] + frac * (hi - lo)[:, None]).round().long()
        pos = ends[:, :, None] + torch.arange(-HWIN + 1, 1, device=DEV)[None, None, :]
        B = len(rows_t)
        v = self.stored(rows_t, pos.reshape(B, -1)).reshape(B, NH_TOK, HWIN, 3)
        flag = torch.zeros(B, NH_TOK, HWIN, 1, device=DEV)
        return torch.cat([v, flag], -1).permute(0, 1, 3, 2)

    def q_seq(self, rows_t, b, n, qviews=None):
        """(B, 4, LTOT) query sequence ending at b+n-1. Positions < b are clean
        history (stored views, flag 0); positions >= b use qviews (recomputed,
        synthetic) or stored views (real data), flag 1."""
        e = b + n - 1
        pos = e[:, None] + torch.arange(-LTOT + 1, 1, device=DEV)[None, :]
        v = self.stored(rows_t, pos)
        is_q = pos >= b[:, None]
        if qviews is not None:
            qi = (pos - b[:, None]).clamp(min=0, max=qviews.shape[1] - 1)
            qv = torch.gather(qviews, 1, qi[:, :, None].expand(-1, -1, 3))
            v = torch.where(is_q[:, :, None], qv, v)
        return torch.cat([v, is_q[:, :, None].float()], -1).permute(0, 2, 1)


# ================================================================== model
class TCN(nn.Module):
    def __init__(self, cin=4, d=64, dil=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(cin, d, 1)
        self.convs = nn.ModuleList([nn.Conv1d(d, d, 3, dilation=k) for k in dil])
        self.norms = nn.ModuleList([nn.GroupNorm(8, d) for _ in dil])
        self.dil = dil

    def forward(self, x):  # (N, cin, T) -> (N, d, T), causal
        h = self.inp(x)
        for conv, norm, k in zip(self.convs, self.norms, self.dil):
            h = h + F.gelu(norm(conv(F.pad(h, (2 * k, 0)))))
        return h


class Block(nn.Module):
    def __init__(self, d=64, heads=4, ff=256):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, q, h):
        q = self.n1(q + self.att(q, h, h, need_weights=False)[0])
        return self.n2(q + self.ff(q))


class RefLR(nn.Module):
    def __init__(self, d=None):
        d = d or D_MODEL
        super().__init__()
        self.tcn = TCN(d=d)
        self.hpos = nn.Parameter(torch.zeros(NH_TOK, d))
        self.qscale = nn.Parameter(torch.zeros(len(SCALES), d))
        self.blocks = nn.ModuleList([Block(d, heads=4, ff=4 * d) for _ in range(N_BLOCKS)])
        self.head = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 1))
        self.aux = nn.Linear(d, 1)

    def encode_h(self, hw):  # (B,48,4,32) -> (B,48,d)
        B = hw.shape[0]
        h = self.tcn(hw.reshape(B * NH_TOK, 4, HWIN)).mean(-1).reshape(B, NH_TOK, -1)
        return h + self.hpos

    def forward(self, H, qs, n):
        """H (B,48,d) encoded history tokens, qs (B,4,LTOT), n (B,) query points available."""
        f = self.tcn(qs)  # (B,d,LTOT)
        toks, valid = [], []
        cs = torch.cumsum(f.flip(-1), dim=-1)  # cs[..., k-1] = sum of last k positions
        for s in SCALES:
            k = n.clamp(max=LQ) if s == 0 else torch.full_like(n, s)
            toks.append(torch.gather(cs, 2, (k - 1)[:, None, None].expand(-1, f.shape[1], 1)).squeeze(-1)
                        / k[:, None].float())
            valid.append(n >= max(s, 1))
        q = torch.stack(toks, 1) + self.qscale
        m = torch.stack(valid, 1).float()
        for blk in self.blocks:
            q = blk(q, H)
        emb = (q * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
        logit = self.head(torch.cat([emb, torch.log1p(n.float())[:, None] / 5], 1)).squeeze(1)
        return logit, self.aux(emb).squeeze(1), emb


# ================================================================== synthetic tasks
class TaskGen:
    """Stage 8.1 knobs (all default to the Stage-8 generator):
      drop        family names removed from the CHANGED mixture (renormalised)
      no_limit    drop the 30% near-limit strength band (easy/moderate renormalised)
      hard        online hard-negative mining + replay on/off
      hard_pool   static (row, b, n) pool of clean snapshots mined by a trained
                  Stage-8 model; replayed for a quarter of SAME tasks"""

    def __init__(self, D, seed, drop=(), no_limit=False, hard=True, hard_pool=None, fam_mult=None, mix=None):
        self.D = D
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=DEV).manual_seed(seed)
        self.hard = []  # (row, b, n) replay buffer of clean snapshots the model scored high
        p = FAM_P.copy()
        for f in drop:
            p[FAMILIES.index(f)] = 0.0
        for f, m in (fam_mult or {}).items():  # Stage 8.1 reweighting: multiply family weights
            p[FAMILIES.index(f)] *= m
        self.fam_p = p / p.sum()
        self.mix = np.array(mix if mix is not None else (0.3, 0.4, 0.3))  # easy / moderate / near-limit
        self.mix = self.mix / self.mix.sum()
        self.no_limit, self.use_hard = no_limit, hard
        self.hard_pool = hard_pool

    def strength(self, B):
        r = self.rng.random(B)
        e, m = self.mix[0], self.mix[0] + self.mix[1]
        if self.no_limit:
            r = r * m  # only the easy and moderate bands
        lo = np.where(r < e, 0.6, np.where(r < m, 0.25, 0.05))
        hi = np.where(r < e, 1.0, np.where(r < m, 0.6, 0.25))
        return lo + (hi - lo) * self.rng.random(B)

    def sample(self, B):
        D, rng = self.D, self.rng
        rows = rng.choice(D.pre_rows, B)
        # n log-uniform on [8, 256]; age uniform on [1, n]. The first version drew both log-uniformly
        # (median n ~16, age ~1-3) -> most CHANGED tasks had 1-3 altered points, i.e. label noise,
        # and pretraining stalled at loss ~ln2 / synthetic AUC ~0.5.
        n = np.minimum(np.exp(rng.uniform(np.log(8), np.log(N_MAX_SYN + 1), B)).astype(int), N_MAX_SYN).clip(1)
        nh = D.nh[rows]
        lo = np.maximum(nh * 0.4, D.order[rows] + HWIN + 8 + NH_TOK).astype(int)
        n = np.minimum(n, (nh - lo - 1).clip(1))
        b = (lo + rng.random(B) * (nh - n - lo)).astype(int)
        changed = rng.random(B) < 0.5
        # hard-negative replay for a quarter of the SAME tasks
        pool = self.hard_pool if self.hard_pool is not None else (self.hard if self.use_hard else [])
        if len(pool) > 1000:
            same_idx = np.flatnonzero(~changed)
            k = len(same_idx) // 4
            pick = rng.choice(len(pool), k)
            for i, j in zip(same_idx[:k], pick):
                rows[i], b[i], n[i] = pool[j]
        age = (1 + np.floor(rng.random(B) * n)).astype(int).clip(1, n)
        kbrk = n - age  # first altered query index
        fam = rng.choice(len(FAMILIES), B, p=self.fam_p)
        u = self.strength(B)
        sgn = rng.choice([-1.0, 1.0], B)

        rows_t = torch.as_tensor(rows, device=DEV)
        b_t, n_t = torch.as_tensor(b, device=DEV), torch.as_tensor(n, device=DEV)
        nmax = int(n.max())
        pos = b_t[:, None] + torch.arange(nmax, device=DEV)[None, :]
        y = torch.gather(D.x[rows_t], 1, pos.clamp(max=D.x.shape[1] - 1)).double()
        mu, sd = D.mu[rows_t][:, None], D.sd[rows_t][:, None]
        j = torch.arange(nmax, device=DEV)[None, :]
        post = (j >= torch.as_tensor(kbrk, device=DEV)[:, None]) & torch.as_tensor(changed, device=DEV)[:, None]
        jj = (j - torch.as_tensor(kbrk, device=DEV)[:, None]).clamp(min=0).double()
        U = torch.as_tensor(u, device=DEV)[:, None]
        S = torch.as_tensor(sgn, device=DEV)[:, None]
        d = (y - mu) / sd
        T = y.clone()
        F_ = torch.as_tensor(fam, device=DEV)[:, None]
        cand = {
            0: y + S * 1.5 * U * sd,
            1: y + S * 1.5 * U * sd * torch.clamp((jj + 1) / 32.0, max=1.0),
            2: mu + (y - mu) * torch.exp(S * U),
            6: mu + sd * (d + S * 0.4 * U * (d ** 2 - 1)),
            7: y + U * sd * torch.sin(2 * math.pi * torch.as_tensor(rng.uniform(0.02, 0.25, B), device=DEV)[:, None]
                                        * jj + torch.as_tensor(rng.uniform(0, 2 * math.pi, B), device=DEV)[:, None]),
        }
        p = 1 + 0.8 * U  # heavy tail: sign(d)|d|^p, variance-matched under N(0,1)
        norm = torch.sqrt(2 ** p * torch.exp(torch.lgamma(p + 0.5)) / math.sqrt(math.pi))
        cand[5] = mu + sd * torch.sign(d) * torch.abs(d) ** p / norm
        # MA(1) and AR(1) re-filtering of the post-break segment (variance-preserving)
        th = S * U
        prev = torch.cat([d[:, :1], d[:, :-1]], 1)
        cand[4] = mu + sd * (d + th * prev) / torch.sqrt(1 + th ** 2)
        phi = S * 0.8 * U
        zz = torch.zeros_like(d)
        acc = torch.zeros(B, 1, device=DEV, dtype=torch.float64)
        for t in range(nmax):
            acc = torch.where(post[:, t:t + 1], phi * acc + d[:, t:t + 1], d[:, t:t + 1])
            zz[:, t:t + 1] = acc
        cand[3] = mu + sd * zz * torch.sqrt(1 - phi ** 2)
        # cross-series hard splice from a phenotype neighbour's history, affine-matched
        nb = D.knn[rows_t, torch.as_tensor(rng.integers(0, 20, B), device=DEV)]
        nb_np = nb.cpu().numpy()
        src0 = (D.order[nb_np] + 8 + rng.random(B) * (D.nh[nb_np] - nmax - D.order[nb_np] - 9).clip(1)).astype(int)
        spos = torch.as_tensor(src0, device=DEV)[:, None] + jj.long()
        src = torch.gather(D.x[nb], 1, spos.clamp(max=D.x.shape[1] - 1)).double()
        cand[8] = mu + sd * (src - D.mu[nb][:, None]) / D.sd[nb][:, None]
        for f, v in cand.items():
            T = torch.where(F_ == f, v, T)
        y = torch.where(post, T, y)
        target_u = np.where(changed & (fam != 8), u, np.nan)
        return dict(rows=rows, rows_t=rows_t, b=b_t, n=n_t, y=y.float(), changed=changed, fam=fam,
                    u=target_u, age=np.where(changed, age, -1))

    def inputs(self, t):
        D = self.D
        qv = D.recompute(t["rows_t"], t["b"], t["y"])
        return D.h_windows(t["rows_t"], t["b"]), D.q_seq(t["rows_t"], t["b"], t["n"], qv)


# ================================================================== real data
def real_inputs(D, rows, steps):
    rows_t = torch.as_tensor(rows, device=DEV)
    b = D.nh_t[rows_t]
    n = torch.as_tensor(steps, device=DEV) + 1
    return rows_t, b, n


@torch.no_grad()
def predict_real(model, D, rows, chunk_series=64, want_emb=False, amp=True):
    model.eval()
    out_s, out_e, R, T = [], [], [], []
    for c in range(0, len(rows), chunk_series):
        rr = rows[c: c + chunk_series]
        rows_t = torch.as_tensor(rr, device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            Hs = model.encode_h(D.h_windows(rows_t, D.nh_t[rows_t]))
        r = np.concatenate([np.full(D.no[i], k) for k, i in enumerate(rr)])
        t = np.concatenate([np.arange(D.no[i]) for i in rr])
        for i in range(0, len(r), 8192):
            rk, tk = r[i: i + 8192], t[i: i + 8192]
            rt, b, n = real_inputs(D, rr[rk], tk)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lg, _, emb = model(Hs[torch.as_tensor(rk, device=DEV)], D.q_seq(rt, b, n), n)
            out_s.append(torch.sigmoid(lg.float()).cpu().numpy())
            if want_emb:
                out_e.append(emb.float().cpu().numpy().astype(np.float16))
        R.append(rr[r])
        T.append(t)
    R, T, S = np.concatenate(R), np.concatenate(T), np.concatenate(out_s)
    return (R, T, S, np.concatenate(out_e)) if want_emb else (R, T, S)


def real_ts_auc(D, R, T, S):
    from scripts.metrics import ts_auc
    tau = D.tau[R]
    y = ((tau >= 0) & (T >= tau)).astype(int)
    return ts_auc(pd.DataFrame({"id": D.ids[R], "time": T, "target": y, "score": S}).set_index(["id", "time"]),
                  "score")


# ================================================================== training
def pretrain(steps=4000, bs=512, lr=5e-4, seed=0, stop_at=None, save_every=1000, tag="", gen_kw=None):
    torch.manual_seed(seed)
    D = Data()
    gen_kw = gen_kw or {}
    if gen_kw.get("hard_pool") == "mined":
        gen_kw = {**gen_kw, "hard_pool": [tuple(x) for x in np.load(CACHE / "hardpool_mined.npy")]}
    G = TaskGen(D, seed, **gen_kw)
    Gv = TaskGen(D, seed + 1000)  # validation tasks always from the FULL generator
    val_tasks = [Gv.sample(bs) for _ in range(8)]
    model = RefLR().to(DEV)
    print(f"params {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    log, t0 = [], time.time()
    for step in range(1, steps + 1):
        model.train()
        t = G.sample(bs)
        hw, qs = G.inputs(t)
        y = torch.as_tensor(t["changed"], device=DEV, dtype=torch.float32)
        ut = torch.as_tensor(t["u"], device=DEV, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, aux, _ = model(model.encode_h(hw), qs, t["n"])
            loss = F.binary_cross_entropy_with_logits(lg.float(), y)
            m = ~torch.isnan(ut)
            if m.any():
                loss = loss + 0.1 * F.mse_loss(aux.float()[m], ut[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():  # hard-negative mining: clean snapshots scored high
            if not G.use_hard:
                p = None
            else:
                p = torch.sigmoid(lg.float()).cpu().numpy()
            same = ~t["changed"]
            if p is not None and same.sum():
                thr = np.quantile(p[same], 0.9)
                for i in np.flatnonzero(same & (p >= thr)):
                    G.hard.append((t["rows"][i], int(t["b"][i]), int(t["n"][i])))
                G.hard = G.hard[-20000:]
        if step % 250 == 0 or step == steps:
            rec = {"step": step, "loss": float(loss), **syn_eval(model, Gv, val_tasks)}
            if (step % 1000 == 0 and not tag) or step == steps:
                R, T, S = predict_real(model, D, D.es_rows)
                rec["zero_shot_holdout_tsauc"] = real_ts_auc(D, R, T, S)
            log.append(rec)
            print(f"[pretrain] {json.dumps(rec, default=lambda x: round(float(x), 4))} ({time.time() - t0:.0f}s)",
                  flush=True)
        if step % save_every == 0 and not tag:  # the schedule is always the full `steps`, so s2000 is the 2000th step of it
            CACHE.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CACHE / f"pretrained_s{step}.pt")
        if stop_at is not None and step >= stop_at:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    suffix = ("" if stop_at is None else f"_stop{stop_at}") + (f"_{tag}" if tag else "")
    if stop_at is None:
        torch.save(model.state_dict(), CACHE / (f"pretrained_{tag}.pt" if tag else "pretrained.pt"))
    (CACHE / f"pretrain_log{suffix}.json").write_text(json.dumps(log, indent=2, default=float))


@torch.no_grad()
def syn_eval(model, G, tasks):
    from sklearn.metrics import roc_auc_score
    model.eval()
    P, Y, FAM, U, N = [], [], [], [], []
    for t in tasks:
        hw, qs = G.inputs(t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _, _ = model(model.encode_h(hw), qs, t["n"])
        P.append(lg.float().cpu().numpy())
        Y.append(t["changed"])
        FAM.append(t["fam"])
        U.append(t["u"])
        N.append(t["n"].cpu().numpy())
    P, Y, FAM, U, N = map(np.concatenate, (P, Y, FAM, U, N))
    out = {"syn_auc": roc_auc_score(Y, P)}
    same = ~Y
    for f, name in enumerate(FAMILIES):
        m = Y & (FAM == f)
        if m.sum() > 20:
            out[f"auc_{name}"] = roc_auc_score(np.r_[np.zeros(same.sum()), np.ones(m.sum())], np.r_[P[same], P[m]])
    lim = Y & (U < 0.25)
    if lim.sum() > 20:
        out["auc_near_limit"] = roc_auc_score(np.r_[np.zeros(same.sum()), np.ones(lim.sum())], np.r_[P[same], P[lim]])
    return out


def sample_real(D, rows, rng, uniform=16, near=16):
    r_u = np.repeat(rows, uniform)
    t_u = (rng.random(len(r_u)) * D.no[r_u]).astype(np.int64)
    brk = rows[D.tau[rows] >= 0]
    r_n = np.repeat(brk, near)
    t_n = np.clip(D.tau[r_n] + rng.integers(-32, 129, len(r_n)), 0, D.no[r_n] - 1)
    r, t = np.concatenate([r_u, r_n]), np.concatenate([t_u, t_n])
    p = rng.permutation(len(r))
    return r[p], t[p]


def encoder_params(model):
    return [p for n, p in model.named_parameters() if not n.startswith(("head", "aux"))]


def holdout_bce(D, R, T, S):
    tau = D.tau[R]
    y = ((tau >= 0) & (T >= tau)).astype(np.float64)
    p = np.clip(S.astype(np.float64), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def sample_rank_pairs(D, fit_pos, rng, k):
    """k (positive series, negative series, step t) triples: positive already broken at
    t (tau <= t < n_online), negative alive and not (yet) broken at t -- the pairs
    TS-AUC scores at step t. Negatives by vectorised rejection sampling."""
    rp = rng.choice(fit_pos, k)
    tp = D.tau[rp] + (rng.random(k) * (D.no[rp] - D.tau[rp])).astype(np.int64)
    cand = rng.choice(D.fit_rows, (k, 16))
    ok = (D.no[cand] > tp[:, None]) & ((D.tau[cand] < 0) | (D.tau[cand] > tp[:, None]))
    first = ok.argmax(1)
    has = ok.any(1)
    rn = cand[np.arange(k), first]
    return rp[has], rn[has], tp[has]


def finetune(init="pretrained", epochs=6, bs=512, seed=0, mode="standard", lam_rank=0.0, rank_pairs=256,
             shift_p=0.0, shift_max=512):
    """init: pretrained (step-4000 final) | sNNNN (pretraining checkpoint) | scratch.
    mode: standard (single LR, 3e-4 pretrained / 1e-3 scratch) | conservative
    (encoder frozen for the first half epoch, then encoder LR 1e-5 / head LR 1e-4)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = Data()
    model = RefLR().to(DEV)
    pre = init != "scratch"
    if pre:
        model.load_state_dict(torch.load(ckpt_path(init), weights_only=True))
    enc = encoder_params(model)
    theta0 = [p.detach().clone() for p in enc]
    head = [p for n, p in model.named_parameters() if n.startswith(("head", "aux"))]
    if mode == "conservative":
        opt = torch.optim.AdamW([{"params": enc, "lr": 1e-5}, {"params": head, "lr": 1e-4}], weight_decay=1e-4)
        max_lr = [1e-5, 1e-4]
    else:
        lr = 3e-4 if pre else 1e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        max_lr = lr
    spe = len(sample_real(D, D.fit_rows, np.random.default_rng(99))[0]) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=epochs * spe)
    best, best_ep, log, t0 = -1.0, -1, [], time.time()
    tag = (f"ft_{init}" + ("" if mode == "standard" else f"_{mode}") + (f"_rank{lam_rank}" if lam_rank else "")
           + (f"_shift{shift_p}" if shift_p else "") + ("" if seed == 0 else f"_seed{seed}"))
    fit_pos = D.fit_rows[D.tau[D.fit_rows] >= 0]
    min_b = D.order + HWIN + 8 + NH_TOK + 64  # history before a shifted boundary must still hold the ref windows
    if pre:  # epoch "-1" = zero-shot, LOGGED but NOT selectable: the holdout series' histories were
        # in pretraining, which inflates zero-shot holdout TS-AUC (0.6124 holdout vs 0.5646 val), so
        # letting epoch -1 compete biases selection toward the un-fine-tuned model (seed 2, 2026-09-29).
        R, T, S = predict_real(model, D, D.es_rows)
        zs = real_ts_auc(D, R, T, S)
        log.append({"epoch": -1, "holdout": zs, "holdout_bce": holdout_bce(D, R, T, S), "enc_drift": 0.0})
        print(f"[{tag}] zero-shot holdout {zs:.4f} bce {log[-1]['holdout_bce']:.4f} (logged, not selectable)",
              flush=True)
    for ep in range(epochs):
        model.train()
        r, t = sample_real(D, D.fit_rows, rng)
        tot = 0.0
        for k in range(spe):
            if mode == "conservative":  # frozen encoder for the first half epoch
                frozen = ep == 0 and k < spe // 2
                for p in enc:
                    p.requires_grad_(not frozen)
            rb, tb = r[k * bs:(k + 1) * bs], t[k * bs:(k + 1) * bs]
            tau = D.tau[rb]
            if shift_p > 0:
                # Stage 9B boundary-shift augmentation: move the online start back by s into the
                # clean history (labels keep their absolute meaning: positive iff at/after tau).
                room = np.clip(D.nh[rb] - min_b[rb], 0, shift_max)
                sh = np.where(rng.random(len(rb)) < shift_p, (rng.random(len(rb)) * room).astype(np.int64), 0)
                e = D.nh[rb] + tb  # absolute end position (as sampled)
                in_hist = (sh > 0) & (rng.random(len(rb)) < 0.25)  # extra clean "online" negatives
                e = np.where(in_hist, D.nh[rb] - sh + (rng.random(len(rb)) * np.maximum(sh, 1)).astype(np.int64), e)
                b_np = D.nh[rb] - sh
                rel = e - D.nh[rb]
                y_np = (tau >= 0) & (rel >= tau)
                rt = torch.as_tensor(rb, device=DEV)
                b = torch.as_tensor(b_np, device=DEV)
                n = torch.as_tensor(e - b_np + 1, device=DEV)
            else:
                rt, b, n = real_inputs(D, rb, tb)
                y_np = (tau >= 0) & (tb >= tau)
            y = torch.as_tensor(y_np.astype(np.float32), device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _, _ = model(model.encode_h(D.h_windows(rt, b)), D.q_seq(rt, b, n), n)
                loss = F.binary_cross_entropy_with_logits(lg.float(), y)
                if lam_rank > 0:  # time-stratified pairwise logistic loss: pos vs neg at the SAME online step
                    rp, rn, tp = sample_rank_pairs(D, fit_pos, rng, rank_pairs)
                    rr = np.concatenate([rp, rn])
                    tt = np.concatenate([tp, tp])
                    rt2, b2, n2 = real_inputs(D, rr, tt)
                    lg2, _, _ = model(model.encode_h(D.h_windows(rt2, b2)), D.q_seq(rt2, b2, n2), n2)
                    lg2 = lg2.float()
                    loss = loss + lam_rank * F.softplus(-(lg2[:len(rp)] - lg2[len(rp):])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        R, T, S = predict_real(model, D, D.es_rows)
        a = real_ts_auc(D, R, T, S)
        with torch.no_grad():
            drift = float(torch.sqrt(sum(((p - q) ** 2).sum() for p, q in zip(enc, theta0)))
                          / torch.sqrt(sum((q ** 2).sum() for q in theta0)))
        log.append({"epoch": ep, "loss": tot / spe, "holdout": a, "holdout_bce": holdout_bce(D, R, T, S),
                    "enc_drift": drift})
        print(f"[{tag}] epoch {ep}: loss {tot / spe:.4f} holdout {a:.4f} holdout_bce {log[-1]['holdout_bce']:.4f} "
              f"enc_drift {drift:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if a > best:
            best, best_ep = a, ep
            torch.save(model.state_dict(), CACHE / f"{tag}.pt")
    (CACHE / f"{tag}_log.json").write_text(json.dumps({"best_epoch": best_ep, "best_holdout": best, "log": log},
                                                      indent=2, default=float))
    print(f"[{tag}] best epoch {best_ep} holdout {best:.4f}", flush=True)


def ckpt_path(tag):
    """pretrained -> final step-4000 weights; sNNNN -> pretraining checkpoint at step NNNN;
    zs_<x> -> zero-shot use of <x>; anything else -> CACHE/<tag>.pt (fine-tuned)."""
    if tag.startswith("zs_"):
        tag = tag[3:]
    if tag == "pretrained":
        return CACHE / "pretrained.pt"
    if tag.startswith("pre_"):
        return CACHE / f"pretrained_{tag[4:]}.pt"
    if tag.startswith("s") and tag[1:].isdigit():
        return CACHE / f"pretrained_{tag}.pt"
    return CACHE / f"{tag}.pt"


def predict_fp32(tag):
    """Full-precision (no bf16 autocast) val predictions -- what CPU streaming inference computes."""
    D = Data()
    model = RefLR().to(DEV)
    model.load_state_dict(torch.load(ckpt_path(tag), weights_only=True))
    R, T, S = predict_real(model, D, D.val_rows, amp=False)
    ART.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": D.ids[R], "rel_t": T, "score": S}).to_parquet(ART / f"{tag}_fp32.parquet")
    print(f"[{tag}] fp32 val TS-AUC standalone {real_ts_auc(D, R, T, S):.4f}", flush=True)


def predict(tag, emb_rows=None):
    D = Data()
    model = RefLR().to(DEV)
    model.load_state_dict(torch.load(ckpt_path(tag), weights_only=True))
    R, T, S = predict_real(model, D, D.val_rows)
    ART.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": D.ids[R], "rel_t": T, "score": S}).to_parquet(ART / f"{tag}.parquet")
    print(f"[{tag}] val TS-AUC standalone {real_ts_auc(D, R, T, S):.4f} -> {ART / tag}.parquet", flush=True)


# ================================================================== selftest
def selftest():
    D = Data()
    G = TaskGen(D, 0)
    # 1) recompute() on an UNALTERED history segment must reproduce the stored views
    rows = D.pre_rows[:64]
    rows_t = torch.as_tensor(rows, device=DEV)
    b = torch.as_tensor((D.nh[rows] * 0.6).astype(int), device=DEV)
    pos = b[:, None] + torch.arange(100, device=DEV)[None, :]
    y = torch.gather(D.x[rows_t], 1, pos)
    rv, sv = D.recompute(rows_t, b, y), D.stored(rows_t, pos)
    print("recompute vs stored, max |diff| per view (raw, pit, lsc):",
          [float((rv[..., k] - sv[..., k]).abs().max()) for k in range(3)], flush=True)
    # 2) ... and on the real online segment (b = nh) the real PIT stream
    b2 = D.nh_t[rows_t]
    pos2 = b2[:, None] + torch.arange(8, device=DEV)[None, :]
    y2 = torch.gather(D.x[rows_t], 1, pos2)
    r2, s2 = D.recompute(rows_t, b2, y2), D.stored(rows_t, pos2)
    print("online segment recompute vs stored pit:", float((r2[..., 1] - s2[..., 1]).abs().max()), flush=True)
    # 3) causality of the real path: altering values after the current step leaves inputs unchanged
    rt, bb, n = real_inputs(D, rows[:4], np.array([5, 20, 50, 100]))
    q0 = D.q_seq(rt, bb, n).clone()
    for k, i in enumerate(rows[:4]):
        D.x[i, D.nh[i] + [5, 20, 50, 100][k] + 1:] += 9
        D.pit[i, D.nh[i] + [5, 20, 50, 100][k] + 1:] += 9
        D.var[i, D.nh[i] + [5, 20, 50, 100][k] + 1:] *= 9
    print("real query causal:", torch.equal(q0, D.q_seq(rt, bb, n)), flush=True)
    D = Data()
    G = TaskGen(D, 0)
    t = G.sample(512)
    hw, qs = G.inputs(t)
    print("task batch:", hw.shape, qs.shape, "changed frac", t["changed"].mean(),
          "families", np.bincount(t["fam"][t["changed"]], minlength=9), flush=True)
    same = ~t["changed"]
    # SAME tasks: query views equal the stored history views (no synthetic artefact)
    qv = D.recompute(t["rows_t"], t["b"], t["y"])
    e = t["b"][:, None] + torch.arange(qv.shape[1], device=DEV)[None, :]
    sv = D.stored(t["rows_t"], e)
    msk = torch.as_tensor(same, device=DEV)[:, None] & (torch.arange(qv.shape[1], device=DEV)[None, :] < t["n"][:, None])
    print("SAME-task view artefact (max |recomputed - stored| on valid query points):",
          float((qv - sv).abs()[msk].max()), flush=True)
    model = RefLR().to(DEV)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        t = G.sample(512)
        hw, qs = G.inputs(t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, aux, _ = model(model.encode_h(hw), qs, t["n"])
        lg.float().mean().backward()
    torch.cuda.synchronize()
    print(f"pretrain step ~{(time.time() - t0) / 5:.2f}s/batch of 512; peak GPU "
          f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


@torch.no_grad()
def mine(tag, n_tasks=204800, keep=0.1, seed=7):
    """Score clean pseudo-online snapshots (SAME tasks cut from non-val histories)
    with a trained Stage-8 model; keep the top `keep` fraction it wrongly scores as
    changed -> stage8/cache/hardpool_mined.npy (row, b, n)."""
    D = Data()
    G = TaskGen(D, seed, hard=False)
    model = RefLR().to(DEV)
    model.load_state_dict(torch.load(ckpt_path(tag), weights_only=True))
    model.eval()
    recs, scores = [], []
    for _ in range(n_tasks // 1024):
        t = G.sample(1024)
        same = ~t["changed"]
        hw, qs = G.inputs(t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _, _ = model(model.encode_h(hw), qs, t["n"])
        p = torch.sigmoid(lg.float()).cpu().numpy()
        for i in np.flatnonzero(same):
            recs.append((t["rows"][i], int(t["b"][i]), int(t["n"][i])))
            scores.append(p[i])
    scores = np.array(scores)
    top = np.argsort(-scores)[: int(len(scores) * keep)]
    pool = np.array(recs, dtype=np.int64)[top]
    np.save(CACHE / "hardpool_mined.npy", pool)
    print(f"[mine {tag}] {len(recs)} clean snapshots scored; kept {len(pool)} (score >= {scores[top[-1]]:.3f}, "
          f"median clean score {np.median(scores):.3f})", flush=True)


def embed(tag):
    """64-d pooled comparison embedding for EVERY online step of all 10k series,
    for the tree-feature test (Part I #3 / update Part G). Saved per model."""
    D = Data()
    model = RefLR().to(DEV)
    model.load_state_dict(torch.load(ckpt_path(tag), weights_only=True))
    R, T, S, E = predict_real(model, D, np.arange(len(D.ids)), want_emb=True)
    ART.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(E, columns=[f"s8e_{i}" for i in range(E.shape[1])])
    df.insert(0, "score", S.astype(np.float32))
    df.insert(0, "rel_t", T)
    df.insert(0, "id", D.ids[R])
    df.to_parquet(ART / f"emb_{tag}.parquet")
    print(f"[{tag}] embeddings {E.shape} -> {ART / f'emb_{tag}.parquet'}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest":
        selftest()
    elif cmd == "pretrain":
        pretrain(int(sys.argv[2]) if len(sys.argv) > 2 else 4000,
                 stop_at=int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None)
    elif cmd == "pretrain_variant":
        # python -m stage8.model pretrain_variant <tag> '<json gen kwargs>'
        kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        if "drop" in kw:
            kw["drop"] = tuple(kw["drop"])
        (CACHE / f"config_{sys.argv[2]}.json").parent.mkdir(parents=True, exist_ok=True)
        (CACHE / f"config_{sys.argv[2]}.json").write_text(json.dumps({**CFG, "gen_kw": sys.argv[3] if len(sys.argv) > 3 else ""}))
        pretrain(PRE_STEPS, tag=sys.argv[2], gen_kw=kw, seed=int(_os.environ.get("S8_PSEED", 0)))
    elif cmd == "predict_fp32":
        predict_fp32(sys.argv[2])
    elif cmd == "mine":
        mine(sys.argv[2])
    elif cmd == "finetune":
        finetune(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6,
                 mode=sys.argv[4] if len(sys.argv) > 4 else "standard",
                 seed=int(sys.argv[5]) if len(sys.argv) > 5 else 0,
                 lam_rank=float(sys.argv[6]) if len(sys.argv) > 6 else 0.0,
                 shift_p=float(sys.argv[7]) if len(sys.argv) > 7 else 0.0)
    elif cmd == "embed":
        embed(sys.argv[2])
    elif cmd == "predict":
        predict(sys.argv[2])

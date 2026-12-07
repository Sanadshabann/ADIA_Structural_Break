"""Research Stage 7: cross-recurrence CNN (docs/recurrence_cnn.md).

Question: does cross-recurrence between the current causal state trajectory
and the series' guaranteed-clean historical state space carry label-
corrective information that SSA / ROCKET / complexity / the statistical
ensemble / S2 do not already contain?

Representation at online step t (0-based), per channel (raw, PIT):
  states     v_j = [z_j, z_{j-1}, z_{j-2}]            (m = 3)
  rows       R = 64 reference states, evenly spaced over ALL valid history
             lag vectors (fixed per series, label-free, online-free)
  columns    the most recent min(t+1, 64) states ending at online positions
             0..t (right-aligned; padded columns = 0, flagged by the mask)
  sigma      median distance between 2000 random pairs of historical states
             (per series, per channel, history only)
  channels   raw d/sigma, raw exp(-0.5 (d/sigma)^2), PIT d/sigma, PIT sim,
             validity mask                               -> 5 x 64 x 64
Raw channel: history median/MAD robust scaling (d/sigma is scale-invariant,
kept for spec fidelity). PIT channel: the existing AR(BIC)->EWMA->ECDF-PIT
stream. Strictly causal: only history + online <= t (the batch builder
never indexes past t; verified in `selftest`).

The earlier stage7/recurrence_cnn.py used a fixed last-64-history block
shared by every sample of a series; it memorised series identity (train BCE
0.44 -> 0.18 while holdout TS-AUC fell). Here the rows are a fixed
full-history bank but every column is online-only, and the image carries no
history block that is constant across a series' samples.

Checkpoint selection: a 10% holdout of TRAIN series (not the canonical
val, which is also where the pairwise gate is measured -- selecting epochs
on it would bias that gate). Val TS-AUC is logged every epoch for
transparency.

Phases: python -m stage7.cross_recurrence prep | selftest | train | eval
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CACHE = Path("stage7/cache")
M, R, W = 3, 64, 64
VAL_IDS = "artifacts/s1_whitening_bocpd_time_val_preds_ids.npy"
SEED = 0
DEV = "cuda"
N_SIGMA_PAIRS = 2000


# ------------------------------------------------------------------ prep
def prep():
    """Reference-state indices and sigmas from the Stage-7 stream cache
    (stage7/cache/streams.npz: history-standardised raw + PIT streams)."""
    z = np.load(CACHE / "streams.npz")
    raw, wht, meta = z["raw"], z["wht"], z["meta"]
    n = len(meta)
    rng = np.random.default_rng(SEED)
    ref_idx = np.zeros((2, n, R), np.int64)  # end index of each reference state
    sigma = np.zeros((2, n), np.float32)
    scale = np.zeros((n, 2), np.float32)  # raw robust (median, MAD) on history
    for i in range(n):
        nh_raw, nh_wht = meta[i, 1], meta[i, 2]
        h = raw[i, :nh_raw]
        med = np.median(h)
        mad = np.median(np.abs(h - med)) * 1.4826 + 1e-8
        scale[i] = (med, mad)
        for c, (arr, nh) in enumerate([((raw[i] - med) / mad, nh_raw), (wht[i], nh_wht)]):
            ends = np.arange(M - 1, nh)
            ref_idx[c, i] = ends[np.linspace(0, len(ends) - 1, R).round().astype(int)]
            V = np.stack([arr[ends - k] for k in range(M)], axis=1)
            a, b = rng.integers(0, len(V), N_SIGMA_PAIRS), rng.integers(0, len(V), N_SIGMA_PAIRS)
            sigma[c, i] = np.median(np.linalg.norm(V[a] - V[b], axis=1)) + 1e-6
    np.savez(CACHE / "xrec_meta.npz", ref_idx=ref_idx, sigma=sigma, scale=scale)
    print(f"prep: {n} series; sigma raw median {np.median(sigma[0]):.3f}, pit median {np.median(sigma[1]):.3f}",
          flush=True)


# ------------------------------------------------------------------ data
class Streams:
    def __init__(self):
        z = np.load(CACHE / "streams.npz")
        x = np.load(CACHE / "xrec_meta.npz")
        m = z["meta"]
        self.ids, self.nh, self.nhw, self.no, self.tau = (m[:, i] for i in range(5))
        scale = torch.from_numpy(x["scale"]).to(DEV)
        raw = torch.from_numpy(z["raw"]).to(DEV)
        self.chan = [(raw - scale[:, :1]) / scale[:, 1:], torch.from_numpy(z["wht"]).to(DEV)]
        self.nh_t = [torch.from_numpy(self.nh).to(DEV), torch.from_numpy(self.nhw).to(DEV)]
        self.ref_idx = torch.from_numpy(x["ref_idx"]).to(DEV)
        self.sigma = torch.from_numpy(x["sigma"]).to(DEV)
        self.col = torch.arange(-W + 1, 1, device=DEV)
        self.lag = torch.arange(0, -M, -1, device=DEV)

    def _states(self, arr_rows, ends):
        idx = ends[:, :, None] + self.lag[None, None, :]
        B, K = ends.shape
        return torch.gather(arr_rows, 1, idx.reshape(B, -1)).reshape(B, K, M)

    def batch(self, rows, steps):
        """-> (B, 5, 64, 64). Column j holds the state ending at online step
        steps - 63 + j; columns before online step 0 are masked out."""
        rows_t = torch.as_tensor(rows, device=DEV)
        steps_t = torch.as_tensor(steps, device=DEV)
        rel = steps_t[:, None] + self.col[None, :]  # online step of each column
        valid = rel >= 0
        chans = []
        for c in range(2):
            arr = self.chan[c][rows_t]
            nh = self.nh_t[c][rows_t]
            ends = nh[:, None] + rel.clamp(min=0)
            onl = self._states(arr, ends)                       # (B,64,M)
            ref = self._states(arr, self.ref_idx[c][rows_t])    # (B,64,M)
            dn = torch.cdist(ref, onl) / self.sigma[c][rows_t][:, None, None]
            sim = torch.exp(-0.5 * dn ** 2)
            vm = valid[:, None, :].float()
            chans += [dn * vm, sim * vm]
        chans.append(valid[:, None, :].float().expand(-1, R, -1))
        return torch.stack(chans, dim=1)

    def labels(self, rows, steps):
        tau = self.tau[rows]
        return ((tau >= 0) & (steps >= tau)).astype(np.float32)


# ------------------------------------------------------------------ model
class XRecCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def blk(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        self.body = nn.Sequential(*blk(5, 32), nn.MaxPool2d(2), *blk(32, 64), nn.MaxPool2d(2), *blk(64, 128))
        self.head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.body(x).mean(dim=(2, 3))).squeeze(1)


def all_steps(S, rows):
    r = np.concatenate([np.full(S.no[i], i) for i in rows])
    t = np.concatenate([np.arange(S.no[i]) for i in rows])
    return r, t


@torch.no_grad()
def predict(model, S, rows, bs=4096):
    model.eval()
    r, t = all_steps(S, rows)
    out = np.empty(len(r), np.float32)
    for i in range(0, len(r), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i: i + bs] = torch.sigmoid(model(S.batch(r[i: i + bs], t[i: i + bs]))).float().cpu().numpy()
    return r, t, out


def ts_auc_arrays(r, t, y, s):
    from scripts.metrics import ts_auc
    return ts_auc(pd.DataFrame({"id": r, "time": t, "target": y, "score": s}).set_index(["id", "time"]), "score")


def sample_epoch(S, rows, rng, uniform=16, near=16):
    """~equal contribution per series: `uniform` steps uniform over the online
    segment + (break series) `near` steps around the break (tau-32 .. tau+128).
    Training-only; evaluation always uses complete trajectories."""
    r_u = np.repeat(rows, uniform)
    t_u = (rng.random(len(r_u)) * S.no[r_u]).astype(np.int64)
    brk = rows[S.tau[rows] >= 0]
    r_n = np.repeat(brk, near)
    t_n = S.tau[r_n] + rng.integers(-32, 129, len(r_n))
    t_n = np.clip(t_n, 0, S.no[r_n] - 1)
    r, t = np.concatenate([r_u, r_n]), np.concatenate([t_u, t_n])
    p = rng.permutation(len(r))
    return r[p], t[p]


# ------------------------------------------------------------------ selftest
def selftest():
    """Causality + construction checks, and throughput."""
    S = Streams()
    i, t = 3, 10
    x = S.batch(np.array([i]), np.array([t]))[0].cpu().numpy()
    raw = S.chan[0][i].cpu().numpy()
    nh = S.nh[i]
    # column 63 = state ending at online step t; column 63-t = online step 0; earlier masked
    assert x[4, 0, 63] == 1 and x[4, 0, 63 - t] == 1 and x[4, 0, 63 - t - 1] == 0
    v_on = raw[[nh + t, nh + t - 1, nh + t - 2]]
    ri = S.ref_idx[0, i, 5].item()
    v_ref = raw[[ri, ri - 1, ri - 2]]
    d = np.linalg.norm(v_ref - v_on) / S.sigma[0, i].item()
    assert abs(d - x[0, 5, 63]) < 1e-4, (d, x[0, 5, 63])
    # causality: perturb every online value after t -> image unchanged
    before = S.batch(np.array([i]), np.array([t])).clone()
    for c in range(2):
        S.chan[c][i, S.nh_t[c][i] + t + 1:] += 7.0
    after = S.batch(np.array([i]), np.array([t]))
    assert torch.equal(before, after), "future values leaked into the representation"
    print("selftest: construction + causality OK", flush=True)
    S = Streams()
    m = XRecCNN().to(DEV)
    print(f"params {sum(p.numel() for p in m.parameters()):,}", flush=True)
    rows = np.random.default_rng(0).integers(0, len(S.ids), 1024)
    steps = (np.random.default_rng(1).random(1024) * S.no[rows]).astype(int)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(S.batch(rows, steps)).float().mean().backward()
    torch.cuda.synchronize()
    print(f"train throughput ~{10 * 1024 / (time.time() - t0):,.0f} samples/s; "
          f"peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


# ------------------------------------------------------------------ train
def train(epochs=15, bs=512, lr=2e-3):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    S = Streams()
    val_set = set(np.load(VAL_IDS, allow_pickle=True).tolist())
    rows_val = np.array([i for i, sid in enumerate(S.ids) if sid in val_set])
    rows_tr = np.array([i for i, sid in enumerate(S.ids) if sid not in val_set])
    rng.shuffle(rows_tr)
    rows_es, rows_fit = rows_tr[: len(rows_tr) // 10], rows_tr[len(rows_tr) // 10:]
    print(f"fit {len(rows_fit)} / holdout {len(rows_es)} / val {len(rows_val)} series", flush=True)
    model = XRecCNN().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_per_epoch = len(sample_epoch(S, rows_fit, np.random.default_rng(99))[0])
    steps_per_epoch = n_per_epoch // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
    lossf = nn.BCEWithLogitsLoss()
    best, log, t0 = -1.0, [], time.time()
    for ep in range(epochs):
        model.train()
        r, t = sample_epoch(S, rows_fit, rng)
        tot = 0.0
        for b in range(steps_per_epoch):
            rb, tb = r[b * bs:(b + 1) * bs], t[b * bs:(b + 1) * bs]
            y = torch.from_numpy(S.labels(rb, tb)).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(S.batch(rb, tb)).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        re, te, se = predict(model, S, rows_es)
        a_es = ts_auc_arrays(re, te, S.labels(re, te), se)
        rv, tv, sv = predict(model, S, rows_val)
        a_val = ts_auc_arrays(rv, tv, S.labels(rv, tv), sv)
        log.append({"epoch": ep, "loss": tot / steps_per_epoch, "holdout": a_es, "val": a_val})
        print(f"epoch {ep}: loss {tot / steps_per_epoch:.4f}  holdout {a_es:.4f}  val {a_val:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if a_es > best:
            best = a_es
            torch.save(model.state_dict(), CACHE / "xrec_best.pt")
    (CACHE / "xrec_train_log.json").write_text(json.dumps(log, indent=2, default=float))
    print(f"best holdout {best:.4f} -> {CACHE / 'xrec_best.pt'}", flush=True)


# ------------------------------------------------------------------ eval
def evaluate():
    from scripts.stage65 import AGE_BINS, REL_BINS, Val, age_label, profile, pairwise
    S = Streams()
    model = XRecCNN().to(DEV)
    model.load_state_dict(torch.load(CACHE / "xrec_best.pt"))
    V = Val()
    pos = {sid: i for i, sid in enumerate(S.ids)}
    val_ids = V.index.get_level_values("id").unique().to_numpy()
    r, t, s = predict(model, S, np.array([pos[x] for x in val_ids]))
    cnn = pd.Series(s, index=pd.MultiIndex.from_arrays([S.ids[r], t])).reindex(
        pd.MultiIndex.from_arrays([V.index.get_level_values("id"), V.rel])).to_numpy()
    assert not np.isnan(cnn).any()

    L = V.learners("ssa+rocket+cplx")
    w6 = {"xgb": 0.2, "CatBoost-deep": 0.4, "ExtraTrees": 0.4}
    s1_6 = sum(wk * L[k] for k, wk in w6.items())
    base = 0.95 * s1_6 + 0.05 * V.s2
    s1_old = V.s1("old")
    old_ens = 0.9 * s1_old + 0.1 * V.s2
    pd.DataFrame({"series_id": V.index.get_level_values("id"), "rel_t": V.rel, "target": V.y,
                  "recurrence_score": cnn, "stage6_s1_score": s1_6, "s2_score": V.s2,
                  "baseline_06316_score": base}).to_parquet("artifacts/recurrence_cnn_val_preds.parquet")

    res = {"checkpoint": str(CACHE / "xrec_best.pt")}
    comps = {"old_0.6260": old_ens, "stage6_S1": s1_6, "S2": V.s2, "ens_0.6316": base, "recurrenceCNN": cnn}
    res["profiles"] = {k: profile(V, v) for k, v in comps.items()}
    res["corr"] = {k: float(np.corrcoef(cnn, comps[k])[0, 1]) for k in ("stage6_S1", "S2", "ens_0.6316")}
    print(f"standalone {res['profiles']['recurrenceCNN']['ts_auc']:.4f}  base {res['profiles']['ens_0.6316']['ts_auc']:.4f}"
          f"  corr {res['corr']}", flush=True)

    # pairwise gate, with fix/break also attributed to the negative side (false alarms)
    res["blends"] = {}
    for a in (0.05, 0.10, 0.20):
        bl = (1 - a) * base + a * cnn
        p = profile(V, bl)
        pw = pairwise(V, base, bl)
        neg = pairwise_neg(V, base, bl)
        res["blends"][a] = {"ts_auc": p["ts_auc"], "delta": p["ts_auc"] - res["profiles"]["ens_0.6316"]["ts_auc"],
                            "profile": p, "pairwise": pw, "pairwise_neg": neg}
        print(f"a={a:.2f} TS-AUC {p['ts_auc']:.4f} ({res['blends'][a]['delta']:+.4f})  fix {pw['all']['fix_rate']:.5f} "
              f"break {pw['all']['break_rate']:.5f} net {pw['all']['net']:+.5f} eff {pw['all']['corrective_eff']:.3f}",
              flush=True)

    # Part J: series where Stage 6 improved over old S1 vs not
    from scripts.error_diagnostics import ranking_errors
    d = pd.DataFrame({"target": V.y, "rel_t": V.rel}, index=V.index)
    errs = {}
    for k, sc in (("old", s1_old), ("new", s1_6)):
        d["score"] = sc
        errs[k] = ranking_errors(d, "score").groupby(level="id").mean()
    improved = set((errs["new"] < errs["old"]).loc[lambda x: x].index)
    sid = V.index.get_level_values("id").to_numpy()
    imp_mask = np.isin(sid, list(improved))
    bl = 0.9 * base + 0.1 * cnn
    res["partJ"] = {}
    for name, m in (("stage6_improved", imp_mask), ("stage6_not_improved", ~imp_mask)):
        res["partJ"][name] = pairwise_subset(V, base, bl, m)
    print(f"Part J (a=0.10): {json.dumps(res['partJ'], default=float)}", flush=True)

    # Part I: stability on no-break series
    nb = V.nobreak
    dfv = pd.DataFrame({"id": sid, "cnn": cnn, "base": base})[nb]
    res["partI_nobreak_step_volatility"] = {k: float(dfv.groupby("id")[k].diff().abs().mean()) for k in ("cnn", "base")}
    Path("results/recurrence_cnn.json").write_text(json.dumps(res, indent=2, default=float))

    ages = [f"age_{age_label(lo, hi)}" for lo, hi in AGE_BINS]
    rels = [f"rel_{age_label(lo, hi)}" for lo, hi in REL_BINS]
    P = pd.DataFrame(res["profiles"]).T
    print("\n== AUC by break age ==\n" + P[ages].astype(float).round(4).to_string())
    print("\n== TS-AUC by rel time / false alarms ==\n" + P[rels + ["fa_nobreak", "fa_prebreak"]].astype(float).round(4).to_string())
    for a, b in res["blends"].items():
        print(f"\n== pairwise by age, a={a} ==\n" + pd.DataFrame({k: b["pairwise"][k] for k in ["all"] + ages}).T.round(5).to_string())
        print("negative side: " + json.dumps(b["pairwise_neg"], default=lambda x: round(float(x), 5)))
    print(f"\nno-break step volatility: {res['partI_nobreak_step_volatility']}")


def pairwise_neg(V, base, other):
    """fix/break attributed to the NEGATIVE of each pair: are false alarms
    suppressed (fix) or created (break), split by no-break vs pre-break."""
    fix = np.zeros(len(base))
    brk = np.zeros(len(base))
    npair = np.zeros(len(base))
    for g in V.groups:
        y = V.y[g]
        pos, neg = g[y == 1], g[y == 0]
        bc = base[pos][:, None] > base[neg][None, :]
        oc = other[pos][:, None] > other[neg][None, :]
        fix[neg] = ((~bc) & oc).sum(axis=0)
        brk[neg] = (bc & ~oc).sum(axis=0)
        npair[neg] = len(pos)
    out = {}
    for name, m in (("neg_nobreak", (V.y == 0) & V.nobreak), ("neg_prebreak", (V.y == 0) & ~V.nobreak)):
        f, b, n = fix[m].sum(), brk[m].sum(), npair[m].sum()
        out[name] = {"fix_rate": f / n, "break_rate": b / n, "net": (f - b) / n, "eff": f / (f + b) if f + b else np.nan}
    return out


def pairwise_subset(V, base, other, series_mask):
    """pairwise net restricted to pairs whose POSITIVE comes from masked series."""
    f = b = n = 0
    for g in V.groups:
        y = V.y[g]
        pos, neg = g[(y == 1) & series_mask[g]], g[y == 0]
        if len(pos) == 0:
            continue
        bc = base[pos][:, None] > base[neg][None, :]
        oc = other[pos][:, None] > other[neg][None, :]
        f += int(((~bc) & oc).sum())
        b += int((bc & ~oc).sum())
        n += len(pos) * len(neg)
    return {"fix_rate": f / n, "break_rate": b / n, "net": (f - b) / n, "eff": f / (f + b) if f + b else float("nan")}


if __name__ == "__main__":
    {"prep": prep, "selftest": selftest, "train": train, "eval": evaluate}[sys.argv[1]]()

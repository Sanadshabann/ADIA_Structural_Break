"""Research Stage 7.5: stabilise and exploit the recurrence CNN
(docs/recurrence_cnn_stage75.md). Same representation as
stage7/cross_recurrence.py; this adds, all switchable per run:

  seed          independent seeds (Part A)
  wd            AdamW weight decay (Part B; Stage 7 used 1e-4)
  drop          Dropout2d after each conv block + Dropout in the head (Part B)
  width         channel multiplier (Part B; 1.0 = 32/64/128)
  lam_null      null-consistency weight (Part C): adjacent pseudo-online
                snapshots built ENTIRELY inside the clean history, penalty
                (p_t - p_{t+1})^2 on those pairs only. For a pseudo boundary
                s steps before the real history end, the reference bank is
                rebuilt from history BEFORE the pseudo boundary, so columns
                can never exactly coincide with reference states.
  ref_drop      fraction of reference rows zeroed per training sample (Part D)
  towers        "64" (Stage 7) or "32+128" two-resolution (Part I)

Checkpoint selection: holdout of train series (as in Stage 7); the canonical
val set is only touched once per run, for the final gate.

Run:  python -m stage7.stage75 run <tag> [key=value ...]
      python -m stage7.stage75 bench            (Part H CPU streaming benchmark)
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
from stage7.cross_recurrence import CACHE, DEV, M, R, VAL_IDS, Streams, sample_epoch, ts_auc_arrays  # noqa: E402

OUT_PREDS = Path("artifacts/stage75")
DEFAULTS = dict(seed=0, wd=1e-4, drop=0.0, width=1.0, lam_null=0.0, ref_drop=0.0, towers="64",
                epochs=15, lr=2e-3, bs=512, null_bs=128)


# ------------------------------------------------------------------ representation
def build(S, rows, steps, W=64, pseudo_shift=None, ref_drop=0.0, gen=None):
    """(B, 5, R, W) image. pseudo_shift (B,): treat position nh_c - shift as the
    online start (null snapshots inside history) and rebuild the reference bank
    from history before it. ref_drop: zero a random fraction of reference rows."""
    rows_t = torch.as_tensor(rows, device=DEV)
    steps_t = torch.as_tensor(steps, device=DEV)
    col = torch.arange(-W + 1, 1, device=DEV)
    rel = steps_t[:, None] + col[None, :]
    valid = rel >= 0
    lag = torch.arange(0, -M, -1, device=DEV)
    chans = []
    for c in range(2):
        arr = S.chan[c][rows_t]
        nh = S.nh_t[c][rows_t]
        start = nh if pseudo_shift is None else nh - torch.as_tensor(pseudo_shift, device=DEV)
        ends = start[:, None] + rel.clamp(min=0)
        if pseudo_shift is None:
            ref_ends = S.ref_idx[c][rows_t]
        else:  # evenly spaced over valid states strictly before the pseudo boundary
            frac = torch.linspace(0, 1, R, device=DEV)[None, :]
            ref_ends = ((M - 1) + frac * (start[:, None] - 1 - (M - 1)).float()).round().long()
        B = len(rows)
        onl = torch.gather(arr, 1, (ends[:, :, None] + lag).reshape(B, -1)).reshape(B, W, M)
        ref = torch.gather(arr, 1, (ref_ends[:, :, None] + lag).reshape(B, -1)).reshape(B, R, M)
        dn = torch.cdist(ref, onl) / S.sigma[c][rows_t][:, None, None]
        vm = valid[:, None, :].float()
        chans += [dn * vm, torch.exp(-0.5 * dn ** 2) * vm]
    x = torch.stack(chans + [valid[:, None, :].float().expand(-1, R, -1)], dim=1)
    if ref_drop > 0:
        keep = (torch.rand(x.shape[0], 1, R, 1, device=DEV, generator=gen) >= ref_drop).float()
        x = x * keep
    return x


# ------------------------------------------------------------------ model
class Tower(nn.Module):
    def __init__(self, width, drop):
        super().__init__()
        c1, c2, c3 = (max(8, int(round(c * width))) for c in (32, 64, 128))

        def blk(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()] + (
                [nn.Dropout2d(drop)] if drop > 0 else [])
        self.body = nn.Sequential(*blk(5, c1), nn.MaxPool2d(2), *blk(c1, c2), nn.MaxPool2d(2), *blk(c2, c3))
        self.out = c3

    def forward(self, x):
        return self.body(x).mean(dim=(2, 3))


class XRec(nn.Module):
    def __init__(self, width=1.0, drop=0.0, towers="64"):
        super().__init__()
        self.Ws = [int(w) for w in towers.split("+")]
        tw = width if len(self.Ws) == 1 else width * 0.7  # keep 2-tower params ~<=1.5x
        self.towers = nn.ModuleList([Tower(tw, drop) for _ in self.Ws])
        d = sum(t.out for t in self.towers)
        self.head = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), *([nn.Dropout(drop)] if drop > 0 else []),
                                  nn.Linear(32, 1))

    def forward(self, xs):
        return self.head(torch.cat([t(x) for t, x in zip(self.towers, xs)], dim=1)).squeeze(1)


def images(S, model, rows, steps, **kw):
    return [build(S, rows, steps, W=w, **kw) for w in model.Ws]


@torch.no_grad()
def predict(model, S, rows, bs=4096):
    model.eval()
    r = np.concatenate([np.full(S.no[i], i) for i in rows])
    t = np.concatenate([np.arange(S.no[i]) for i in rows])
    out = np.empty(len(r), np.float32)
    for i in range(0, len(r), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i: i + bs] = torch.sigmoid(model(images(S, model, r[i: i + bs], t[i: i + bs]))).float().cpu().numpy()
    return r, t, out


# ------------------------------------------------------------------ train
def run(tag, **cfg):
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator(device=DEV).manual_seed(cfg["seed"])
    S = Streams()
    val_set = set(np.load(VAL_IDS, allow_pickle=True).tolist())
    rows_val = np.array([i for i, sid in enumerate(S.ids) if sid in val_set])
    rows_tr = np.array([i for i, sid in enumerate(S.ids) if sid not in val_set])
    np.random.default_rng(0).shuffle(rows_tr)  # SAME holdout for every run/seed
    rows_es, rows_fit = rows_tr[: len(rows_tr) // 10], rows_tr[len(rows_tr) // 10:]
    model = XRec(cfg["width"], cfg["drop"], cfg["towers"]).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n_per_epoch = len(sample_epoch(S, rows_fit, np.random.default_rng(99))[0])
    spe = n_per_epoch // cfg["bs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * spe)
    lossf = nn.BCEWithLogitsLoss()
    min_nh = np.minimum(S.nh, S.nhw)
    best, best_ep, log, t0 = -1.0, -1, [], time.time()
    ckpt = CACHE / f"xrec75_{tag}.pt"
    print(f"[{tag}] cfg={cfg} params={n_params:,}", flush=True)
    for ep in range(cfg["epochs"]):
        model.train()
        r, t = sample_epoch(S, rows_fit, rng)
        tot = tot_c = 0.0
        for b in range(spe):
            rb, tb = r[b * cfg["bs"]:(b + 1) * cfg["bs"]], t[b * cfg["bs"]:(b + 1) * cfg["bs"]]
            y = torch.from_numpy(S.labels(rb, tb)).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(images(S, model, rb, tb, ref_drop=cfg["ref_drop"], gen=gen)).float(), y)
                if cfg["lam_null"] > 0:
                    rn = rng.choice(rows_fit, cfg["null_bs"])
                    shift = rng.integers(70, (min_nh[rn] // 2).clip(71, None))  # pseudo online = last `shift` history pts
                    tn = (rng.random(len(rn)) * (shift - 2)).astype(np.int64)
                    pa = torch.sigmoid(model(images(S, model, rn, tn, pseudo_shift=shift)).float())
                    pb = torch.sigmoid(model(images(S, model, rn, tn + 1, pseudo_shift=shift)).float())
                    lc = ((pa - pb) ** 2).mean()
                    loss = loss + cfg["lam_null"] * lc
                    tot_c += lc.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        re, te, se = predict(model, S, rows_es)
        a_es = ts_auc_arrays(re, te, S.labels(re, te), se)
        log.append({"epoch": ep, "loss": tot / spe, "consistency": tot_c / spe, "holdout": a_es})
        print(f"[{tag}] epoch {ep}: loss {tot / spe:.4f} cons {tot_c / spe:.5f} holdout {a_es:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if a_es > best:
            best, best_ep = a_es, ep
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    rv, tv, sv = predict(model, S, rows_val)
    OUT_PREDS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": S.ids[rv], "rel_t": tv, "score": sv}).to_parquet(OUT_PREDS / f"{tag}.parquet")
    meta = {"tag": tag, "cfg": cfg, "params": n_params, "best_epoch": best_ep, "best_holdout": best,
            "log": log, "checkpoint": str(ckpt)}
    (OUT_PREDS / f"{tag}.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"[{tag}] best epoch {best_ep} holdout {best:.4f} -> {OUT_PREDS / tag}.parquet", flush=True)


# ------------------------------------------------------------------ Part H
def bench(n_steps=3000):
    """CPU single-series streaming benchmark with incremental recurrence update:
    reference states precomputed once; per step only the newest lag state's
    distances to the 64 references are computed and written into a ring buffer."""
    torch.set_num_threads(1)
    z = np.load(CACHE / "streams.npz")
    x = np.load(CACHE / "xrec_meta.npz")
    raw, wht, meta = z["raw"], z["wht"], z["meta"]
    i = int(np.argmax(meta[:, 3]))  # longest online segment
    nh = (meta[i, 1], meta[i, 2])
    med, mad = x["scale"][i]
    streams = ((raw[i] - med) / mad, wht[i])
    refs = [np.stack([s[x["ref_idx"][c, i] - k] for k in range(M)], axis=1) for c, s in enumerate(streams)]
    sig = x["sigma"][:, i]
    model = XRec().eval()  # latency does not depend on weight values
    scripted = torch.jit.trace(model, ([torch.zeros(1, 5, R, 64)],))
    buf = np.zeros((5, R, 64), np.float32)
    res = {"update": [], "forward_eager": [], "forward_script": []}
    n = min(n_steps, int(meta[i, 3]))
    with torch.inference_mode():
        for t in range(n):
            t0 = time.perf_counter()
            buf[:, :, :-1] = buf[:, :, 1:]  # shift ring (W=64, 5 x 64 x 63 floats)
            for c in range(2):
                p = nh[c] + t
                v = streams[c][[p, p - 1, p - 2]]
                dn = np.sqrt(((refs[c] - v) ** 2).sum(axis=1)) / sig[c]
                buf[2 * c, :, -1] = dn
                buf[2 * c + 1, :, -1] = np.exp(-0.5 * dn ** 2)
            buf[4, :, -1] = 1.0
            xt = torch.from_numpy(buf)[None]
            t1 = time.perf_counter()
            model([xt])
            t2 = time.perf_counter()
            scripted([xt])
            t3 = time.perf_counter()
            res["update"].append(t1 - t0)
            res["forward_eager"].append(t2 - t1)
            res["forward_script"].append(t3 - t2)
    out = {}
    for k, v in res.items():
        v = np.array(v[50:]) * 1e3
        out[k] = {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)),
                  "p99_ms": float(np.percentile(v, 99))}
    tot = out["update"]["median_ms"] + min(out["forward_eager"]["median_ms"], out["forward_script"]["median_ms"])
    out["total_median_ms"] = tot
    out["est_hours_5M_points_single_process"] = tot * 5e6 / 1e3 / 3600
    print(json.dumps(out, indent=2), flush=True)
    Path("results/stage75_cpu_bench.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench()
    else:
        kv = dict(a.split("=", 1) for a in sys.argv[3:])
        cast = {k: type(DEFAULTS[k]) for k in DEFAULTS}
        run(sys.argv[2], **{k: cast[k](v) for k, v in kv.items()})

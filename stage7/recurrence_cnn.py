"""Research Stage 7 (moonshot): 2D cross-recurrence representation + small
CNN (docs/2d_representation.md).

Representation (one, two channels): for online step t, the 128 delay
vectors v_k = (x_{k-2}, x_{k-1}, x_k) of [last 64 history points | last 64
points of the stream up to t] give a 128x128 recurrence matrix
R_ij = exp(-||v_i - v_j||^2 / (2m)). Diagonal blocks = within-history and
within-recent geometry, off-diagonal blocks = history-vs-recent
cross-recurrence; a break shows up as block structure. Channels: raw
(history-standardised) and AR/EWMA/PIT-whitened. Fully causal: only
history + observations <= t. The earlier spatial_cnn/ moonshot used a
time x quantile occupancy image (distribution shape); this is pairwise
dependence/recurrence geometry instead.

Matrices are built on the GPU per batch from per-series streams (never
materialised), so every online step can be scored.

Phases: python -m stage7.recurrence_cnn prep | train | eval
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import build_whitening_stream_full, historical_whitening_fit  # noqa: E402

CACHE = Path("stage7/cache")
W_HIST, W_REC, M = 64, 64, 3
N_VEC = W_HIST + W_REC
VAL_IDS = "artifacts/s1_whitening_bocpd_time_val_preds_ids.npy"
SEED = 0
DEV = "cuda"


# ------------------------------------------------------------------ prep
def _prep_one(args):
    sid, hist, online = args
    fit = historical_whitening_fit(hist)
    z_on, _ = build_whitening_stream_full(online, fit)
    mu, sd = hist.mean(), hist.std() + 1e-12
    raw = (np.concatenate([hist, online]).astype(np.float64) - mu) / sd
    wht = np.concatenate([fit["z_pit_hist"], z_on]).astype(np.float64)
    return sid, raw.astype(np.float32), wht.astype(np.float32), len(hist), len(fit["z_pit_hist"]), len(online)


def prep():
    X = pd.read_parquet("Data/X_train.parquet")
    tau = pd.read_parquet("Data/y_train_index.parquet")["tau_index"]
    jobs = []
    for sid, s in X.groupby(level="id"):
        jobs.append((sid, s.loc[s.period == 1, "value"].values, s.loc[s.period == 2, "value"].values))
    del X
    with Pool(16) as pool:
        res = pool.map(_prep_one, jobs, chunksize=32)
    res.sort(key=lambda r: r[0])
    n = len(res)
    L = max(len(r[1]) for r in res)
    raw = np.zeros((n, L), np.float32)
    wht = np.zeros((n, L), np.float32)
    meta = np.zeros((n, 5), np.int64)  # id, nh_raw, nh_wht, n_online, tau_index
    for i, (sid, r, w, nh, nhw, no) in enumerate(res):
        raw[i, : len(r)] = r
        wht[i, : len(w)] = w
        meta[i] = (sid, nh, nhw, no, tau.loc[sid])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "streams.npz", raw=raw, wht=wht, meta=meta)
    print(f"prep: {n} series, max len {L}", flush=True)


# ------------------------------------------------------------------ data
class Streams:
    def __init__(self):
        z = np.load(CACHE / "streams.npz")
        self.raw = torch.from_numpy(z["raw"]).to(DEV)
        self.wht = torch.from_numpy(z["wht"]).to(DEV)
        m = z["meta"]
        self.ids, self.nh, self.nhw, self.no, self.tau = (m[:, i] for i in range(5))
        self.nh_t = torch.from_numpy(self.nh).to(DEV)
        self.nhw_t = torch.from_numpy(self.nhw).to(DEV)
        # vector k of the 128 ends at: history positions nh-64..nh-1, then stream positions t-63..t
        self.off_h = torch.arange(-W_HIST, 0, device=DEV)
        self.off_r = torch.arange(-W_REC + 1, 1, device=DEV)
        self.lag = torch.arange(-(M - 1), 1, device=DEV)

    def batch(self, rows, steps, hist_shift=None):
        """rows: series row indices, steps: online step (0-based) -> (B,2,128,128), (B,).
        hist_shift (train only): per-sample fraction in [0,1) moving the history
        reference block back into the history. With a fixed block (the last 64
        history points) every sample of a series shares an identical fingerprint,
        and the first run memorised series identity -> tau (train BCE 0.44->0.18
        while holdout TS-AUC fell 0.525->0.510). Any history block is a valid
        break-free reference; inference always uses the last 64 points."""
        rows_t = torch.as_tensor(rows, device=DEV)
        steps_t = torch.as_tensor(steps, device=DEV)
        chans = []
        for arr, nh in ((self.raw, self.nh_t[rows_t]), (self.wht, self.nhw_t[rows_t])):
            h_end = nh
            if hist_shift is not None:
                room = nh - W_HIST - M - 1
                h_end = nh - (torch.as_tensor(hist_shift, device=DEV) * room).long()
            ends = torch.cat([h_end[:, None] + self.off_h[None, :],
                              (nh + steps_t)[:, None] + self.off_r[None, :]], dim=1)  # (B,128)
            idx = ends[:, :, None] + self.lag[None, None, :]  # (B,128,M)
            v = torch.gather(arr[rows_t], 1, idx.reshape(len(rows), -1)).reshape(len(rows), N_VEC, M)
            d2 = torch.cdist(v, v).pow(2)
            chans.append(torch.exp(-d2 / (2 * M)))
        x = torch.stack(chans, dim=1)
        return x, torch.log1p(steps_t.float())

    def labels(self, rows, steps):
        tau = self.tau[rows]
        return ((tau >= 0) & (steps >= tau)).astype(np.float32)


# ------------------------------------------------------------------ model
class RecurrenceCNN(nn.Module):
    def __init__(self, ch=(32, 64, 128, 128)):
        super().__init__()
        layers, c_in = [], 2
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, stride=2, padding=1), nn.BatchNorm2d(c), nn.GELU(),
                       nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU()]
            c_in = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(c_in + 1, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, log_t):
        h = self.body(x).mean(dim=(2, 3))
        return self.head(torch.cat([h, log_t[:, None]], dim=1)).squeeze(1)


def all_steps(S, rows):
    r = np.concatenate([np.full(S.no[i], i) for i in rows])
    t = np.concatenate([np.arange(S.no[i]) for i in rows])
    return r, t


@torch.no_grad()
def predict(model, S, rows, bs=2048):
    model.eval()
    r, t = all_steps(S, rows)
    out = np.empty(len(r), np.float32)
    for i in range(0, len(r), bs):
        x, lt = S.batch(r[i: i + bs], t[i: i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i: i + bs] = torch.sigmoid(model(x, lt)).float().cpu().numpy()
    return r, t, out


def ts_auc_arrays(r, t, y, s):
    from scripts.metrics import ts_auc
    df = pd.DataFrame({"id": r, "time": t, "target": y, "score": s}).set_index(["id", "time"])
    return ts_auc(df, "score")


# ------------------------------------------------------------------ train
def train(epochs=12, per_series=48, bs=512, lr=2e-3):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    S = Streams()
    val_ids = set(np.load(VAL_IDS, allow_pickle=True).tolist())
    rows_tr = np.array([i for i, sid in enumerate(S.ids) if sid not in val_ids])
    rng.shuffle(rows_tr)
    n_in = len(rows_tr) // 10
    rows_es, rows_fit = rows_tr[:n_in], rows_tr[n_in:]
    print(f"fit {len(rows_fit)} series, early-stop holdout {len(rows_es)}, canonical val {len(val_ids)}", flush=True)

    model = RecurrenceCNN().to(DEV)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = len(rows_fit) * per_series // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
    lossf = nn.BCEWithLogitsLoss()
    best, t0 = -1.0, time.time()
    for ep in range(epochs):
        model.train()
        r = np.repeat(rows_fit, per_series)
        t = (rng.random(len(r)) * S.no[r]).astype(np.int64)
        perm = rng.permutation(len(r))
        r, t = r[perm], t[perm]
        tot = 0.0
        for b in range(steps_per_epoch):
            rb, tb = r[b * bs:(b + 1) * bs], t[b * bs:(b + 1) * bs]
            x, lt = S.batch(rb, tb, hist_shift=rng.random(len(rb)))
            y = torch.from_numpy(S.labels(rb, tb)).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x, lt).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        re, te, se = predict(model, S, rows_es)
        auc = ts_auc_arrays(re, te, S.labels(re, te), se)
        print(f"epoch {ep}: loss {tot / steps_per_epoch:.4f}  holdout TS-AUC {auc:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)
        if auc > best:
            best = auc
            torch.save(model.state_dict(), CACHE / "best.pt")
    print(f"best holdout TS-AUC {best:.4f}", flush=True)


# ------------------------------------------------------------------ eval
def evaluate():
    from raw_ar_features.baseline import load_current_best
    from scripts.error_diagnostics import ranking_errors
    S = Streams()
    model = RecurrenceCNN().to(DEV)
    model.load_state_dict(torch.load(CACHE / "best.pt"))
    val_ids = np.load(VAL_IDS, allow_pickle=True)
    pos = {sid: i for i, sid in enumerate(S.ids)}
    rows = np.array([pos[s] for s in val_ids])
    r, t, s = predict(model, S, rows)

    blend, target, s1_ens, s2 = load_current_best()
    tt = blend.index.get_level_values("time").to_numpy()
    rel = tt - pd.Series(tt, index=blend.index).groupby(level="id").transform("min").to_numpy()
    key = pd.MultiIndex.from_arrays([S.ids[r], t], names=["id", "rel_t"])
    cnn = pd.Series(s, index=key)
    bkey = pd.MultiIndex.from_arrays([blend.index.get_level_values("id"), np.asarray(rel)], names=["id", "rel_t"])
    cnn = cnn.reindex(bkey)
    assert cnn.notna().all(), "CNN preds do not cover the val rows"
    cnn.index = blend.index
    pd.DataFrame({"cnn": cnn, "baseline": blend, "target": target}).to_parquet(
        "artifacts/stage7_recurrence_cnn_val_preds.parquet")

    from scripts.metrics import ts_auc
    auc = lambda x: ts_auc(pd.DataFrame({"score": x, "target": target}), "score")  # noqa: E731
    print(f"CNN standalone {auc(cnn):.4f}", flush=True)

    # Stage 6 moved the baseline: new 4-way S1 (base-39 + ssa+rocket+cplx) at the
    # OLD weights blended with S2 at a=0.95 -> 0.6310. Test the CNN against both.
    s6 = pd.read_parquet("artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet")
    assert s6.index.equals(blend.index)
    w = {"xgb": 0.1, "CatBoost-deep": 0.4, "ExtraTrees": 0.2, "RandomForest": 0.3}
    s6_blend = 0.95 * sum(wk * s6[f"new_{k}"] for k, wk in w.items()) + 0.05 * s2.reindex(blend.index)
    baselines = {"old_0.6260": blend, "stage6_0.6310": s6_blend}

    stage1 = pd.read_parquet("artifacts/intrinsic_detectability_matrix_scored.parquet")
    hf = stage1.index[(stage1["overall_detect_score"] >= 0.70) & (stage1["err_baseline"] >= 0.55)]
    hf = hf[np.isin(hf, val_ids)]
    d = pd.DataFrame({"target": target}, index=blend.index)
    d["rel_t"] = np.asarray(rel)

    def hf_err(sc):
        d["score"] = np.asarray(sc)
        return ranking_errors(d, "score").groupby(level="id").mean().reindex(hf).mean()

    print(f"  high-detect/baseline-fail (n={len(hf)}) mean rank err [cnn]: {hf_err(cnn):.3f}", flush=True)
    for bname, base in baselines.items():
        base_auc = auc(base)
        print(f"baseline {bname}: {base_auc:.4f}   corr(cnn, baseline) {np.corrcoef(cnn, base)[0, 1]:.3f}",
              flush=True)
        best = (0.0, base_auc)
        for a in np.arange(0.05, 0.51, 0.05):
            v = auc((1 - a) * base + a * cnn)
            print(f"  [{bname}] blend a(cnn)={a:.2f}: {v:.4f} ({v - base_auc:+.4f})", flush=True)
            if v > best[1]:
                best = (a, v)
        bb = (1 - best[0]) * base + best[0] * cnn
        print(f"best blend [{bname}]: a={best[0]:.2f} {best[1]:.4f} delta {best[1] - base_auc:+.4f}  "
              f"corr(blend, baseline) {np.corrcoef(bb, base)[0, 1]:.4f}", flush=True)
        print(f"  high-detect/baseline-fail [{bname}] baseline {hf_err(base):.3f} -> best blend {hf_err(bb):.3f}",
              flush=True)


if __name__ == "__main__":
    {"prep": prep, "train": train, "eval": evaluate}[sys.argv[1]]()

"""Stage 6.5 analysis (docs/orthogonal_features.md, Stage 6.5 section).

  report      Part A/C: every ensemble arm at frozen weights -- overall TS-AUC,
              delta vs 0.6260, AUC by break age, by relative time, no-break
              false-alarm rate, pairwise fix/break vs the old 0.6260 ensemble.
  specialist  Part D: ExtraTrees on short-window features only, gated
              pairwise against the 0.6310 ensemble (overall + by break age).
  s2          Part E: S2's pairwise value on top of the new S1, by age / rel_t.

Metric conventions (all TS-AUC-consistent, weight n_pos(t)*n_neg(t)):
  AUC restricted to a positive subset P = sum_{i in P} c_i / sum_{i in P} n_neg(t_i)
  where c_i = #negatives at the same rel_t scored below positive i (+0.5 ties).
  With P = all positives this is exactly TS-AUC. Relative-time bins restrict
  P (and implicitly the negatives) to steps in the bin.
  no-break false alarm = mean over negatives of no-break series of the
  fraction of same-step positives scored below them (lower is better).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OLD_W = {"xgb": 0.1, "CatBoost-deep": 0.4, "ExtraTrees": 0.2, "RandomForest": 0.3}
AGE_BINS = [(0, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 10 ** 9)]
REL_BINS = [(0, 15), (16, 63), (64, 255), (256, 10 ** 9)]
ARMS = ["ssa", "rocket", "cplx", "ssa+rocket", "ssa+cplx", "rocket+cplx", "ssa+rocket+cplx",
        "ssa+rocket+cplx+short"]
OUT = Path("results/stage65.json")


def age_label(lo, hi):
    return f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi}"


class Val:
    """Canonical val rows (Stage-0.75 order) with rel_t / break age / groups."""

    def __init__(self):
        old = pd.read_parquet("artifacts/ensemble_diversity_stage3_val_preds.parquet")
        self.index = old.index
        self.old = old
        self.y = old["target"].to_numpy().astype(np.int8)
        tt = self.index.get_level_values("time").to_numpy()
        ids = self.index.get_level_values("id").to_numpy()
        self.rel = tt - pd.Series(tt, index=self.index).groupby(level="id").transform("min").to_numpy()
        tau = pd.read_parquet("Data/y_train_index.parquet")["tau_index"].reindex(ids).to_numpy()
        self.age = np.where((tau >= 0) & (self.y == 1), self.rel - tau, -1)
        self.nobreak = tau < 0
        self.s2 = pd.read_parquet("artifacts/meta_gru_base_val.parquet")["s2_score"].reindex(self.index).to_numpy()
        order = np.argsort(self.rel, kind="stable")
        bounds = np.flatnonzero(np.diff(self.rel[order])) + 1
        self.groups = [g for g in np.split(order, bounds) if 0 < self.y[g].sum() < len(g)]

    def learners(self, arm):
        if arm == "old":
            return {k: self.old[k].to_numpy() for k in OLD_W}
        p = pd.read_parquet(f"artifacts/stage6_ensemble_val_preds_{arm.replace('+', '_')}.parquet")
        assert p.index.equals(self.index)
        return {k: p[f"new_{k}"].to_numpy() for k in OLD_W}

    def s1(self, arm, w=OLD_W):
        L = self.learners(arm)
        return sum(wk * L[k] for k, wk in w.items())


def rank_stats(V, s):
    """c (positives: #neg below +0.5 ties), nn (n_neg at that step), fa (negatives: frac pos below)."""
    c = np.full(len(s), np.nan)
    nn = np.full(len(s), np.nan)
    fa = np.full(len(s), np.nan)
    for g in V.groups:
        y, sc = V.y[g], s[g]
        pos, neg = g[y == 1], g[y == 0]
        sn, sp = np.sort(s[neg]), np.sort(s[pos])
        lo = np.searchsorted(sn, s[pos], "left")
        hi = np.searchsorted(sn, s[pos], "right")
        c[pos] = lo + 0.5 * (hi - lo)
        nn[pos] = len(neg)
        lo = np.searchsorted(sp, s[neg], "left")
        hi = np.searchsorted(sp, s[neg], "right")
        fa[neg] = (lo + 0.5 * (hi - lo)) / len(pos)
    return c, nn, fa


def profile(V, s):
    c, nn, fa = rank_stats(V, s)
    pos = V.y == 1
    ok = pos & ~np.isnan(c)
    out = {"ts_auc": c[ok].sum() / nn[ok].sum()}
    for lo, hi in AGE_BINS:
        m = ok & (V.age >= lo) & (V.age <= hi)
        out[f"age_{age_label(lo, hi)}"] = c[m].sum() / nn[m].sum()
    for lo, hi in REL_BINS:
        m = ok & (V.rel >= lo) & (V.rel <= hi)
        out[f"rel_{age_label(lo, hi)}"] = c[m].sum() / nn[m].sum()
    neg_ok = (V.y == 0) & ~np.isnan(fa)
    out["fa_nobreak"] = np.nanmean(fa[neg_ok & V.nobreak])
    out["fa_prebreak"] = np.nanmean(fa[neg_ok & ~V.nobreak])
    return out


def pairwise(V, base, other):
    """fix/break counts attributed to the positive of each pair, by age & rel bin."""
    fix = np.zeros(len(base))
    brk = np.zeros(len(base))
    npairs = np.zeros(len(base))
    for g in V.groups:
        y = V.y[g]
        pos, neg = g[y == 1], g[y == 0]
        bc = base[pos][:, None] > base[neg][None, :]
        oc = other[pos][:, None] > other[neg][None, :]
        fix[pos] = ((~bc) & oc).sum(axis=1)
        brk[pos] = (bc & ~oc).sum(axis=1)
        npairs[pos] = len(neg)

    def agg(m):
        f, b, n = fix[m].sum(), brk[m].sum(), npairs[m].sum()
        return {"fix_rate": f / n, "break_rate": b / n, "net": (f - b) / n,
                "corrective_eff": f / (f + b) if f + b else float("nan")}

    pos = V.y == 1
    out = {"all": agg(pos)}
    for lo, hi in AGE_BINS:
        out[f"age_{age_label(lo, hi)}"] = agg(pos & (V.age >= lo) & (V.age <= hi))
    for lo, hi in REL_BINS:
        out[f"rel_{age_label(lo, hi)}"] = agg(pos & (V.rel >= lo) & (V.rel <= hi))
    return out


def ensemble(V, arm, alpha):
    return alpha * V.s1(arm) + (1 - alpha) * V.s2


def save(key, val):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = val
    OUT.write_text(json.dumps(res, indent=2, default=float))


# ---------------------------------------------------------------- Part A/C
def report():
    V = Val()
    old_ens = ensemble(V, "old", 0.90)
    rows = {}
    for arm in ["old"] + ARMS:
        try:
            cands = {a: ensemble(V, arm, a) for a in (0.90, 0.95)}
        except FileNotFoundError:
            print(f"(skip {arm}: preds not built yet)")
            continue
        prof = {a: profile(V, s) for a, s in cands.items()}
        a_best = max(prof, key=lambda a: prof[a]["ts_auc"])
        p = prof[a_best]
        p["alpha"] = a_best
        p["delta_vs_0.6260"] = p["ts_auc"] - 0.6260
        if arm != "old":
            p["pairwise_vs_old"] = pairwise(V, old_ens, cands[a_best])["all"]
        rows[arm] = p
        print(f"{arm:24s} a={a_best:.2f} TS-AUC={p['ts_auc']:.4f} ({p['delta_vs_0.6260']:+.4f})", flush=True)
    save("report", rows)
    df = pd.DataFrame(rows).T
    age_cols = [f"age_{age_label(lo, hi)}" for lo, hi in AGE_BINS]
    rel_cols = [f"rel_{age_label(lo, hi)}" for lo, hi in REL_BINS]
    print("\n== overall / false alarms ==")
    print(df[["alpha", "ts_auc", "delta_vs_0.6260", "fa_nobreak", "fa_prebreak"]].astype(float).round(4).to_string())
    print("\n== AUC by break age ==")
    print(df[age_cols].astype(float).round(4).to_string())
    print("\n== TS-AUC by relative time ==")
    print(df[rel_cols].astype(float).round(4).to_string())
    print("\n== pairwise vs old 0.6260 ==")
    pw = {k: v["pairwise_vs_old"] for k, v in rows.items() if "pairwise_vs_old" in v}
    print(pd.DataFrame(pw).T.round(5).to_string())


# ---------------------------------------------------------------- Part D
def specialist_cols():
    from s1.features import FAMILIES
    s1 = [c for fam in FAMILIES.values() for c in fam if not c.endswith("_128")]
    whiten = ["whiten_cusum", "whiten_tail_diff_2sigma", "whiten_tail_diff_3sigma", "whiten_roll_mean_32",
              "whiten_roll_var_32", "scale_ratio", "scale_log_diff"]
    ctx = ["bocpd_score", "rel_t", "log_rel_t"]
    return s1 + whiten + ctx


def specialist():
    import xgboost  # noqa: F401  (import order: keep sklearn after pandas/xgb like other scripts)
    from sklearn.ensemble import ExtraTreesClassifier
    from scripts.learning_curve_and_weighting import load
    t0 = time.time()
    data = load()
    base_cols = specialist_cols()
    blocks = []
    import pyarrow.parquet as pq
    for fam in ("ssa", "rocket", "cplx", "short"):
        path = f"orthogonal/cache/{fam}.parquet"
        names = [c for c in pq.read_schema(path).names if "_w" in c]
        keep = [c for c in names if int(c.rsplit("_w", 1)[1]) <= 64]  # read only short-window columns
        blocks.append(pd.read_parquet(path, columns=keep).reindex(data.index))
    X = np.hstack([data[base_cols].to_numpy(np.float32)] + [b.to_numpy(np.float32) for b in blocks])
    ncols = X.shape[1]
    del blocks
    y = data["target"].to_numpy(np.int8)
    V = Val()
    ids = data.index.get_level_values("id")
    vm = ids.isin(V.index.get_level_values("id").unique())
    assert data.index[vm].equals(V.index)
    Xtr, Xva, ytr = X[~vm], X[vm], y[~vm]
    del X, data
    print(f"[{time.time() - t0:.0f}s] specialist: {ncols} short-window cols, train {Xtr.shape}", flush=True)
    m = ExtraTreesClassifier(n_estimators=150, max_depth=10, n_jobs=28, max_samples=0.5,
                             bootstrap=True, random_state=0)
    m.fit(Xtr, ytr)
    spec = m.predict_proba(Xva)[:, 1]
    del m, Xtr
    pd.DataFrame({"specialist": spec}, index=V.index).to_parquet("artifacts/stage65_specialist_val_preds.parquet")

    base = ensemble(V, "ssa+rocket+cplx", 0.95)
    base_prof = profile(V, base)
    out = {"standalone": profile(V, spec), "base_0.6310": base_prof, "blends": {}}
    print(f"[{time.time() - t0:.0f}s] specialist standalone {out['standalone']['ts_auc']:.4f}; "
          f"base {base_prof['ts_auc']:.4f}", flush=True)
    for a in (0.05, 0.10, 0.20, 0.30):
        bl = (1 - a) * base + a * spec
        p = profile(V, bl)
        p["pairwise"] = pairwise(V, base, bl)
        out["blends"][a] = p
        pw = p["pairwise"]
        early = [pw[f"age_{age_label(lo, hi)}"]["corrective_eff"] for lo, hi in AGE_BINS[:4]]
        print(f"  a={a:.2f} TS-AUC {p['ts_auc']:.4f} ({p['ts_auc'] - base_prof['ts_auc']:+.4f})  "
              f"net {pw['all']['net']:+.5f} eff {pw['all']['corrective_eff']:.3f}  "
              f"early-age eff {[round(e, 3) for e in early]}", flush=True)
    save("specialist", out)


# ---------------------------------------------------------------- Part E
def s2():
    V = Val()
    s1_new = V.s1("ssa+rocket+cplx")
    s1_prof = profile(V, s1_new)
    out = {"s1_only": s1_prof}
    print(f"new S1 alone {s1_prof['ts_auc']:.4f}", flush=True)
    for a in (0.95, 0.90, 0.80):
        bl = a * s1_new + (1 - a) * V.s2
        p = profile(V, bl)
        p["pairwise"] = pairwise(V, s1_new, bl)
        out[f"alpha_{a}"] = p
        print(f"  S1+S2 a={a:.2f} TS-AUC {p['ts_auc']:.4f} ({p['ts_auc'] - s1_prof['ts_auc']:+.4f})  "
              f"net {p['pairwise']['all']['net']:+.5f}", flush=True)
    save("s2", out)
    p = out["alpha_0.95"]
    print("\n== S2 at a=0.95 on top of new S1: by break age ==")
    print(pd.DataFrame({k: {"auc_S1": s1_prof[k], "auc_S1+S2": p[k], **p["pairwise"][k]}
                        for k in [f"age_{age_label(lo, hi)}" for lo, hi in AGE_BINS]}).T.round(5).to_string())
    print("\n== ... by relative time ==")
    print(pd.DataFrame({k: {"auc_S1": s1_prof[k], "auc_S1+S2": p[k], **p["pairwise"][k]}
                        for k in [f"rel_{age_label(lo, hi)}" for lo, hi in REL_BINS]}).T.round(5).to_string())


if __name__ == "__main__":
    {"report": report, "specialist": specialist, "s2": s2}[sys.argv[1]]()

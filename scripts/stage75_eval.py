"""Stage 7.5 evaluation from saved predictions (docs/recurrence_cnn_stage75.md).

  python scripts/stage75_eval.py table [tag ...]      Parts A/B/C/D/I candidate table
  python scripts/stage75_eval.py deep <tag|avg:t1,t2,...>   Parts E/F/G for one candidate

Candidates: "S7_seed0" = the Stage-7 checkpoint (recurrence_score in
artifacts/recurrence_cnn_val_preds.parquet); other tags = artifacts/stage75/<tag>.parquet.
"avg:a,b,c" = mean of several candidates' predictions.
Baseline for every gate = the 0.6316 ensemble (stage-6 S1 retuned weights + S2 at 0.95).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.stage65 import AGE_BINS, Val, age_label, profile, pairwise  # noqa: E402

REL_BINS_E = [(0, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 255), (256, 511), (512, 10 ** 9)]
BLEND_A = (0.05, 0.10, 0.15, 0.20)
OUT = Path("results/stage75.json")

V = Val()
_P = pd.read_parquet("artifacts/recurrence_cnn_val_preds.parquet")
BASE = _P["baseline_06316_score"].to_numpy()
S1 = _P["stage6_s1_score"].to_numpy()
S2 = _P["s2_score"].to_numpy()
KEY = pd.MultiIndex.from_arrays([V.index.get_level_values("id"), V.rel])
SID = V.index.get_level_values("id").to_numpy()


def load(tag):
    if tag.startswith("avg:"):
        return np.mean([load(t) for t in tag[4:].split(",")], axis=0)
    if tag == "S7_seed0":
        return _P["recurrence_score"].to_numpy()
    p = pd.read_parquet(f"artifacts/stage75/{tag}.parquet")
    s = pd.Series(p["score"].to_numpy(), index=pd.MultiIndex.from_arrays([p["id"], p["rel_t"]])).reindex(KEY)
    assert s.notna().all(), tag
    return s.to_numpy()


def jumpiness(s, mask):
    d = pd.Series(s).groupby(SID).diff().abs().to_numpy()
    return float(np.nanmean(d[mask]))


def row_pairwise(base, other):
    """Per-row fix/break counts, attributed to BOTH members of each pair."""
    fix = np.zeros(len(base))
    brk = np.zeros(len(base))
    npair = np.zeros(len(base))
    for g in V.groups:
        y = V.y[g]
        pos, neg = g[y == 1], g[y == 0]
        bc = base[pos][:, None] > base[neg][None, :]
        oc = other[pos][:, None] > other[neg][None, :]
        f, b = (~bc) & oc, bc & ~oc
        fix[pos] += f.sum(1)
        brk[pos] += b.sum(1)
        npair[pos] += len(neg)
        fix[neg] += f.sum(0)
        brk[neg] += b.sum(0)
        npair[neg] += len(pos)
    return fix, brk, npair


def agg(fix, brk, npair, m):
    f, b, n = fix[m].sum(), brk[m].sum(), npair[m].sum()
    return {"fix": f / n, "break": b / n, "net": (f - b) / n, "eff": f / (f + b) if f + b else float("nan"),
            "n_rows": int(m.sum())}


def summarize(tag):
    c = load(tag)
    base_auc = profile(V, BASE)["ts_auc"]
    blends = {a: profile(V, (1 - a) * BASE + a * c)["ts_auc"] for a in BLEND_A}
    a_best = max(blends, key=blends.get)
    bl = (1 - a_best) * BASE + a_best * c
    pw = pairwise(V, BASE, bl)
    pos_age = {k: pw[k] for k in pw if k.startswith("age_")}
    grp = lambda keys: float(np.mean([pos_age[k]["corrective_eff"] for k in keys]))  # noqa: E731
    ages = [f"age_{age_label(lo, hi)}" for lo, hi in AGE_BINS]
    meta = {}
    mp = Path(f"artifacts/stage75/{tag}.json")
    if mp.exists():
        m = json.loads(mp.read_text())
        meta = {"best_epoch": m["best_epoch"], "best_holdout": m["best_holdout"], "params": m["params"]}
    elif tag == "S7_seed0":
        meta = {"best_epoch": 2, "best_holdout": 0.5904, "params": 98433}
    return {
        **meta, "standalone": profile(V, c)["ts_auc"], "best_a": a_best, "blend": blends[a_best],
        "gain": blends[a_best] - base_auc, "blends": blends,
        "fix": pw["all"]["fix_rate"], "break": pw["all"]["break_rate"], "net": pw["all"]["net"],
        "eff": pw["all"]["corrective_eff"],
        "eff_age_0-16": grp(ages[:3]), "eff_age_17-128": grp(ages[3:6]), "eff_age_129+": grp(ages[6:]),
        "jump_nobreak": jumpiness(c, V.nobreak), "corr_base": float(np.corrcoef(c, BASE)[0, 1]),
    }


def save(key, val):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = val
    OUT.write_text(json.dumps(res, indent=2, default=float))


def table(tags):
    rows = {}
    for t in tags:
        try:
            rows[t] = summarize(t)
            save(f"cand:{t}", rows[t])
        except (FileNotFoundError, AssertionError) as e:
            print(f"(skip {t}: {e})")
    cols = ["best_epoch", "best_holdout", "params", "standalone", "best_a", "blend", "gain", "net", "eff",
            "eff_age_0-16", "eff_age_17-128", "eff_age_129+", "jump_nobreak", "corr_base"]
    df = pd.DataFrame(rows).T
    print(df[[c for c in cols if c in df]].to_string(float_format=lambda x: f"{x:.4f}"))
    seeds = [t for t in tags if t in ("S7_seed0", "A_seed1", "A_seed2") and t in rows]
    if len(seeds) > 1:
        print("\nseed prediction correlation:")
        print(pd.DataFrame(np.corrcoef([load(t) for t in seeds]), index=seeds, columns=seeds).round(3).to_string())
    print(f"\nbaseline jump_nobreak: ensemble {jumpiness(BASE, V.nobreak):.4f}")


def deep(tag):
    c = load(tag)
    s = summarize(tag)
    a = s["best_a"]
    bl = (1 - a) * BASE + a * c
    fix, brk, npair = row_pairwise(BASE, bl)
    out = {"summary": s}
    # Part E: by relative time (both sides of each pair attributed)
    out["rel_time"] = {f"t{lo + 1}-{hi + 1}" if hi < 10 ** 8 else f"t{lo + 1}+": agg(fix, brk, npair,
                       (V.rel >= lo) & (V.rel <= hi)) for lo, hi in REL_BINS_E}
    print(f"== Part E ({tag}, a={a}): pairwise vs 0.6316 by relative time ==")
    print(pd.DataFrame(out["rel_time"]).T.round(5).to_string())
    # Part F: jumpiness by segment, and correction rate by CNN jump size
    post = V.y == 1
    pre = (V.y == 0) & ~V.nobreak
    comps = {"S1": S1, "S2": S2, "CNN": c, "ens_0.6316": BASE}
    out["jumpiness"] = {k: {"no_break": jumpiness(v, V.nobreak), "pre_break": jumpiness(v, pre),
                            "post_break": jumpiness(v, post)} for k, v in comps.items()}
    print("\n== Part F: mean |p_t - p_{t-1}| ==")
    print(pd.DataFrame(out["jumpiness"]).T.round(5).to_string())
    jump = pd.Series(c).groupby(SID).diff().abs().to_numpy()
    q = np.nanquantile(jump, [0.5, 0.9, 0.99])
    edges = [0, q[0], q[1], q[2], np.inf]
    out["jump_bins"] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (jump >= lo) & (jump < hi)
        out["jump_bins"][f"[{lo:.4f},{hi:.4f})"] = agg(fix, brk, npair, m)
    print("\n== Part F: blend correction rate by CNN jump size (rows binned at 50/90/99th pct) ==")
    print(pd.DataFrame(out["jump_bins"]).T.round(5).to_string())
    # Part G: component replacement (coarse weights)
    ts = lambda x: profile(V, x)["ts_auc"]  # noqa: E731
    G = {"A: S1": (ts(S1), "-"),
         "B: S1+S2": max((ts(w * S1 + (1 - w) * S2), w) for w in (0.85, 0.9, 0.95)),
         "C: S1+CNN": max((ts(w * S1 + (1 - w) * c), w) for w in (0.8, 0.85, 0.9, 0.95)),
         "D: S1+S2+CNN": max((ts(w * S1 + v * S2 + (1 - w - v) * c), (w, v))
                             for w in (0.8, 0.85, 0.9) for v in (0.0, 0.05, 0.1) if w + v < 1)}
    out["replacement"] = {k: {"ts_auc": v[0], "weights": v[1]} for k, v in G.items()}
    print("\n== Part G: component replacement ==")
    for k, v in G.items():
        print(f"  {k:14s} {v[0]:.4f}  {v[1]}")
    save(f"deep:{tag}", out)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2:])
    else:
        deep(sys.argv[2])

"""Stage 8 pairwise gate on saved val preds (artifacts/stage8/<tag>.parquet).

Baselines:
  ens_0.6316  stage-6 S1 (xgb .2 / cat .4 / ET .4) + S2 at 0.95  -- trustworthy best
  ens_0.6333  0.85 S1 + 0.05 S2 + 0.10 recurrence-CNN seed 0    -- Stage 7.5 showed this
              CNN gain is seed-unstable; reported because the brief asks for it
Run: python -m stage8.gate <tag> [tag ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.stage65 import AGE_BINS, age_label, pairwise, profile  # noqa: E402
from scripts.stage75_eval import BASE, KEY, S1, S2, V, load as load75  # noqa: E402

CNN = load75("S7_seed0")
BASES = {"ens_0.6316": BASE, "ens_0.6333": 0.85 * S1 + 0.05 * S2 + 0.10 * CNN}
OUT = Path("results/stage8_gate.json")


def load(tag):
    p = pd.read_parquet(f"artifacts/stage8/{tag}.parquet")
    s = pd.Series(p["score"].to_numpy(), index=pd.MultiIndex.from_arrays([p["id"], p["rel_t"]])).reindex(KEY)
    assert s.notna().all(), tag
    return s.to_numpy()


def gate(tag):
    c = load(tag)
    prof = profile(V, c)
    res = {"standalone": prof["ts_auc"],
           "standalone_age": {k: v for k, v in prof.items() if k.startswith("age_")},
           "corr": {"stage6_S1": float(np.corrcoef(c, S1)[0, 1]), "recurrence_CNN": float(np.corrcoef(c, CNN)[0, 1]),
                    "S2": float(np.corrcoef(c, S2)[0, 1]),
                    **{b: float(np.corrcoef(c, v)[0, 1]) for b, v in BASES.items()}}}
    print(f"\n### {tag}: standalone {prof['ts_auc']:.4f}  corr "
          + " ".join(f"{k}={v:.3f}" for k, v in res["corr"].items()), flush=True)
    for bname, base in BASES.items():
        b_auc = profile(V, base)["ts_auc"]
        res[bname] = {"base": b_auc}
        for a in (0.05, 0.10, 0.20):
            bl = (1 - a) * base + a * c
            p = profile(V, bl)
            pw = pairwise(V, base, bl)
            ages = {age_label(lo, hi): pw[f"age_{age_label(lo, hi)}"]["corrective_eff"] for lo, hi in AGE_BINS}
            res[bname][a] = {"ts_auc": p["ts_auc"], "delta": p["ts_auc"] - b_auc, **pw["all"], "eff_by_age": ages}
            print(f"  vs {bname} ({b_auc:.4f}) a={a:.2f}: {p['ts_auc']:.4f} ({p['ts_auc'] - b_auc:+.4f})  "
                  f"fix {pw['all']['fix_rate']:.5f} break {pw['all']['break_rate']:.5f} "
                  f"net {pw['all']['net']:+.5f} eff {pw['all']['corrective_eff']:.3f}  "
                  f"eff by age {[round(v, 3) for v in ages.values()]}", flush=True)
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr[tag] = res
    OUT.write_text(json.dumps(allr, indent=2, default=float))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        gate(t)

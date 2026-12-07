"""Stage 7.5 Part E: causal relative-time-gated CNN blend weight, with 5-fold
series-level stability. alpha(t) depends only on the online step t (known at
inference) -- never on tau / break age.
  python scripts/stage75_gated.py <candidate tag | avg:...>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.stage75_eval import BASE, SID, V, load, save  # noqa: E402
from scripts.stage65 import profile  # noqa: E402


class Sub:
    """View of Val restricted to a set of series (for per-fold TS-AUC)."""
    def __init__(self, m):
        self.y, self.rel, self.age, self.nobreak = V.y, V.rel, V.age, V.nobreak
        self.groups = [g[m[g]] for g in V.groups]
        self.groups = [g for g in self.groups if 0 < self.y[g].sum() < len(g)]


def main(tag):
    c = load(tag)
    t = V.rel
    schemes = {
        "global_a0.10": np.full(len(t), 0.10),
        "off_t<=16_else_0.10": np.where(t < 16, 0.0, 0.10),
        "off_t<=16_0.10_to256_then_0.05": np.where(t < 16, 0.0, np.where(t < 256, 0.10, 0.05)),
    }
    ids = np.unique(SID)
    fold = {s: i % 5 for i, s in enumerate(np.random.default_rng(0).permutation(ids))}
    f_of = np.array([fold[s] for s in SID])
    res = {}
    for name, a in schemes.items():
        bl = (1 - a) * BASE + a * c
        full = profile(V, bl)["ts_auc"] - profile(V, BASE)["ts_auc"]
        per = []
        for k in range(5):
            sv = Sub(f_of == k)
            per.append(profile(sv, bl)["ts_auc"] - profile(sv, BASE)["ts_auc"])
        res[name] = {"delta_full": full, "delta_folds": per, "folds_positive": int(sum(d > 0 for d in per))}
        print(f"{name:34s} full {full:+.4f}  folds {[f'{d:+.4f}' for d in per]}", flush=True)
    g, s = res["off_t<=16_else_0.10"], res["global_a0.10"]
    wins = sum(a > b for a, b in zip(g["delta_folds"], s["delta_folds"]))
    print(f"gated beats global in {wins}/5 folds", flush=True)
    save(f"gated:{tag}", res)


if __name__ == "__main__":
    main(sys.argv[1])

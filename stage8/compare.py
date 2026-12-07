"""Stage 8.1 comparison: the objective is the POST-FINE-TUNING ensemble gain,
not synthetic or zero-shot AUC. For each group of fine-tuned models, average
their val predictions and blend at a=0.10 into the 0.6316 ensemble.

Run: python -m stage8.compare
     (groups are discovered from artifacts/stage8/ft_*.parquet by prefix)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.stage65 import AGE_BINS, age_label, pairwise, profile  # noqa: E402
from scripts.stage75_eval import BASE, SID, V  # noqa: E402
from scripts.stage75_gated import Sub  # noqa: E402
from stage8.gate import load  # noqa: E402

A = 0.10
OUT = Path("results/stage81_compare.json")
IDS = np.unique(SID)
FOLD = {s: i % 5 for i, s in enumerate(np.random.default_rng(0).permutation(IDS))}
F = np.array([FOLD[s] for s in SID])
B_AUC = profile(V, BASE)["ts_auc"]
SUBS = [Sub(F == k) for k in range(5)]
B_FOLD = [profile(sv, BASE)["ts_auc"] for sv in SUBS]


def score(c):
    bl = (1 - A) * BASE + A * c
    pw = pairwise(V, BASE, bl)
    folds = [profile(sv, bl)["ts_auc"] - b for sv, b in zip(SUBS, B_FOLD)]
    ages = {age_label(lo, hi): pw[f"age_{age_label(lo, hi)}"]["corrective_eff"] for lo, hi in AGE_BINS}
    return {"delta": profile(V, bl)["ts_auc"] - B_AUC, "eff": pw["all"]["corrective_eff"],
            "folds": folds, "folds_pos": int(sum(d > 0 for d in folds)), "eff_by_age": ages,
            "standalone": profile(V, c)["ts_auc"]}


def main():
    tags = sorted(p.stem for p in Path("artifacts/stage8").glob("ft_*.parquet"))
    groups = {}
    for t in tags:
        g = re.sub(r"_seed\d+$", "", t)
        if g in ("ft_scratch",):
            continue
        groups.setdefault(g, []).append(t)
    # like-for-like reference for 2-seed ablation groups: the full generator with seeds 0,1 only
    if "ft_pretrained" in groups:
        groups["ft_pretrained[seeds0,1]"] = [t for t in groups["ft_pretrained"]
                                             if t in ("ft_pretrained", "ft_pretrained_seed1")]
    res = {}
    for g, ts in sorted(groups.items()):
        preds = [load(t) for t in ts]
        singles = {t: score(p)["delta"] for t, p in zip(ts, preds)}
        avg = score(np.mean(preds, axis=0))
        res[g] = {"members": ts, "single_deltas": singles, "avg": avg}
        print(f"{g:32s} n={len(ts)}  avg-blend {avg['delta']:+.4f} eff {avg['eff']:.3f} folds+ {avg['folds_pos']}/5  "
              f"singles {[f'{d:+.4f}' for d in singles.values()]}", flush=True)
    OUT.write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()

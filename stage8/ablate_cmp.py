"""Compare a Stage-8.1 variant's 2-seed FT average against the full generator's
(seeds 0,1) on post-fine-tuning blend gain into 0.6316 (a=0.10).
Run: python -m stage8.ablate_cmp <variant-group> [...]   e.g. ft_pre_no_armaq"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stage8.compare import score  # noqa: E402
from stage8.gate import load  # noqa: E402


def row(name, ks):
    P = [load(k) for k in ks]
    singles = [score(p)["delta"] for p in P]
    r = score(np.mean(P, 0))
    print(f"{name:34s} avg {r['delta']:+.4f} eff {r['eff']:.3f} folds+ {r['folds_pos']}/5  "
          f"singles {[f'{d:+.4f}' for d in singles]}  eff_by_age {[round(v, 3) for v in r['eff_by_age'].values()]}",
          flush=True)


def members(g):
    """g plus every g_seedN with saved val preds (all available seeds)."""
    extra = sorted(p.stem for p in Path("artifacts/stage8").glob(f"{g}_seed*.parquet")
                   if p.stem[len(g) + 5:].isdigit())
    return [g] + extra


if __name__ == "__main__":
    row("REFERENCE full [seeds 0,1]", ["ft_pretrained", "ft_pretrained_seed1"])
    for g in sys.argv[1:]:
        ks = members(g)
        row(f"{g} [{len(ks)} seeds]", ks)

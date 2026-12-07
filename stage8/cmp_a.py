"""Compare FT groups (2-seed avg, seeds 0,1) at several blend weights.
Run: python -m stage8.cmp_a <group> [...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stage8.compare as C  # noqa: E402
from stage8.gate import load  # noqa: E402

for g in ["ft_pre_no_hardneg"] + sys.argv[1:]:
    P = [load(g), load(f"{g}_seed1")]
    out = []
    for a in (0.10, 0.25):
        C.A = a
        r = C.score(np.mean(P, 0))
        out.append(f"a={a:.2f} {r['delta']:+.4f} eff {r['eff']:.3f} folds+ {r['folds_pos']}/5")
    C.A = 0.10
    print(f"{g:36s} " + " | ".join(out) + f" | singles@0.10 {[round(C.score(p)['delta'], 4) for p in P]}", flush=True)

"""Stage 8 CPU streaming benchmark: single series, one new point at a time,
single thread. History tokens computed once per series; per step the 158-point
query window (raw / PIT / log-scale / flag) is assembled and the TCN + 2
cross-attention blocks run. Run: python -m stage8.bench [ckpt-tag]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stage8.model import CACHE, HWIN, LTOT, NH_TOK, RefLR, ckpt_path  # noqa: E402


def main(tag="ft_pre_no_hardneg", n_steps=1000):
    torch.set_num_threads(1)
    z = np.load(CACHE / "series.npz")
    meta, fl = z["meta"], z["fl"]
    i = int(np.argmax(meta[:, 2]))  # longest online segment
    nh, no, order = int(meta[i, 1]), int(meta[i, 2]), int(meta[i, 3])
    med, mad, ls_mu = fl[i, 3], fl[i, 4], fl[i, 5]
    x, var, pit = z["x"][i].astype(np.float64), z["var"][i].astype(np.float64), z["pit"][i]
    views = np.stack([(x - med) / mad, pit, 0.5 * np.log(np.maximum(var, 1e-8)) - ls_mu], 0).astype(np.float32)
    model = RefLR().eval()
    model.load_state_dict(torch.load(ckpt_path(tag), map_location="cpu", weights_only=True))
    t0 = time.perf_counter()
    lo, hi = order + HWIN + 8, nh - 1
    ends = np.round(lo + np.linspace(0, 1, NH_TOK) * (hi - lo)).astype(int)
    hw = np.stack([np.concatenate([views[:, e - HWIN + 1: e + 1], np.zeros((1, HWIN), np.float32)]) for e in ends])
    with torch.inference_mode():
        H = model.encode_h(torch.from_numpy(hw)[None])
    t_hist = time.perf_counter() - t0
    lat = []
    with torch.inference_mode():
        for t in range(min(n_steps, no)):
            s = time.perf_counter()
            e = nh + t
            pos = np.arange(e - LTOT + 1, e + 1)
            q = np.concatenate([views[:, pos], (pos >= nh)[None].astype(np.float32)])
            n = torch.tensor([t + 1])
            model(H, torch.from_numpy(q)[None], n)
            lat.append(time.perf_counter() - s)
    lat = np.array(lat[20:]) * 1e3
    out = {"history_tokens_once_ms": t_hist * 1e3, "per_point_median_ms": float(np.median(lat)),
           "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)),
           "est_hours_5M_points_1model": float(np.median(lat)) * 5e6 / 1e3 / 3600}
    print(json.dumps(out, indent=2), flush=True)
    Path("results/stage8_cpu_bench.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:2])

"""Equivalence check for the full S1 feature block (expanding_rescale
preprocessing + all 27 S1 features) against the frozen oracle's golden
traces. Drives model/expanding_rescale_state.py + model/s1_features_state.py
one point at a time."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.expanding_rescale_state import ExpandingRescaleState  # noqa: E402
from model.s1_features_state import S1FeaturesState, historical_stats  # noqa: E402
from s1.features import FAMILIES  # noqa: E402
from scripts.streaming_equivalence import load_golden, run_check  # noqa: E402

DATA = "Data"
S1_COLS = [c for fam in FAMILIES.values() for c in fam]


def make_streaming_fn(X):
    def streaming_fn(sid):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]

        rescale_state = ExpandingRescaleState(hist)
        hs = historical_stats(rescale_state.hist_rescaled)
        feat_state = S1FeaturesState(hs)

        rows = []
        for t, x in zip(online_rows.index.values, online_rows.values):
            x_r = rescale_state.update(x)
            feats = feat_state.update(x_r)
            rows.append({"time": t, **feats})
        return pd.DataFrame(rows).set_index("time")
    return streaming_fn


def main():
    golden = load_golden()
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    streaming_fn = make_streaming_fn(X)
    # dep_acf*_drift and resid_cusum carry a traced, bounded ~1e-8 noise
    # floor from np.corrcoef's summation-order sensitivity (both in the
    # rolling ACF itself and in the historical acf1 reference phi derives
    # from); dist_*disp_* carry a similar ~1e-7 floor from np.quantile vs
    # pandas' rolling-quantile implementation differing slightly in
    # interpolation/sort algorithm. Both confirmed genuine numerical noise
    # (isolated points, tiny bounded magnitude, no large jumps), not a
    # logic bug. Every other column uses the strict default.
    acf_cols = [c for c in S1_COLS if c.startswith("dep_acf")]
    dist_cols = [c for c in S1_COLS if c.startswith("dist_")]
    tolerances = {c: (2e-7, 1e-6) for c in acf_cols + dist_cols}
    tolerances["resid_cusum"] = (1e-7, 1e-6)
    run_check(streaming_fn, S1_COLS, golden=golden, tolerances=tolerances)


if __name__ == "__main__":
    main()

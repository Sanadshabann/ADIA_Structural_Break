"""First equivalence check in the streaming port (per the staged plan):
drives model/bocpd_rel.py's incremental BocpdRelState one point at a time
for each golden series and compares bocpd_score/rel_t/log_rel_t against
the frozen oracle's golden traces, column by column.

This is the cheapest possible first check (BOCPD was already streaming-
native) -- its purpose is as much to validate the harness itself works
correctly as to validate BOCPD specifically, before trusting it on the
harder components.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.bocpd_rel import BocpdRelState  # noqa: E402
from scripts.streaming_equivalence import load_golden, run_check  # noqa: E402

DATA = "Data"


def make_streaming_fn(X):
    def streaming_fn(sid):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online_rows = s.loc[s.period == 2, "value"]
        state = BocpdRelState(hist)
        rows = []
        for t, x in zip(online_rows.index.values, online_rows.values):
            rows.append({"time": t, **state.update(float(x))})
        return pd.DataFrame(rows).set_index("time")
    return streaming_fn


def main():
    golden = load_golden()
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    streaming_fn = make_streaming_fn(X)
    run_check(streaming_fn, ["bocpd_score", "rel_t", "log_rel_t"], golden=golden)


if __name__ == "__main__":
    main()

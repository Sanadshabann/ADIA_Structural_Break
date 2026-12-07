"""Check: is BOCPD's hazard_lambda=100 well-matched to the actual distribution
of break onset times / online-segment lengths, or is it causing prior-driven
drift on long series (Finding 3 in docs/prediction_analysis.md)?"""
import pandas as pd
import numpy as np

DATA = "Data"


def main():
    y = pd.read_parquet(f"{DATA}/y_train.parquet")
    y = y.reset_index()
    y["rel_t"] = y["time"] - y.groupby("id")["time"].transform("min")

    seg_len = y.groupby("id")["rel_t"].max() + 1
    print("online segment length distribution:")
    print(seg_len.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))

    breaks = y[y["target"] == 1]
    onset = breaks.groupby("id")["rel_t"].min()
    print(f"\n{len(onset)}/{seg_len.shape[0]} series ever break")
    print("\nbreak onset time (relative step) distribution, among series that break:")
    print(onset.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))

    for lam in [100, 500, 1000, 5000, 10000]:
        haz = 1.0 / lam
        p700 = (1 - haz) ** 700
        p_at_median_len = (1 - haz) ** int(seg_len.median())
        print(f"hazard_lambda={lam:6d}: prior-only P(still original run) at t=700: {p700:.4f}, "
              f"at median seg len ({int(seg_len.median())}): {p_at_median_len:.4f}")


if __name__ == "__main__":
    main()

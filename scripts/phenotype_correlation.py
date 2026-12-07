"""Correlates per-series ranking error (scripts/error_diagnostics.py)
against the historical phenotype table (scripts/historical_phenotype.py)
-- does any purely-historical descriptor predict which series the model
fails on? If yes, that's direct evidence for historical-context routing
(per external review's idea #7); if no, that's a week saved."""
import pandas as pd

def main():
    err = pd.read_parquet("artifacts/s1_per_series_rank_error.parquet")
    phen = pd.read_parquet("artifacts/historical_phenotype_val2000.parquet")

    df = err.join(phen, how="inner")
    print(f"{len(df)} series")

    corr = df.corr()["mean_rank_error"].drop("mean_rank_error").sort_values(key=abs, ascending=False)
    print("\ncorrelation of historical descriptors with mean_rank_error:")
    print(corr)

    # also break down by whether the series ever breaks (label imbalance
    # within "ranking error" isn't meaningful for no-break series, since
    # every point there is a negative -- their rank_error reflects how
    # often *other series'* positives beat them, i.e. false-alarm risk)
    y_index = pd.read_parquet("Data/y_train_index.parquet")
    df = df.join(y_index[["tau_index"]], how="left")
    df["ever_breaks"] = df["tau_index"] != -1

    print("\nmean_rank_error by break status:")
    print(df.groupby("ever_breaks")["mean_rank_error"].describe())

    print("\ncorrelation split by break status:")
    for breaks, grp in df.groupby("ever_breaks"):
        c = grp.corr(numeric_only=True)["mean_rank_error"].drop(
            ["mean_rank_error", "tau_index"], errors="ignore"
        ).sort_values(key=abs, ascending=False)
        print(f"\n  ever_breaks={breaks} (n={len(grp)}):")
        print(c.head(8).to_string())


if __name__ == "__main__":
    main()

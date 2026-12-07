"""Builds the SAME history-only feature representations already used in
Stage 3 (`scripts/historical_phenotype.py::series_phenotype` +
`historical_prior/representations.py::build_all_representations`) for
the 100 competition test-reduced series (Data/X_test.reduced.parquet),
so they're directly comparable to the existing train-domain artifacts
(artifacts/historical_phenotype_full.parquet,
artifacts/historical_prior_representations.parquet). Uses ONLY period==1
(historical) values -- no online/period==2 observations, no test labels.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.historical_phenotype import series_phenotype  # noqa: E402
from historical_prior.representations import build_all_representations  # noqa: E402
from pseudo_null.safety_checks import check_feature_matrix  # noqa: E402

DATA = "Data"


def main():
    X_test = pd.read_parquet(f"{DATA}/X_test.reduced.parquet")
    ids = X_test.index.get_level_values("id").unique()
    print(f"{len(ids)} test-reduced series")

    phen_rows, extra_rows = {}, {}
    for sid in ids:
        s = X_test.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        phen_rows[sid] = series_phenotype(hist)
        extra_rows[sid] = build_all_representations(hist)

    phen_df = pd.DataFrame(phen_rows).T
    extra_df = pd.DataFrame(extra_rows).T
    phen_df.index.name = extra_df.index.name = "id"

    check_feature_matrix(phen_df, name="test_phenotype")
    check_feature_matrix(extra_df, name="test_extra_representations")

    phen_df.to_parquet("artifacts/test_reduced_phenotype.parquet")
    extra_df.to_parquet("artifacts/test_reduced_representations.parquet")
    print(f"saved -> artifacts/test_reduced_phenotype.parquet, artifacts/test_reduced_representations.parquet")


if __name__ == "__main__":
    main()

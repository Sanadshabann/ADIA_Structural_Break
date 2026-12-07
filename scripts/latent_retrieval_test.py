"""Fast empirical kill-switch for the latent-DGP retrieval moonshot:
embed historical dynamics (reusing the already-built phenotype table),
find K nearest TRAIN-fold neighbors for each VAL-fold query series, and
test whether neighbors' known detector performance predicts the query's
own performance -- a non-parametric reformulation of the exact premise
already tested with a flexible parametric model in
scripts/routing_headroom.py (which found none). If KNN also finds
nothing, the retrieval idea is dead on this embedding."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0
K_NEIGHBORS = (5, 10, 20, 40, 80, 160, 320, 640, 1280)
PHENOTYPE_COLS = [
    "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
    "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
    "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
]


def per_series_rank_error(vp, score_col):
    d = vp[[score_col, "target"]].rename(columns={score_col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d.groupby("id")["rank_error"].mean()


def main(embedding: str = "phenotype"):
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")

    if embedding == "phenotype":
        phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
        embed_cols = PHENOTYPE_COLS
        embed_df = phen[embed_cols]
    elif embedding == "synth":
        emb = pd.read_parquet("artifacts/synth_embeddings.parquet")
        embed_cols = list(emb.columns)
        embed_df = emb
    elif embedding == "both":
        phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
        emb = pd.read_parquet("artifacts/synth_embeddings.parquet")
        embed_df = phen[PHENOTYPE_COLS].join(emb, how="inner")
        embed_cols = list(embed_df.columns)
    else:
        raise ValueError(embedding)
    print(f"embedding = {embedding}  ({len(embed_cols)} dims)")

    err_s1 = per_series_rank_error(base, "s1_score").rename("err_s1")
    err_s2 = per_series_rank_error(base, "s2_score").rename("err_s2")
    df = pd.concat([err_s1, err_s2], axis=1).join(embed_df, how="inner")
    df["delta"] = df["err_s1"] - df["err_s2"]
    df["s1_beats_s2"] = (df["err_s1"] < df["err_s2"]).astype(int)
    print(f"{len(df)} series")

    all_ids = df.index.values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df.loc[train_ids, embed_cols].fillna(0.0))
    X_val = scaler.transform(df.loc[val_ids, embed_cols].fillna(0.0))

    nn = NearestNeighbors(n_neighbors=max(K_NEIGHBORS)).fit(X_train)
    _, neighbor_idx = nn.kneighbors(X_val)

    train_delta = df.loc[train_ids, "delta"].values
    train_s1_wins = df.loc[train_ids, "s1_beats_s2"].values
    val_delta = df.loc[val_ids, "delta"].values
    val_s1_wins = df.loc[val_ids, "s1_beats_s2"].values

    print("\nKNN retrieval (predict delta = err_s1 - err_s2, and 1[s1 beats s2], from K nearest phenotype neighbors):")
    for k in K_NEIGHBORS:
        pred_delta = train_delta[neighbor_idx[:, :k]].mean(axis=1)
        r2 = 1 - np.sum((val_delta - pred_delta) ** 2) / np.sum((val_delta - val_delta.mean()) ** 2)
        corr = np.corrcoef(val_delta, pred_delta)[0, 1]

        pred_proba = train_s1_wins[neighbor_idx[:, :k]].mean(axis=1)
        auc = roc_auc_score(val_s1_wins, pred_proba)
        print(f"  k={k:3d}  R^2={r2:+.4f}  corr={corr:+.4f}  AUC(s1_beats_s2)={auc:.4f}  (chance=0.500)")

    print("\n(for reference, scripts/routing_headroom.py's flexible parametric model found "
          "R^2=-0.0040, AUC=0.5322 on this same premise)")


if __name__ == "__main__":
    embedding = sys.argv[1] if len(sys.argv) > 1 else "phenotype"
    main(embedding)

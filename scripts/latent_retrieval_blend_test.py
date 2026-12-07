"""Step 3 for the latent-DGP retrieval moonshot: does the real-but-weak
KNN signal (scripts/latent_retrieval_test.py: R^2~0.07, AUC~0.59 for
predicting who-wins at k=40) convert into actual incremental TS-AUC via
a per-series adaptive alpha blend, or does it die the same way the
phenotype correlation died when tested as a real feature/router? Builds
alpha_i = clip(base_alpha - c * (delta_pred_i - mean(delta_pred)), 0, 1)
from KNN-predicted delta, for a small grid of c, evaluated against the
best FIXED global alpha on the identical held-out val fold."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.error_diagnostics import ranking_errors  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
K_BEST = 40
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


def main(embedding: str = "phenotype", k_best: int = K_BEST):
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")

    if embedding == "phenotype":
        phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
        embed_df, embed_cols = phen[PHENOTYPE_COLS], PHENOTYPE_COLS
    elif embedding == "synth":
        emb = pd.read_parquet("artifacts/synth_embeddings.parquet")
        embed_df, embed_cols = emb, list(emb.columns)
    elif embedding == "both":
        phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
        emb = pd.read_parquet("artifacts/synth_embeddings.parquet")
        embed_df = phen[PHENOTYPE_COLS].join(emb, how="inner")
        embed_cols = list(embed_df.columns)
    else:
        raise ValueError(embedding)
    print(f"embedding = {embedding}  ({len(embed_cols)} dims)  k={k_best}")

    err_s1 = per_series_rank_error(base, "s1_score").rename("err_s1")
    err_s2 = per_series_rank_error(base, "s2_score").rename("err_s2")
    delta_df = pd.concat([err_s1, err_s2], axis=1).join(embed_df, how="inner")
    delta_df["delta"] = delta_df["err_s1"] - delta_df["err_s2"]

    all_ids = delta_df.index.values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(delta_df.loc[train_ids, embed_cols].fillna(0.0))
    X_val = scaler.transform(delta_df.loc[val_ids, embed_cols].fillna(0.0))
    nn = NearestNeighbors(n_neighbors=k_best).fit(X_train)
    _, neighbor_idx = nn.kneighbors(X_val)
    train_delta = delta_df.loc[train_ids, "delta"].values
    delta_pred = train_delta[neighbor_idx].mean(axis=1)
    delta_pred_centered = delta_pred - delta_pred.mean()

    val_base = base.loc[base.index.get_level_values("id").isin(val_ids)].copy()

    print("=== fixed global alpha (reference) ===")
    best_fixed = (None, -1.0)
    for alpha in np.arange(0.0, 1.01, 0.1):
        val_base["score"] = alpha * val_base["s1_score"] + (1 - alpha) * val_base["s2_score"]
        auc = ts_auc(val_base[["score", "target"]], "score")
        if auc > best_fixed[1]:
            best_fixed = (alpha, auc)
    print(f"  best fixed alpha={best_fixed[0]:.1f}  TS-AUC={best_fixed[1]:.4f}")

    print("\n=== per-series adaptive alpha from KNN-predicted delta ===")
    alpha_map = pd.Series(delta_pred_centered, index=val_ids)
    val_base["delta_pred_c"] = val_base.index.get_level_values("id").map(alpha_map)
    for c in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        alpha_i = np.clip(best_fixed[0] - c * val_base["delta_pred_c"].values, 0.0, 1.0)
        val_base["score"] = alpha_i * val_base["s1_score"] + (1 - alpha_i) * val_base["s2_score"]
        auc = ts_auc(val_base[["score", "target"]], "score")
        print(f"  c={c:4.1f}  mean_alpha={alpha_i.mean():.3f}  std_alpha={alpha_i.std():.3f}  TS-AUC={auc:.4f}")


if __name__ == "__main__":
    embedding = sys.argv[1] if len(sys.argv) > 1 else "phenotype"
    k_best = int(sys.argv[2]) if len(sys.argv) > 2 else K_BEST
    main(embedding, k_best)

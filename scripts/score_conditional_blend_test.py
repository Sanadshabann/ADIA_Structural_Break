"""Does S1's relative advantage over S2 (observed to grow strongly with
true break age -- not causally usable, since age requires knowing tau)
show up as a usable, causal signal via the model's OWN current blend
confidence as a proxy? Fits a per-score-decile alpha adjustment on the
TRAIN fold, evaluates real TS-AUC on the held-out VAL fold -- same
discipline as the retrieval-blend test, now conditioning on a directly
causal quantity (current score) instead of retrieved neighbors."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.error_diagnostics import ranking_errors  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402

SEED = 0
N_BINS = 10
BASE_ALPHA = 0.6


def per_row_rank_error(base, col):
    d = base[[col, "target"]].rename(columns={col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d


def main():
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet").copy()
    base["blend"] = BASE_ALPHA * base["s1_score"] + (1 - BASE_ALPHA) * base["s2_score"]

    all_ids = base.index.get_level_values("id").unique().values
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(all_ids, groups=all_ids)
    )
    train_ids, val_ids = all_ids[train_idx], all_ids[val_idx]

    train_mask = base.index.get_level_values("id").isin(train_ids)
    val_mask = base.index.get_level_values("id").isin(val_ids)

    e1 = per_row_rank_error(base.loc[train_mask], "s1_score")["rank_error"]
    e2 = per_row_rank_error(base.loc[train_mask], "s2_score")["rank_error"]
    train_df = pd.DataFrame({"err_s1": e1, "err_s2": e2, "blend": base.loc[train_mask, "blend"]})

    bin_edges = np.quantile(train_df["blend"], np.linspace(0, 1, N_BINS + 1))
    bin_edges[0], bin_edges[-1] = -np.inf, np.inf
    train_df["bin"] = pd.cut(train_df["blend"], bin_edges)
    bin_delta = train_df.groupby("bin", observed=True).apply(lambda x: x["err_s1"].mean() - x["err_s2"].mean())
    print("per-bin delta (train fold):")
    print(bin_delta)

    val_df = base.loc[val_mask].copy()
    val_df["bin"] = pd.cut(val_df["blend"], bin_edges)
    val_df["delta_pred"] = val_df["bin"].map(bin_delta).astype(float)

    print("\n=== fixed alpha (reference) ===")
    best_fixed = (None, -1.0)
    for alpha in np.arange(0.0, 1.01, 0.1):
        val_df["score"] = alpha * val_df["s1_score"] + (1 - alpha) * val_df["s2_score"]
        auc = ts_auc(val_df[["score", "target"]], "score")
        if auc > best_fixed[1]:
            best_fixed = (alpha, auc)
    print(f"  best fixed alpha={best_fixed[0]:.1f}  TS-AUC={best_fixed[1]:.4f}")

    print("\n=== score-conditional alpha ===")
    for c in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        alpha_i = np.clip(best_fixed[0] - c * val_df["delta_pred"].values, 0.0, 1.0)
        val_df["score"] = alpha_i * val_df["s1_score"] + (1 - alpha_i) * val_df["s2_score"]
        auc = ts_auc(val_df[["score", "target"]], "score")
        print(f"  c={c:5.1f}  mean_alpha={alpha_i.mean():.3f}  std_alpha={alpha_i.std():.3f}  TS-AUC={auc:.4f}")


if __name__ == "__main__":
    main()

"""Diagnostic suite for the meta-GRU (per external review's 8-point
list): TS-AUC by rel_t, ranking error by break age, pre/post/no-break
score levels, false-alarm suppression, sustained-break responsiveness,
correlation with S1/S2, and catastrophic-failure rescue overlap.

Run: python -m meta_gru.diagnostics
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meta_gru.dataset import MetaGRUDataset, collate  # noqa: E402
from meta_gru.model import MetaGRU  # noqa: E402
from meta_gru.features import FEATURE_NAMES  # noqa: E402
from meta_gru.train import predict  # noqa: E402
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def late_window_by_bin(df, n_bins=6):
    d = df.reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    max_t = d.groupby("id")["rel_t"].transform("max").clip(lower=1)
    d["frac"] = d["rel_t"] / max_t
    d["bin"] = pd.cut(d["frac"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    from sklearn.metrics import roc_auc_score
    rows = []
    for b, grp in d.groupby("bin", observed=True):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        rows.append((str(b), len(grp), roc_auc_score(y, grp["score"].values)))
    return pd.DataFrame(rows, columns=["frac_bin", "n", "auc"])


def main():
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    split = np.load("meta_gru/artifacts/split_ids.npz")
    meta_val_ids = split["meta_val_ids"]
    with open("meta_gru/artifacts/best_config.txt") as f:
        best_hidden = int(f.read().strip())

    model = MetaGRU(input_dim=len(FEATURE_NAMES), hidden_dim=best_hidden).to(DEVICE)
    model.load_state_dict(torch.load(f"meta_gru/artifacts/model_h{best_hidden}.pt", map_location=DEVICE, weights_only=True))
    model.eval()

    val_ds = MetaGRUDataset(meta_val_ids, base)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate)
    meta_pred = predict(model, val_loader)

    val_base = base.loc[base.index.get_level_values("id").isin(meta_val_ids)]
    df = meta_pred.join(val_base[["s1_score", "s2_score", "target"]], how="inner")
    best_alpha, best_blend_auc = None, -1.0
    for alpha in np.arange(0.0, 1.01, 0.1):
        blend = alpha * df["s1_score"] + (1 - alpha) * df["s2_score"]
        auc = ts_auc(pd.DataFrame({"score": blend, "target": df["target"]}), "score")
        if auc > best_blend_auc:
            best_alpha, best_blend_auc = alpha, auc
    df["blend_score"] = best_alpha * df["s1_score"] + (1 - best_alpha) * df["s2_score"]

    print("=== 1. overall TS-AUC ===")
    for name, col in [("S1", "s1_score"), ("S2", "s2_score"),
                       (f"fixed blend (best alpha={best_alpha:.1f})", "blend_score"),
                       ("meta-GRU", "score")]:
        auc = ts_auc(df.rename(columns={col: "_s"})[["_s", "target"]].rename(columns={"_s": "score"}), "score")
        print(f"  {name:35s} TS-AUC={auc:.4f}")

    print("\n=== 2. TS-AUC by relative-time bin (fraction of series length) ===")
    for name, col in [("blend", "blend_score"), ("meta-GRU", "score")]:
        b = late_window_by_bin(df[[col, "target"]].rename(columns={col: "score"}))
        print(f"  -- {name} --")
        print(b.to_string(index=False))

    print("\n=== 3. ranking error by break age ===")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    for name, col in [("blend", "blend_score"), ("meta-GRU", "score")]:
        d = df[[col, "target"]].rename(columns={col: "score"}).reset_index()
        d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
        d = d.set_index(["id", "time"])
        d["rank_error"] = ranking_errors(d, "score")
        d = d.reset_index().merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
        broke = d[d["tau_index"] != -1].copy()
        broke["break_age"] = broke["rel_t"] - broke["tau_index"]
        bins = [-1, 0, 5, 10, 20, 40, 80, 160, 100000]
        labels = ["0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", "160+"]
        broke["age_bin"] = pd.cut(broke["break_age"], bins=bins, labels=labels)
        print(f"  -- {name} --")
        for age_bin, grp in broke[broke["break_age"] >= 0].groupby("age_bin", observed=True):
            if len(grp) < 10:
                continue
            print(f"    age={age_bin:>8s}  n={len(grp):5d}  mean_rank_error={grp['rank_error'].mean():.4f}")

    print("\n=== 4. mean score: pre-break / post-break / no-break series ===")
    d = df.reset_index().merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    no_break = d[d["tau_index"] == -1]
    pre = d[(d["tau_index"] != -1) & (d["rel_t"] < d["tau_index"])]
    post = d[(d["tau_index"] != -1) & (d["rel_t"] >= d["tau_index"])]
    for name, col in [("S1", "s1_score"), ("S2", "s2_score"), ("blend", "blend_score"), ("meta-GRU", "score")]:
        print(f"  {name:10s}  no_break={no_break[col].mean():.4f}  pre_break={pre[col].mean():.4f}  "
              f"post_break={post[col].mean():.4f}")

    print("\n=== 5. false-alarm suppression: series with an isolated pre-break S1 spike (>0.4) ===")
    spike_ids = pre[pre["s1_score"] > 0.4]["id"].unique()
    spike_ids = np.intersect1d(spike_ids, no_break["id"].unique())  # no-break series with a false S1 spike
    if len(spike_ids) > 0:
        spike_rows = d[d["id"].isin(spike_ids)]
        print(f"  {len(spike_ids)} no-break series with an S1 false-alarm spike (>0.4)")
        print(f"  mean S1 score on these series:       {spike_rows['s1_score'].mean():.4f}")
        print(f"  mean meta-GRU score on these series:  {spike_rows['score'].mean():.4f}")
    else:
        print("  no qualifying series found in this val split")

    print("\n=== 6. sustained-break responsiveness: mean score by age bin for clear breaks ===")
    d2 = df.reset_index().merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
    d2["rel_t"] = d2["time"] - d2.groupby("id")["time"].transform("min")
    post2 = d2[(d2["tau_index"] != -1) & (d2["rel_t"] >= d2["tau_index"])].copy()
    post2["age"] = post2["rel_t"] - post2["tau_index"]
    for name, col in [("S1", "s1_score"), ("meta-GRU", "score")]:
        means = post2[post2["age"].between(0, 60)].groupby(
            pd.cut(post2["age"], bins=[0, 5, 15, 30, 60])
        )[col].mean()
        print(f"  {name}: {means.round(4).to_dict()}")

    print("\n=== 7. correlation of meta-GRU with S1, S2, blend ===")
    print(f"  corr(meta, S1)    = {df['score'].corr(df['s1_score']):.4f}")
    print(f"  corr(meta, S2)    = {df['score'].corr(df['s2_score']):.4f}")
    print(f"  corr(meta, blend) = {df['score'].corr(df['blend_score']):.4f}")

    print("\n=== 8. catastrophic-failure rescue: series where BOTH S1 and S2 have high per-series rank error ===")
    def per_series_err(col):
        dd = df[[col, "target"]].rename(columns={col: "score"}).reset_index()
        dd["rel_t"] = dd["time"] - dd.groupby("id")["time"].transform("min")
        dd = dd.set_index(["id", "time"])
        dd["rank_error"] = ranking_errors(dd, "score")
        return dd.groupby("id")["rank_error"].mean()

    err_s1 = per_series_err("s1_score")
    err_s2 = per_series_err("s2_score")
    err_meta = per_series_err("score")
    both_bad = (err_s1 > 0.7) & (err_s2 > 0.7)
    n_both_bad = int(both_bad.sum())
    print(f"  {n_both_bad} series where both S1 and S2 have rank_error>0.7")
    if n_both_bad > 0:
        rescued = (err_meta[both_bad] < 0.5).sum()
        print(f"  mean rank_error on these: S1={err_s1[both_bad].mean():.4f}  S2={err_s2[both_bad].mean():.4f}  "
              f"meta-GRU={err_meta[both_bad].mean():.4f}")
        print(f"  meta-GRU rescues (rank_error<0.5) {rescued}/{n_both_bad} of them")


if __name__ == "__main__":
    main()

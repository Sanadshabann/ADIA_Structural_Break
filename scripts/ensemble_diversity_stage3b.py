"""Follow-up to stage3: the original ensemble-search pool (xgb, CatBoost-
deep, ET, RF) didn't include the random-subspace models, which turned
out to have the strongest diversity profile of everything tested
(dependence_acf: rank_err_corr=0.409, 27/100 catastrophic rescues --
far above any tree-hyperparameter variant). Reuses all saved predictions
from stage3, no retraining."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

SEED = 0


def rank_error_series(score, target):
    d = pd.DataFrame({"score": score, "target": target}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    return ranking_errors(d, "score")


def main():
    preds = pd.read_parquet("artifacts/ensemble_diversity_stage3_val_preds.parquet")
    target = preds["target"]
    print(f"available columns: {list(preds.columns)}")

    pool = {
        "xgb": preds["xgb"], "CatBoost-deep": preds["CatBoost-deep"], "ET": preds["ExtraTrees"],
        "RF": preds["RandomForest"], "dep_acf": preds["subspace-dependence_acf"],
        "dist_tail_loc": preds["subspace-distribution_tail_location"],
        "raw_stat": preds["subspace-raw_statistical"],
    }

    print("\n=== greedy forward selection (add whichever candidate improves the blend most, coarse weights) ===")
    current = pool["xgb"].copy()
    current_weight_sum = 1.0
    selected = ["xgb"]
    remaining = [k for k in pool if k != "xgb"]
    best_auc_so_far = ts_auc(pd.DataFrame({"score": current, "target": target}), "score")
    print(f"start (xgb alone): {best_auc_so_far:.4f}")

    while remaining:
        best_add, best_add_w, best_add_auc = None, None, best_auc_so_far
        for cand in remaining:
            for w in np.arange(0.1, 0.71, 0.1):
                blend = (1 - w) * current + w * pool[cand]
                auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
                if auc > best_add_auc:
                    best_add, best_add_w, best_add_auc = cand, w, auc
        if best_add is None or best_add_auc - best_auc_so_far < 0.0002:
            print(f"  stopping: no candidate improves by >=0.0002 (best remaining gain "
                  f"{'' if best_add is None else f'{best_add_auc-best_auc_so_far:+.4f} from {best_add}'})")
            break
        print(f"  + {best_add} (w={best_add_w:.1f}): {best_auc_so_far:.4f} -> {best_add_auc:.4f} "
              f"({best_add_auc-best_auc_so_far:+.4f})")
        current = (1 - best_add_w) * current + best_add_w * pool[best_add]
        best_auc_so_far = best_add_auc
        selected.append(best_add)
        remaining.remove(best_add)

    print(f"\nfinal greedy ensemble: {selected}  TS-AUC={best_auc_so_far:.4f}  "
          f"(delta vs XGB alone: {best_auc_so_far-0.6211:+.4f})")

    # --- blend with S2, metric B (component replacement, the true comparison) ---
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    s2 = base.loc[current.index, "s2_score"]
    best_b = (None, -1.0)
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = alpha * current + (1 - alpha) * s2
        auc = ts_auc(pd.DataFrame({"score": blend, "target": target}), "score")
        if auc > best_b[1]:
            best_b = (alpha, auc)
    print(f"\nmetric B (best(new_S1, S2)): alpha={best_b[0]:.2f}  TS-AUC={best_b[1]:.4f}  "
          f"(delta vs frozen 0.6225: {best_b[1]-0.6225:+.4f})")
    d_score = best_b[0] * current + (1 - best_b[0]) * s2

    # --- retrieval calibration on top, unchanged mechanism ---
    phen = pd.read_parquet("artifacts/historical_phenotype_full.parquet")
    PHENOTYPE_COLS = [
        "hist_length", "ar_order", "ar_r2", "acf_1", "acf_2", "acf_3", "acf_5", "acf_10",
        "ljung_box", "acf1_abs_resid", "acf1_sq_resid", "kurtosis", "skew",
        "tail_2sigma", "tail_3sigma", "spectral_entropy", "trend_strength_r2",
    ]
    err_d = rank_error_series(d_score, target).groupby(level="id").mean().rename("err_d")
    err_s2 = rank_error_series(s2, target).groupby(level="id").mean().rename("err_s2")
    delta_df = pd.concat([err_d, err_s2], axis=1).join(phen[PHENOTYPE_COLS], how="inner")
    delta_df["delta"] = delta_df["err_d"] - delta_df["err_s2"]

    ids = delta_df.index.values
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=SEED)
    fold_aucs = {"c0": [], "c2": []}
    for ret_train_idx, ret_val_idx in gss.split(ids, groups=ids):
        ret_train_ids, ret_val_ids = ids[ret_train_idx], ids[ret_val_idx]
        scaler = StandardScaler()
        X_train_r = scaler.fit_transform(delta_df.loc[ret_train_ids, PHENOTYPE_COLS].fillna(0.0))
        X_val_r = scaler.transform(delta_df.loc[ret_val_ids, PHENOTYPE_COLS].fillna(0.0))
        nn = NearestNeighbors(n_neighbors=40).fit(X_train_r)
        _, neighbor_idx = nn.kneighbors(X_val_r)
        train_delta = delta_df.loc[ret_train_ids, "delta"].values
        delta_pred = train_delta[neighbor_idx].mean(axis=1)
        delta_pred_c = delta_pred - delta_pred.mean()
        mask = d_score.index.get_level_values("id").isin(ret_val_ids)
        sub_d, sub_s2, sub_t = d_score[mask], s2[mask], target[mask]
        alpha_map = pd.Series(delta_pred_c, index=ret_val_ids)
        dp = sub_d.index.get_level_values("id").map(alpha_map).values
        for c, key in [(0.0, "c0"), (2.0, "c2")]:
            alpha_i = np.clip(best_b[0] - c * dp, 0.0, 1.0)
            blend = alpha_i * sub_d + (1 - alpha_i) * sub_s2
            auc = ts_auc(pd.DataFrame({"score": blend, "target": sub_t}), "score")
            fold_aucs[key].append(auc)
    lift = np.mean(fold_aucs["c2"]) - np.mean(fold_aucs["c0"])
    print(f"retrieval calibration: no-cal={np.mean(fold_aucs['c0']):.4f}  cal={np.mean(fold_aucs['c2']):.4f}  "
          f"lift={lift:+.4f}")

    print("\n=== FULL CHAIN (with subspace models in the pool) ===")
    print(f"  XGB alone:                    0.6211")
    print(f"  greedy S1 ensemble {selected}: {best_auc_so_far:.4f}")
    print(f"  + S2 (component-replacement): {best_b[1]:.4f}  (delta: {best_b[1]-0.6225:+.4f})")
    print(f"  + retrieval calibration:       ~{best_b[1]+lift:.4f}  (delta: {best_b[1]+lift-0.6225:+.4f})")


if __name__ == "__main__":
    main()

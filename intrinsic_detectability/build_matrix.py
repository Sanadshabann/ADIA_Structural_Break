"""Research Stage 1: Intrinsic Break Detectability -- builds the
series_id x detectability-statistic matrix. DIAGNOSTIC ONLY: uses true
tau and full post-break data (oracle, non-causal). These quantities must
NEVER become inference features -- see docs/intrinsic_detectability.md.

For every broken series in the canonical val split (the only set with
genuine OOF S1/S2/baseline ranking errors), compares the true PRE
(t<tau, history+online) and POST (t>=tau) regimes on 5 representations:
  1. raw standardized series (using historical mean/std)
  2. AR residuals (order chosen by BIC on history)
  3. AR -> EWMA-standardized residuals (pre-PIT z)
  4. PIT residual z (post-PIT normal score)
  5. PIT uniform u

PRE uses [history_tail + online-before-tau] so the marginal/dependence
comparison isn't handicapped by a tiny pre-sample for early breaks --
history is legitimately known in full at any point, so this is still a
fair "true null regime" for the oracle comparison (never used causally
downstream).

Run: python -m intrinsic_detectability.build_matrix
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import (  # noqa: E402
    fit_ar_bic, _ar_residuals, _ewma_variance, historical_whitening_fit, build_whitening_stream_full,
    EWMA_HALFLIFE_FRAC,
)
from intrinsic_detectability.distances import compute_distances  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

DATA = "Data"
PRE_HISTORY_CAP = 2000  # cap how much history feeds the "pre" sample (speed; still generous)


def build_representations(hist: np.ndarray, online: np.ndarray, tau: int) -> dict:
    """Returns {repr_name: (pre_values, post_values)} for all 5 representations."""
    hist_used = hist[-PRE_HISTORY_CAP:] if len(hist) > PRE_HISTORY_CAP else hist
    reprs = {}

    # 1. raw standardized
    hist_mean, hist_std = hist_used.mean(), hist_used.std() + 1e-8
    raw_pre = np.concatenate([(hist_used - hist_mean) / hist_std, (online[:tau] - hist_mean) / hist_std])
    raw_post = (online[tau:] - hist_mean) / hist_std
    reprs["raw_standardized"] = (raw_pre, raw_post)

    # 2 & 3: AR residual and AR->EWMA z, via the SAME fit the production
    # whitening pipeline uses (order chosen on history only)
    order, coeffs = fit_ar_bic(hist_used)
    full = np.concatenate([hist_used, online]) if order > 0 else online
    start = len(hist_used) if order > 0 else 0
    resid_full = _ar_residuals(full, order, coeffs, start=start)
    # resid_full covers the ONLINE segment only (matches build_whitening_stream_full's convention);
    # for the "pre" sample of resid we also want the historical in-sample residuals
    hist_resid = _ar_residuals(hist_used, order, coeffs, start=order) if order > 0 else hist_used.copy()

    resid_pre = np.concatenate([hist_resid, resid_full[:tau]])
    resid_post = resid_full[tau:]
    reprs["ar_residual"] = (resid_pre, resid_post)

    halflife = max(len(hist_resid) * EWMA_HALFLIFE_FRAC, 5.0)
    initial_var = (float(np.var(hist_resid[: max(len(hist_resid) // 10, 5)]))
                   if len(hist_resid) >= 10 else float(np.var(hist_resid) + 1e-6))
    hist_var_ewma = _ewma_variance(hist_resid, halflife, initial_var)
    online_var_ewma = _ewma_variance(resid_full, halflife, float(hist_var_ewma[-1]) if len(hist_var_ewma) else initial_var)

    hist_z = hist_resid / np.sqrt(hist_var_ewma)
    online_z = resid_full / np.sqrt(online_var_ewma)
    z_pre = np.concatenate([hist_z, online_z[:tau]])
    z_post = online_z[tau:]
    reprs["ar_ewma_z"] = (z_pre, z_post)

    # 4 & 5: PIT z and PIT u, reusing the exact production whitening fit
    fit = historical_whitening_fit(hist_used, scale_mode="ewma")
    z_pit_online, _ = build_whitening_stream_full(online, fit)
    z_pit_hist = fit["z_pit_hist"]
    pit_z_pre = np.concatenate([z_pit_hist, z_pit_online[:tau]])
    pit_z_post = z_pit_online[tau:]
    reprs["pit_z"] = (pit_z_pre, pit_z_post)

    u_pre = norm.cdf(pit_z_pre)
    u_post = norm.cdf(pit_z_post)
    reprs["pit_u"] = (u_pre, u_post)

    return reprs


def per_series_rank_error(df, score_col):
    d = df[[score_col, "target"]].rename(columns={score_col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d.groupby("id")["rank_error"].mean()


def categorize(err_baseline, err_s1, err_s2, bad=0.7, good=0.35):
    if err_baseline < good:
        return "easy"
    if err_s1 > bad and err_s2 > bad:
        return "both_bad"
    if err_s1 > bad and err_s2 < good:
        return "s2_rescues"
    if err_s2 > bad and err_s1 < good:
        return "s1_rescues"
    return "mixed"


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    base = pd.read_parquet("artifacts/meta_gru_base_val.parquet")
    base = base.assign(blend_score=0.8 * base["s1_score"] + 0.2 * base["s2_score"])

    err_baseline = per_series_rank_error(base, "blend_score").rename("err_baseline")
    err_s1 = per_series_rank_error(base, "s1_score").rename("err_s1")
    err_s2 = per_series_rank_error(base, "s2_score").rename("err_s2")
    err_df = pd.concat([err_baseline, err_s1, err_s2], axis=1)

    val_ids = err_df.index.values
    break_ids = y_index.loc[y_index.index.isin(val_ids) & (y_index["tau_index"] != -1)].index.values
    print(f"{len(val_ids)} val series, {len(break_ids)} with a labeled break -- building detectability matrix for these")

    t0 = time.perf_counter()
    rows = []
    n_skipped = 0
    for i, sid in enumerate(break_ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values
        online = s.loc[s.period == 2, "value"].values
        tau = int(y_index.loc[sid, "tau_index"])
        if tau >= len(online) - 3 or tau < 0:
            n_skipped += 1
            continue

        reprs = build_representations(hist, online, tau)
        row = {"id": sid, "tau": tau, "n_online": len(online), "post_break_len": len(online) - tau}
        for repr_name, (pre, post) in reprs.items():
            dists = compute_distances(pre, post)
            for stat_name, val in dists.items():
                row[f"{repr_name}__{stat_name}"] = val
        rows.append(row)

        if (i + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {i+1}/{len(break_ids)} ({elapsed:.1f}s, {elapsed/(i+1)*len(break_ids):.0f}s projected)")

    print(f"skipped {n_skipped} series (tau too close to end)")
    matrix = pd.DataFrame(rows).set_index("id")
    matrix = matrix.join(err_df, how="left")
    matrix["category"] = [
        categorize(r["err_baseline"], r["err_s1"], r["err_s2"]) for _, r in matrix.iterrows()
    ]

    out_path = Path("artifacts/intrinsic_detectability_matrix.parquet")
    matrix.to_parquet(out_path)
    print(f"\nBuilt matrix {matrix.shape} in {time.perf_counter()-t0:.1f}s -> {out_path}")
    print("\ncategory counts:")
    print(matrix["category"].value_counts())


if __name__ == "__main__":
    main()

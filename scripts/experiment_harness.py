"""Standardized experiment harness -- every future research branch must
go through run_experiment() and land a row in results/research_registry.csv.
Per the frozen research plan: only full ~10k-consistent validation counts
as evidence; small-subset runs are for debugging/feasibility only.

FROZEN BASELINE
===============
artifacts/meta_gru_base_val.parquet -- DO NOT MODIFY. Columns:
  s1_score      S1 (XGBoost, current-best 39-feature set) trained on the
                standard ~8000-series train split, predicted OOF on the
                canonical ~2000-series val split.
  s2_score      S2 (GRU-v2), same OOF val split.
  bocpd_score, scale_log_diff, rel_t   carried through for convenience.
  target        ground truth (1 if t >= tau, else 0).
Index: (id, time) MultiIndex, one row per online step of each val series.

FROZEN_ALPHA=0.8 reproduces the project's established 0.6225 exactly
(verified at harness-build time, see _verify_frozen_baseline()). This
artifact and this alpha are the pinned reference every experiment
compares against -- never refit S1/S2 inside an experiment; only ADD a
candidate signal and blend it against the frozen ensemble.

WHY TWO METRICS, NOT ONE "TS-AUC by X bin" for every breakdown
================================================================
TS-AUC is undefined (single-class) on:
  - no-break rows alone (target is always 0 for a no-break series), and
  - post-break rows of break series alone (target is always 1 once
    t >= tau, by construction of the task itself).
So "TS-AUC by break-age bin" and "no-break examples" cannot literally be
an AUC -- there are never both classes present in either slice taken in
isolation. The correct substitute (established and validated earlier
this project via scripts/error_diagnostics.py) is the per-row RANKING
ERROR: for each row, how often is it mis-ranked against the OTHER
series' rows at the same rel_t (which DO include the opposite class).
Lower is better, range [0,1], 0.5 = chance. Reported wherever a literal
AUC would be undefined; reported as ordinary AUC everywhere both classes
are actually present (all rows, break-series-only, rel-time bins).

PAIRWISE INCREMENTAL VALUE
==========================
A diversity-vs-usefulness diagnostic (see pairwise_incremental_value()):
correlation-based diversity metrics (e.g. rank-error correlation between
a candidate and the baseline) only show that a candidate's errors are
DIFFERENT -- they say nothing about whether blending the candidate in
actually helps. This directly counts, over the same (n_pos*n_neg)-
weighted pairs TS-AUC itself scores, how many baseline-wrong pairs the
candidate (or a small blend of it) fixes vs. how many baseline-right
pairs it breaks. A candidate can have low error-correlation with the
baseline and still net-break more pairs than it fixes once blended in --
this diagnostic is what actually distinguishes "different errors" from
"useful errors." It is a screening tool for deciding whether a weak/
orthogonal candidate deserves further investigation -- NEVER a
substitute for the real TS-AUC blend search already in run_experiment().

CAUSALITY
=========
No automated check can fully verify causality -- it requires reading
the feature-construction code. This harness DOES run one cheap smell
test: correlation of the candidate score against the FINAL online
length per series (the single leak pattern already caught once this
session, in meta_gru/features.py's norm_rel_t). A high correlation
there is a strong warning sign, not a full proof of correctness; you
must still read your own feature code and confirm it manually before
calling run_experiment(..., causality_ok=True).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.metrics import ts_auc  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

DATA = "Data"
FROZEN_BASELINE_PATH = "artifacts/meta_gru_base_val.parquet"
REGISTRY_PATH = Path("results/research_registry.csv")
FROZEN_ALPHA = 0.8
FROZEN_AUC = 0.6225

REGISTRY_COLUMNS = [
    "experiment", "variant", "auc", "delta", "standalone_auc", "best_blend_auc", "best_alpha",
    "corr_s1", "corr_s2", "corr_blend", "runtime", "notes", "status",
    "pair_fix_rate", "pair_break_rate", "pair_net_gain",
]

PAIRWISE_BLEND_ALPHAS = (0.05, 0.10, 0.20)

REL_TIME_BINS = [0, 10, 20, 40, 80, 160, 320, 640, 10**9]
REL_TIME_LABELS = ["0-10", "10-20", "20-40", "40-80", "80-160", "160-320", "320-640", "640+"]
AGE_BINS = [-1, 0, 5, 10, 20, 40, 80, 160, 10**9]
AGE_LABELS = ["0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", "160+"]
CATASTROPHIC_THRESH = 0.7


def _add_rel_t(df: pd.DataFrame) -> pd.DataFrame:
    d = df.reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    return d


def load_frozen_baseline() -> pd.DataFrame:
    df = pd.read_parquet(FROZEN_BASELINE_PATH)
    df["blend_score"] = FROZEN_ALPHA * df["s1_score"] + (1 - FROZEN_ALPHA) * df["s2_score"]
    return df


def _verify_frozen_baseline(df: pd.DataFrame) -> None:
    auc = ts_auc(df.rename(columns={"blend_score": "_s"})[["_s", "target"]].rename(columns={"_s": "score"}), "score")
    if abs(auc - FROZEN_AUC) > 1e-3:
        raise RuntimeError(
            f"Frozen baseline drift detected: recomputed blend AUC={auc:.4f}, expected {FROZEN_AUC:.4f}. "
            f"{FROZEN_BASELINE_PATH} may have been modified -- DO NOT proceed until this is understood."
        )


def _rel_time_bin_report(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    d = _add_rel_t(df)
    d["bin"] = pd.cut(d["rel_t"], bins=REL_TIME_BINS, labels=REL_TIME_LABELS)
    rows = []
    for b, grp in d.groupby("bin", observed=True):
        y = grp["target"].values
        if y.min() == y.max():
            rows.append((str(b), len(grp), float("nan")))
            continue
        rows.append((str(b), len(grp), roc_auc_score(y, grp[score_col].values)))
    return pd.DataFrame(rows, columns=["rel_t_bin", "n", "auc"])


def _break_age_rank_error_report(df: pd.DataFrame, score_col: str, y_index: pd.DataFrame) -> pd.DataFrame:
    """Mean cross-sectional rank error by break age -- see module docstring
    for why this is used instead of a literal (undefined) AUC."""
    d = df[[score_col, "target"]].rename(columns={score_col: "score"})
    d = _add_rel_t(d).set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    d = d.reset_index().merge(y_index[["tau_index"]], left_on="id", right_index=True, how="left")
    broke = d[d["tau_index"] != -1].copy()
    broke["age"] = broke["rel_t"] - broke["tau_index"]
    broke = broke[broke["age"] >= 0]
    broke["age_bin"] = pd.cut(broke["age"], bins=AGE_BINS, labels=AGE_LABELS)
    rows = []
    for b, grp in broke.groupby("age_bin", observed=True):
        rows.append((str(b), len(grp), grp["rank_error"].mean()))
    return pd.DataFrame(rows, columns=["age_bin", "n", "mean_rank_error"])


def pairwise_incremental_value(baseline: pd.Series, other: pd.Series, target: pd.Series) -> dict:
    """PAIRWISE INCREMENTAL VALUE diagnostic. At each rel_t, forms the
    implicit (positive, negative) pairs ROC-AUC/TS-AUC scores over, and
    classifies each pair by whether `baseline` and `other` rank it
    CORRECTLY (strictly: pos_score > neg_score -- ties count as wrong,
    a conservative convention chosen because this diagnostic is about
    clear rank flips, not AUC's own 0.5-tie-credit convention).

    pair_fix_rate   = fraction of ALL pairs baseline got wrong that
                      `other` gets right
    pair_break_rate = fraction of ALL pairs baseline got right that
                      `other` gets wrong
    pair_net_gain   = pair_fix_rate - pair_break_rate

    Aggregated by summing raw fix/break/total counts across rel_t groups
    before dividing -- the same (n_pos*n_neg)-weighting TS-AUC itself
    uses (scripts/metrics.py), not a naive mean-of-per-group-rates.

    This answers "does `other`'s ranking actually help here", distinct
    from correlation-based diversity metrics (rank_err_corr etc.) which
    only show "other's errors are different" -- a candidate can have
    low error-correlation with baseline and STILL net-break more pairs
    than it fixes once blended in (see module docstring: this is a
    diagnostic for deciding whether a weak/orthogonal candidate deserves
    further investigation, never a substitute for actual TS-AUC)."""
    d = pd.DataFrame({"baseline": baseline, "other": other, "target": target})
    d = _add_rel_t(d)
    total_fix, total_break, total_pairs = 0, 0, 0
    for _, grp in d.groupby("rel_t"):
        y = grp["target"].values
        if y.min() == y.max():
            continue
        pos = y == 1
        b_pos, b_neg = grp.loc[pos, "baseline"].values, grp.loc[~pos, "baseline"].values
        o_pos, o_neg = grp.loc[pos, "other"].values, grp.loc[~pos, "other"].values

        b_correct = b_pos[:, None] > b_neg[None, :]
        o_correct = o_pos[:, None] > o_neg[None, :]

        total_fix += int(np.sum((~b_correct) & o_correct))
        total_break += int(np.sum(b_correct & (~o_correct)))
        total_pairs += b_pos.shape[0] * b_neg.shape[0]

    if total_pairs == 0:
        return {"pair_fix_rate": float("nan"), "pair_break_rate": float("nan"),
                "pair_net_gain": float("nan"), "total_pairs": 0}
    return {
        "pair_fix_rate": total_fix / total_pairs,
        "pair_break_rate": total_break / total_pairs,
        "pair_net_gain": (total_fix - total_break) / total_pairs,
        "total_pairs": total_pairs,
    }


def _subset_report(df: pd.DataFrame, score_col: str, y_index: pd.DataFrame) -> dict:
    """Requirement #8: all / break-series-only / no-break-series-only /
    catastrophic-baseline-failures. Literal TS-AUC where both classes
    exist within the slice (all, break-only); mean rank error where not
    (no-break-only, and catastrophic-failures for consistency) --
    crucially, rank error is computed ONCE against the FULL candidate-
    scored population (so every row is compared against genuine same-
    rel_t peers of BOTH classes), and only THEN subset by id. Computing
    rank error on an already-id-filtered slice would silently either
    produce all-NaN (no-break: single class) or compare against the
    wrong peer population (catastrophic: a biased subset)."""
    out = {}
    out["all_auc"] = ts_auc(df[[score_col, "target"]].rename(columns={score_col: "score"}), "score")

    scored = df[[score_col, "target"]].rename(columns={score_col: "score"})
    scored = _add_rel_t(scored).set_index(["id", "time"])
    scored["rank_error"] = ranking_errors(scored, "score")
    scored = scored.reset_index()

    ever_breaks = y_index["tau_index"] != -1
    break_ids = y_index[ever_breaks].index
    no_break_ids = y_index[~ever_breaks].index

    break_mask = df.index.get_level_values("id").isin(break_ids)
    if break_mask.any():
        out["break_series_auc"] = ts_auc(
            df.loc[break_mask, [score_col, "target"]].rename(columns={score_col: "score"}), "score"
        )
    no_break_sub = scored[scored["id"].isin(no_break_ids)]
    if len(no_break_sub) > 0:
        out["no_break_series_mean_rank_error"] = no_break_sub["rank_error"].mean()

    baseline = df[["blend_score", "target"]].rename(columns={"blend_score": "score"})
    baseline = _add_rel_t(baseline).set_index(["id", "time"])
    baseline["rank_error"] = ranking_errors(baseline, "score")
    per_series_err = baseline.groupby("id")["rank_error"].mean()
    catastrophic_ids = per_series_err[per_series_err > CATASTROPHIC_THRESH].index
    out["n_catastrophic_baseline_failures"] = len(catastrophic_ids)
    cat_sub = scored[scored["id"].isin(catastrophic_ids)]
    if len(cat_sub) > 0:
        out["catastrophic_failures_mean_rank_error"] = cat_sub["rank_error"].mean()
    return out


def _causality_smell_test(candidate: pd.Series) -> float:
    """Correlates the candidate score against the FINAL online length per
    series -- the exact leak pattern caught once already this session.
    This is a coarse heuristic, not proof: a known-clean signal (S1's own
    score) already shows |corr|~0.34 from ordinary, legitimate second-
    order effects (longer series accumulate more evidence). The threshold
    below (0.6) is calibrated comfortably above that reference point --
    it catches a mechanical leak like norm_rel_t = rel_t/rel_t[-1], not
    ordinary length-correlated behavior. Still: this NEVER replaces
    reading your own feature-construction code."""
    d = candidate.rename("score").reset_index()
    final_len = d.groupby("id")["time"].transform("count")
    return float(np.abs(np.corrcoef(d["score"].values, final_len.values)[0, 1]))


CAUSALITY_SMELL_THRESHOLD = 0.6


def _decide_status(delta: float) -> str:
    if delta <= 0.002:
        return "KILL"
    if delta <= 0.005:
        return "INTERESTING"  # only continue with strong orthogonality diagnostics
    if delta <= 0.010:
        return "INTERESTING"  # serious candidate, per spec's own language
    return "PROMOTE"  # >= 0.010: major discovery


def run_experiment(candidate: pd.Series, experiment: str, variant: str = "default",
                    notes: str = "", causality_ok: bool = False, runtime_seconds: float | None = None) -> dict:
    """candidate: pd.Series indexed by (id, time) MATCHING the frozen
    baseline's val index (a subset is fine; missing rows are dropped via
    inner join). Higher score = more likely target=1, same convention as
    every other score in this project.

    causality_ok: you MUST set this True explicitly after reading your
    own feature-construction code and confirming it uses only information
    available causally at each row's time t (see module docstring). The
    harness's own smell test is a cheap warning, not a substitute.

    runtime_seconds: pass the wall-clock time YOUR CODE took to compute
    the candidate (feature building, model inference, etc.) -- that is
    the number requirement #9 (runtime/memory estimate) actually wants.
    If omitted, the harness logs its own (much smaller, and not
    meaningful for this purpose) internal evaluation time instead."""
    t0 = time.perf_counter()

    base = load_frozen_baseline()
    _verify_frozen_baseline(base)
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    candidate = candidate.rename("candidate_score")
    df = base.join(candidate, how="inner")
    n_dropped = len(base) - len(df)
    if n_dropped > 0:
        print(f"[harness] warning: {n_dropped}/{len(base)} frozen-baseline rows had no candidate score "
              f"(dropped via inner join) -- results are computed on the {len(df)} overlapping rows only.")

    smell = _causality_smell_test(df["candidate_score"])
    print(f"[harness] causality smell test: |corr(candidate, final_online_length)| = {smell:.4f} "
          f"(reference: S1 itself ~0.34; threshold {CAUSALITY_SMELL_THRESHOLD})"
          + ("  *** WARNING: investigate before trusting this result ***"
             if smell > CAUSALITY_SMELL_THRESHOLD else ""))
    if not causality_ok:
        print("[harness] WARNING: causality_ok=False -- you have not attested that this candidate is "
              "causally valid. Proceeding anyway (debugging use), but this run should NOT be logged as "
              "evidence until you set causality_ok=True after reading your own feature code.")

    standalone_auc = ts_auc(df.rename(columns={"candidate_score": "_s"})[["_s", "target"]].rename(
        columns={"_s": "score"}), "score")

    best_alpha, best_blend_auc = 0.0, ts_auc(
        df.rename(columns={"blend_score": "_s"})[["_s", "target"]].rename(columns={"_s": "score"}), "score"
    )
    for alpha in np.arange(0.0, 1.001, 0.05):
        blend = (1 - alpha) * df["blend_score"] + alpha * df["candidate_score"]
        auc = ts_auc(pd.DataFrame({"score": blend, "target": df["target"]}), "score")
        if auc > best_blend_auc:
            best_alpha, best_blend_auc = alpha, auc

    delta = best_blend_auc - FROZEN_AUC
    status = _decide_status(delta)

    corr_s1 = df["candidate_score"].corr(df["s1_score"])
    corr_s2 = df["candidate_score"].corr(df["s2_score"])
    corr_blend = df["candidate_score"].corr(df["blend_score"])

    rel_bin_report = _rel_time_bin_report(df.rename(columns={"candidate_score": "cand"}), "cand")
    age_report = _break_age_rank_error_report(df.rename(columns={"candidate_score": "cand"}), "cand", y_index)
    subset_report = _subset_report(df.rename(columns={"candidate_score": "cand"}), "cand", y_index)

    pairwise_raw = pairwise_incremental_value(df["blend_score"], df["candidate_score"], df["target"])
    pairwise_by_alpha = {}
    for alpha in PAIRWISE_BLEND_ALPHAS:
        blended = (1 - alpha) * df["blend_score"] + alpha * df["candidate_score"]
        pairwise_by_alpha[alpha] = pairwise_incremental_value(df["blend_score"], blended, df["target"])
    # smallest blend weight is logged as the primary registry value -- most
    # representative of "does a small nudge from this candidate net help"
    pairwise_primary = pairwise_by_alpha[PAIRWISE_BLEND_ALPHAS[0]]

    elapsed = time.perf_counter() - t0
    reported_runtime = runtime_seconds if runtime_seconds is not None else elapsed

    print(f"\n=== {experiment} / {variant} ===")
    print(f"  standalone candidate TS-AUC:        {standalone_auc:.4f}")
    print(f"  best blend alpha={best_alpha:.2f}  best_blend_auc={best_blend_auc:.4f}  "
          f"delta vs frozen {FROZEN_AUC}: {delta:+.4f}")
    print(f"  corr(candidate, S1)={corr_s1:+.4f}  corr(S2)={corr_s2:+.4f}  corr(blend)={corr_blend:+.4f}")
    print(f"  status: {status}")
    print("\n  TS-AUC by relative-time bin:")
    print(rel_bin_report.to_string(index=False))
    print("\n  mean rank-error by break age (lower=better; literal AUC is undefined here, see module docstring):")
    print(age_report.to_string(index=False))
    print("\n  subset report:")
    for k, v in subset_report.items():
        print(f"    {k}: {v}")

    print("\n  pairwise incremental value (baseline = frozen S1+S2 blend; diagnostic only, NOT a substitute "
          "for TS-AUC -- see module docstring):")
    print(f"    raw candidate (not blended):  fix_rate={pairwise_raw['pair_fix_rate']:.5f}  "
          f"break_rate={pairwise_raw['pair_break_rate']:.5f}  net_gain={pairwise_raw['pair_net_gain']:+.5f}  "
          f"(n_pairs={pairwise_raw['total_pairs']:,})")
    for alpha, pv in pairwise_by_alpha.items():
        print(f"    blended at alpha={alpha:.2f}:        fix_rate={pv['pair_fix_rate']:.5f}  "
              f"break_rate={pv['pair_break_rate']:.5f}  net_gain={pv['pair_net_gain']:+.5f}")

    row = {
        "experiment": experiment, "variant": variant, "auc": standalone_auc, "delta": delta,
        "standalone_auc": standalone_auc, "best_blend_auc": best_blend_auc, "best_alpha": best_alpha,
        "corr_s1": corr_s1, "corr_s2": corr_s2, "corr_blend": corr_blend, "runtime": reported_runtime,
        "notes": notes, "status": status,
        "pair_fix_rate": pairwise_primary["pair_fix_rate"], "pair_break_rate": pairwise_primary["pair_break_rate"],
        "pair_net_gain": pairwise_primary["pair_net_gain"],
    }

    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if REGISTRY_PATH.exists():
        registry = pd.read_csv(REGISTRY_PATH)
        registry = pd.concat([registry, pd.DataFrame([row])], ignore_index=True)
    else:
        registry = pd.DataFrame([row], columns=REGISTRY_COLUMNS)
    registry.to_csv(REGISTRY_PATH, index=False)
    print(f"\n[harness] logged -> {REGISTRY_PATH}")

    return {
        "row": row, "rel_bin_report": rel_bin_report, "age_report": age_report,
        "subset_report": subset_report, "causality_smell": smell,
        "pairwise_raw": pairwise_raw, "pairwise_by_alpha": pairwise_by_alpha,
    }

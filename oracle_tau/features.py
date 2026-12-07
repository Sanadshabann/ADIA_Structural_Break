"""Known-boundary ("oracle-tau") comparison features: given a candidate
break location c (the TRUE tau for break series, a matched fake-tau for
no-break series -- oracle information a real streaming detector never
gets), compare the historical PIT reference distribution (z_pit_hist,
"what normal looks like") against the PIT stream observed since c
(z_pit_online[c:t+1], "what's happened since the candidate boundary").

Per external review + the (task-mismatched but still useful as a feature
reference) 2025 known-boundary competition solution: parametric/
nonparametric hypothesis-test statistics (KS, Levene, Mann-Whitney) plus
distributional and dependence-structure deltas. This measures a CEILING
(how separable are real vs. fake candidate boundaries if you're told
where to look) -- not a deployable feature, since real inference never
knows tau. See docs/preprocessing_results.md for the calibration context
(forum ceiling-analysis evidence puts a realistic ceiling around +0.01-
0.02 over the current 0.6225 baseline, not the +0.10+ an early read of
the same evidence suggested).

Hypothesis-test statistics are expensive to compute at every single
online step, so -- matching the project's established expanding_rescale
sparse-checkpoint pattern -- they're recomputed only at a Fibonacci-
spaced schedule of post-boundary lengths and held constant between
checkpoints. n_post/log_n_post (cheap) are computed exactly at every
step.
"""
import numpy as np
from scipy import stats

RNG = np.random.default_rng(0)
WASSERSTEIN_PRE_SUBSAMPLE = 2000


def _checkpoints(max_len: int) -> list[int]:
    cps = [1, 2, 3]
    while cps[-1] < max_len:
        cps.append(cps[-1] + cps[-2])
    cps = [c for c in cps if c <= max_len]
    if not cps or cps[-1] != max_len:
        cps.append(max_len)
    return cps


def _acf(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag:
        return 0.0
    x = x - x.mean()
    denom = np.sum(x**2)
    if denom <= 0:
        return 0.0
    return float(np.sum(x[:-lag] * x[lag:]) / denom)


def _segment_features(pre: np.ndarray, post: np.ndarray) -> dict:
    n_pre, n_post = len(pre), len(post)
    mean_pre, mean_post = float(pre.mean()), float(post.mean())
    std_pre = float(pre.std(ddof=1)) if n_pre > 1 else 1.0
    std_post = float(post.std(ddof=1)) if n_post > 1 else 0.0
    q_pre = np.quantile(pre, [0.25, 0.5, 0.75])
    q_post = np.quantile(post, [0.25, 0.5, 0.75]) if n_post >= 2 else np.full(3, post[0] if n_post else 0.0)

    feats = {
        "delta_mean": mean_post - mean_pre,
        "delta_std": std_post - std_pre,
        "log_var_ratio": float(np.log((std_post**2 + 1e-8) / (std_pre**2 + 1e-8))),
        "delta_q25": float(q_post[0] - q_pre[0]),
        "delta_q50": float(q_post[1] - q_pre[1]),
        "delta_q75": float(q_post[2] - q_pre[2]),
    }

    try:
        feats["ks_stat"] = float(stats.ks_2samp(pre, post).statistic) if n_post >= 2 else 0.0
    except Exception:
        feats["ks_stat"] = 0.0

    try:
        feats["levene_stat"] = float(stats.levene(pre, post).statistic) if n_post >= 2 else 0.0
    except Exception:
        feats["levene_stat"] = 0.0

    if n_post >= 2:
        try:
            u_stat = stats.mannwhitneyu(pre, post, alternative="two-sided").statistic
            mu_u = n_pre * n_post / 2
            sigma_u = np.sqrt(n_pre * n_post * (n_pre + n_post + 1) / 12)
            feats["mannwhitney_z"] = float((u_stat - mu_u) / (sigma_u + 1e-8))
        except Exception:
            feats["mannwhitney_z"] = 0.0
    else:
        feats["mannwhitney_z"] = 0.0

    pre_sample = pre if n_pre <= WASSERSTEIN_PRE_SUBSAMPLE else RNG.choice(pre, WASSERSTEIN_PRE_SUBSAMPLE, replace=False)
    feats["wasserstein"] = float(stats.wasserstein_distance(pre_sample, post)) if n_post >= 1 else 0.0

    for lag in (1, 2, 5):
        feats[f"delta_acf{lag}"] = _acf(post, lag) - _acf(pre, lag)
    feats["delta_acf_sq1"] = _acf(post**2, 1) - _acf(pre**2, 1)

    return feats


FEATURE_NAMES = list(_segment_features(np.array([0.0, 1.0, -1.0]), np.array([0.5, -0.5])).keys())


def build_oracle_tau_features(z_pit_hist: np.ndarray, z_pit_online: np.ndarray, c: int, index) -> "pd.DataFrame":
    """Rows for post-boundary positions t = c..n-1 only (pre-boundary rows
    have no meaningful comparison and are not part of this experiment's
    evaluation domain). `index` must be the full online index (length
    len(z_pit_online)); only the c: suffix is used/returned."""
    import pandas as pd

    n = len(z_pit_online)
    max_len = n - c
    if max_len < 1:
        return pd.DataFrame(columns=FEATURE_NAMES + ["n_post", "log_n_post"])

    cps = _checkpoints(max_len)
    out = {name: np.empty(max_len) for name in FEATURE_NAMES}
    cp_idx = 0
    last = None
    for p in range(1, max_len + 1):
        if cp_idx < len(cps) and cps[cp_idx] == p:
            post = z_pit_online[c:c + p]
            last = _segment_features(z_pit_hist, post)
            cp_idx += 1
        for name in FEATURE_NAMES:
            out[name][p - 1] = last[name]

    n_post = np.arange(1, max_len + 1, dtype=np.float64)
    out["n_post"] = n_post
    out["log_n_post"] = np.log1p(n_post)

    df = pd.DataFrame(out, index=index[c:])
    return df

"""~20 representative plots for the Intrinsic Break Detectability study:
high-detectability+baseline-fails, low-detectability+baseline-fails,
high-detectability+baseline-succeeds. Given the strict both_bad category
has only 11 series, selection uses continuous err_baseline/
overall_detect_score thresholds rather than the strict category, to get
a representative sample in each bucket. DIAGNOSTIC ONLY.

Run: python -m intrinsic_detectability.make_plots
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intrinsic_detectability.build_matrix import build_representations  # noqa: E402

DATA = "Data"
OUT_DIR = Path("artifacts/intrinsic_detectability_plots")
N_PER_BUCKET = 7


def _acf_bars(x, lags=(1, 2, 3, 5, 10, 20)):
    def acf1(v, lag):
        if len(v) <= lag:
            return 0.0
        v = v - v.mean()
        d = np.sum(v**2)
        return float(np.sum(v[:-lag] * v[lag:]) / d) if d > 0 else 0.0
    return [acf1(x, lag) for lag in lags]


def plot_series(sid, bucket, X, y_index, matrix):
    s = X.loc[sid]
    hist = s.loc[s.period == 1, "value"].values
    online_rows = s.loc[s.period == 2, "value"]
    online = online_rows.values
    tau = int(y_index.loc[sid, "tau_index"])
    row = matrix.loc[sid]

    reprs = build_representations(hist, online, tau)
    z_pre, z_post = reprs["pit_z"]
    u_pre, u_post = np.clip(norm.cdf(z_pre), 1e-6, 1 - 1e-6), np.clip(norm.cdf(z_post), 1e-6, 1 - 1e-6)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    t_online = np.arange(len(online))
    axes[0, 0].plot(t_online, online, color="tab:blue", lw=0.6)
    axes[0, 0].axvline(tau, color="red", ls="--", lw=1, label=f"tau={tau}")
    axes[0, 0].set_title(f"series {sid} [{bucket}]  raw online")
    axes[0, 0].legend(fontsize=7)

    axes[0, 1].plot(np.arange(len(z_post)), z_post, color="tab:purple", lw=0.6, label="post (online tail)")
    axes[0, 1].axhline(0, color="gray", lw=0.5)
    axes[0, 1].set_title(f"PIT-z, online post-tau segment only (n={row['post_break_len']:.0f})")

    axes[1, 0].hist(u_pre, bins=20, range=(0, 1), density=True, alpha=0.5, label=f"pre (n={row['n_pre__pit_u'] if 'n_pre__pit_u' in row else len(u_pre)})", color="tab:blue")
    axes[1, 0].hist(u_post, bins=20, range=(0, 1), density=True, alpha=0.5, label=f"post (n={len(u_post)})", color="tab:orange")
    axes[1, 0].axhline(1.0, color="gray", ls=":", lw=1)
    axes[1, 0].set_title(f"PIT-u histogram: pre vs post  (hist_js={row.get('pit_u__hist_js', float('nan')):.3f})")
    axes[1, 0].legend(fontsize=7)

    lags = (1, 2, 3, 5, 10, 20)
    acf_pre = _acf_bars(z_pre, lags)
    acf_post = _acf_bars(z_post, lags)
    x_pos = np.arange(len(lags))
    axes[1, 1].bar(x_pos - 0.2, acf_pre, width=0.4, label="pre", color="tab:blue")
    axes[1, 1].bar(x_pos + 0.2, acf_post, width=0.4, label="post", color="tab:orange")
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(lags)
    axes[1, 1].set_title(f"PIT-z ACF by lag: pre vs post")
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].axhline(0, color="gray", lw=0.5)

    fig.suptitle(f"err_baseline={row['err_baseline']:.3f}  overall_detect={row['overall_detect_score']:.3f}  "
                 f"marginal={row['marginal_detect_pct']:.3f}  dependence={row['dependence_detect_pct']:.3f}  "
                 f"category={row['category']}", fontsize=9)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{bucket}_{sid}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main():
    matrix = pd.read_parquet("artifacts/intrinsic_detectability_matrix_scored.parquet")
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    rng = np.random.default_rng(0)

    high_fail = matrix[(matrix["overall_detect_score"] >= 0.70) & (matrix["err_baseline"] >= 0.55)]
    low_fail = matrix[(matrix["overall_detect_score"] <= 0.40) & (matrix["err_baseline"] >= 0.55)]
    high_succeed = matrix[(matrix["overall_detect_score"] >= 0.70) & (matrix["err_baseline"] <= 0.30)]

    print(f"pool sizes: high_detect+fails={len(high_fail)}  low_detect+fails={len(low_fail)}  "
          f"high_detect+succeeds={len(high_succeed)}")

    buckets = {
        "high_detect_baseline_fails": high_fail,
        "low_detect_baseline_fails": low_fail,
        "high_detect_baseline_succeeds": high_succeed,
    }
    all_paths = []
    for bucket, pool in buckets.items():
        n = min(N_PER_BUCKET, len(pool))
        ids = rng.choice(pool.index.values, size=n, replace=False)
        for sid in ids:
            path = plot_series(sid, bucket, X, y_index, matrix)
            all_paths.append(path)
            print(f"  saved {path}")

    print(f"\n{len(all_paths)} plots saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()

"""10-15 targeted diagnostic plots (per external review, downgraded from
50 to a quick human sanity check): 5 series where S1 and S2 both
catastrophically fail, 5 where S1 fails but S2 rescues, 5 easy matched
controls -- all restricted to real-break series so the break marker/
morphology comparison is meaningful. Looking for an obvious visual
pattern (periodicity, nonlinear dependence, discreteness, post-break
behavior) the current feature set doesn't capture -- if nothing jumps
out, that's useful evidence against the "missing representation" theory
too, not just a null result.

Each panel: raw series (break marker) / whitened residual z_pit / PIT u
/ conditional scale sigma_hat / S1 score(t) / S2 score(t)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whitening.model import historical_whitening_fit, build_whitening_stream_full  # noqa: E402
from scripts.error_diagnostics import ranking_errors  # noqa: E402

DATA = "Data"
OUT_DIR = Path("artifacts/failure_plots")
N_EACH = 5
BAD_THRESH = 0.7
GOOD_THRESH = 0.35


def per_series_rank_error(vp, score_col):
    d = vp[[score_col, "target"]].rename(columns={score_col: "score"}).reset_index()
    d["rel_t"] = d["time"] - d.groupby("id")["time"].transform("min")
    d = d.set_index(["id", "time"])
    d["rank_error"] = ranking_errors(d, "score")
    return d.groupby("id")["rank_error"].mean()


def select_series():
    vp = pd.read_parquet("artifacts/val_predictions.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")

    err_s1 = per_series_rank_error(vp, "s1_score").rename("err_s1")
    err_s2 = per_series_rank_error(vp, "s2_score").rename("err_s2")
    df = pd.concat([err_s1, err_s2], axis=1).join(y_index[["tau_index"]], how="left")
    df = df[df["tau_index"] != -1]  # break series only -- break marker needs a real break

    both_bad = df[(df.err_s1 > BAD_THRESH) & (df.err_s2 > BAD_THRESH)]
    s2_rescues = df[(df.err_s1 > BAD_THRESH) & (df.err_s2 < GOOD_THRESH)]
    easy = df[(df.err_s1 < GOOD_THRESH) & (df.err_s2 < GOOD_THRESH)]

    rng = np.random.default_rng(0)

    def pick(pool, n):
        n = min(n, len(pool))
        return list(rng.choice(pool.index.values, size=n, replace=False))

    picks = {
        "both_bad": pick(both_bad, N_EACH),
        "s2_rescues": pick(s2_rescues, N_EACH),
        "easy_control": pick(easy, N_EACH),
    }
    pool_sizes = {"both_bad": len(both_bad), "s2_rescues": len(s2_rescues), "easy_control": len(easy)}
    for k, v in picks.items():
        print(f"{k}: {len(v)} series selected from pool of {pool_sizes[k]}")
    return picks, vp, y_index


def plot_series(sid, category, vp, y_index, X):
    s = X.loc[sid]
    hist = s.loc[s.period == 1, "value"].values
    online_rows = s.loc[s.period == 2, "value"]
    online = online_rows.values
    tau = int(y_index.loc[sid, "tau_index"])

    fit = historical_whitening_fit(hist, scale_mode="ewma")
    z_pit, sigma_hat = build_whitening_stream_full(online, fit)
    from scipy.stats import norm
    u = norm.cdf(z_pit)

    vp_s = vp.xs(sid, level="id")
    t_rel = np.arange(len(online))
    s1_score = vp_s["s1_score"].reindex(online_rows.index).values
    s2_score = vp_s["s2_score"].reindex(online_rows.index).values

    fig, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=False)

    hist_t = np.arange(-len(hist), 0)
    axes[0].plot(hist_t, hist, color="gray", lw=0.6, label="history")
    axes[0].plot(t_rel, online, color="tab:blue", lw=0.6, label="online")
    axes[0].axvline(tau, color="red", ls="--", lw=1, label=f"tau={tau}")
    axes[0].set_title(f"series {sid} [{category}]  raw series")
    axes[0].legend(fontsize=7, loc="upper left")

    axes[1].plot(t_rel, z_pit, color="tab:purple", lw=0.6)
    axes[1].axvline(tau, color="red", ls="--", lw=1)
    axes[1].set_title("whitened PIT residual (z_pit, ~N(0,1) under null)")

    axes[2].plot(t_rel, u, color="tab:green", lw=0.6)
    axes[2].axvline(tau, color="red", ls="--", lw=1)
    axes[2].axhline(0.5, color="gray", lw=0.5)
    axes[2].set_title("PIT uniform (u = Phi(z_pit))")
    axes[2].set_ylim(0, 1)

    axes[3].plot(t_rel, sigma_hat, color="tab:orange", lw=0.6)
    axes[3].axvline(tau, color="red", ls="--", lw=1)
    axes[3].set_title("conditional scale (sigma_hat, EWMA)")

    axes[4].plot(t_rel, s1_score, color="tab:red", lw=0.8)
    axes[4].axvline(tau, color="red", ls="--", lw=1)
    axes[4].set_title("S1 (XGBoost) score(t)")
    axes[4].set_ylim(0, 1)

    axes[5].plot(t_rel, s2_score, color="tab:brown", lw=0.8)
    axes[5].axvline(tau, color="red", ls="--", lw=1)
    axes[5].set_title("S2 (GRU) score(t)")
    axes[5].set_ylim(0, 1)
    axes[5].set_xlabel("relative online time")

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{category}_{sid}.png"
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path


def main():
    picks, vp, y_index = select_series()
    X = pd.read_parquet(f"{DATA}/X_train.parquet")

    all_paths = []
    for category, ids in picks.items():
        for sid in ids:
            path = plot_series(sid, category, vp, y_index, X)
            all_paths.append(path)
            print(f"saved {path}")

    print(f"\n{len(all_paths)} plots saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()

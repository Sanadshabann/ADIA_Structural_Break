"""Plot raw series + true breakpoint + predicted score for a selection of
best- and worst-performing validation series (per artifacts/per_series_mae.csv),
per docs/modeling_approaches.md's own suggested diagnostic."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA = "Data"
FIGDIR = Path("docs/figures")


def plot_series(ax_raw, ax_score, sid, X, y_index, preds):
    s = X.loc[sid]
    hist = s.loc[s.period == 1, "value"]
    online = s.loc[s.period == 2, "value"]
    tau = y_index.loc[sid, "tau"]
    tau_index = y_index.loc[sid, "tau_index"]

    ax_raw.plot(hist.index, hist.values, lw=0.6, color="tab:blue", label="historical")
    ax_raw.plot(online.index, online.values, lw=0.6, color="tab:orange", label="online")
    ax_raw.axvline(online.index[0], color="green", ls=":", lw=1, label="online start")
    if tau_index >= 0:
        ax_raw.axvline(tau, color="red", ls="--", lw=1, label="true break")
    ax_raw.set_title(f"id={sid}  (break at online step {tau_index})" if tau_index >= 0 else f"id={sid}  (no break)")
    ax_raw.legend(fontsize=6, loc="upper left")

    p = preds.loc[sid].sort_index()
    ax_score.plot(p.index, p["target"], color="black", lw=1.2, ls="--", label="true label")
    ax_score.plot(p.index, p["score"], color="tab:purple", lw=1.0, label="predicted score")
    ax_score.set_ylim(-0.05, 1.05)
    ax_score.legend(fontsize=6, loc="upper left")


def main():
    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    preds = pd.read_parquet("artifacts/val_predictions.parquet")
    per_series = pd.read_csv("artifacts/per_series_mae.csv", index_col="id")

    best_break = per_series[per_series.has_break].sort_values("mae").head(3).index.tolist()
    worst_break = per_series[per_series.has_break].sort_values("mae").tail(3).index.tolist()
    worst_nobreak = per_series[~per_series.has_break].sort_values("mae").tail(3).index.tolist()

    selections = [
        ("Best break-detection cases", best_break),
        ("Worst break-detection cases", worst_break),
        ("Worst no-break (false-alarm) cases", worst_nobreak),
    ]

    for title, ids in selections:
        fig, axes = plt.subplots(len(ids), 2, figsize=(14, 3.2 * len(ids)))
        for row, sid in enumerate(ids):
            plot_series(axes[row, 0], axes[row, 1], sid, X, y_index, preds)
        fig.suptitle(title, fontsize=13)
        plt.tight_layout()
        fname = title.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        out = FIGDIR / f"{fname}.png"
        plt.savefig(out, dpi=110)
        plt.close(fig)
        print(f"saved {out}")


if __name__ == "__main__":
    main()

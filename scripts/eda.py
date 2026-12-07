"""EDA for the ADIA Structural Break Challenge. Regenerates the figures and stats
referenced in docs/eda_findings.md. Run from the project root."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

DATA = "Data"
FIGDIR = "docs/figures"


def load():
    X_train = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_train = pd.read_parquet(f"{DATA}/y_train.parquet")
    y_train_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    return X_train, y_train, y_train_index


def series_diversity(X_train):
    hist = X_train[X_train.period == 1]["value"]
    g = hist.groupby(level="id")
    print("Skew across series:\n", g.apply(lambda s: skew(s.values)).describe())
    print("Excess kurtosis across series:\n", g.apply(lambda s: kurtosis(s.values)).describe())
    ac1 = g.apply(lambda s: np.corrcoef(s.values[:-1], s.values[1:])[0, 1])
    print("Lag-1 autocorrelation across series:\n", ac1.describe())


def ts_auc_weight_plot(X_train, y_train_index):
    online_len = X_train[X_train.period == 2].groupby(level="id").size()
    online_len_arr = online_len.reindex(y_train_index.index).values
    tau_arr = y_train_index["tau_index"].values
    max_T = online_len.max()
    ts = np.arange(max_T)
    n_pos = np.zeros(max_T)
    n_neg = np.zeros(max_T)
    n_alive = np.zeros(max_T)
    for i, t in enumerate(ts):
        alive = online_len_arr > t
        pos = alive & (tau_arr != -1) & (tau_arr <= t)
        n_pos[i] = pos.sum()
        n_neg[i] = (alive & ~pos).sum()
        n_alive[i] = alive.sum()
    weight = n_pos * n_neg
    weight_norm = weight / weight.sum()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(ts, n_alive, label="alive")
    axes[0].plot(ts, n_pos, label="positive")
    axes[0].plot(ts, n_neg, label="negative")
    axes[0].set_xlabel("online step t")
    axes[0].legend()
    axes[0].set_title("Series alive / pos / neg by step")
    axes[1].plot(ts, weight_norm)
    axes[1].set_xlabel("online step t")
    axes[1].set_ylabel("share of TS-AUC weight")
    axes[1].set_title("TS-AUC weight distribution over online steps")
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/ts_auc_weight.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    X_train, y_train, y_train_index = load()
    series_diversity(X_train)
    ts_auc_weight_plot(X_train, y_train_index)

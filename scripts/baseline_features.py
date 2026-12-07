"""Quick feature-engineering baseline for the ADIA Structural Break Challenge.

Establishes an achievable floor (see docs/eda_findings.md sec. 6) using only
incrementally-computable statistics of the online segment compared against the
historical-segment-implied null (mean 0, std 1). Not the final submission --
a starting point for the train()/infer() pipeline described in docs/executive_plan.md.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

DATA = "Data"


def ts_auc(df: pd.DataFrame, score_col: str, target_col: str = "target") -> float:
    """Exact competition metric: per-step cross-sectional AUC, weighted by n_pos*n_neg."""
    df = df.reset_index()
    weighted_sum = 0.0
    weight_total = 0.0
    for _, grp in df.groupby("time"):
        y = grp[target_col].values
        if y.min() == y.max():
            continue
        auc = roc_auc_score(y, grp[score_col].values)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        w = n_pos * n_neg
        weighted_sum += w * auc
        weight_total += w
    return weighted_sum / weight_total


def build_features(X_train: pd.DataFrame) -> pd.DataFrame:
    online = X_train[X_train.period == 2][["value"]].sort_index()
    g = online.groupby(level="id")["value"]

    n = g.cumcount() + 1
    cs = g.cumsum()
    cs2 = g.transform(lambda s: (s**2).cumsum())
    cummean = cs / n
    cumvar = (cs2 / n - cummean**2).clip(lower=1e-6)
    z_mean = cummean * np.sqrt(n)
    z_var = (cumvar - 1) * np.sqrt(n) / np.sqrt(2)

    roll_mean_20 = g.transform(lambda s: s.rolling(20, min_periods=5).mean())
    roll_var_20 = g.transform(lambda s: s.rolling(20, min_periods=5).var())
    roll_mean_50 = g.transform(lambda s: s.rolling(50, min_periods=5).mean())
    roll_var_50 = g.transform(lambda s: s.rolling(50, min_periods=5).var())

    feats = pd.DataFrame(
        {
            "abs_z_mean": z_mean.abs(),
            "abs_z_var": z_var.abs(),
            "cumvar": cumvar,
            "n": n,
            "roll_mean_20": roll_mean_20.abs(),
            "roll_var_20": (roll_var_20 - 1).abs(),
            "roll_mean_50": roll_mean_50.abs(),
            "roll_var_50": (roll_var_50 - 1).abs(),
        },
        index=online.index,
    ).fillna(0)
    return feats


if __name__ == "__main__":
    X_train = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_train = pd.read_parquet(f"{DATA}/y_train.parquet")

    feats = build_features(X_train)
    data = feats.join(y_train, how="inner")
    feat_cols = [c for c in feats.columns if c != "n"] + ["n"]

    groups = data.index.get_level_values("id")
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(data, groups=groups)
    )
    train_df, val_df = data.iloc[train_idx], data.iloc[val_idx]

    sub = train_df.sample(n=min(500_000, len(train_df)), random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    clf.fit(sub[feat_cols], sub["target"])

    val_df = val_df.copy()
    val_df["score"] = clf.predict_proba(val_df[feat_cols])[:, 1]
    print("Validation TS-AUC:", ts_auc(val_df, "score"))

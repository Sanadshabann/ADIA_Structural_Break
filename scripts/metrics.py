"""Canonical Time-Stratified AUC. Both scripts/local_harness.py and
scripts/train_gru.py must import this rather than defining their own --
a duplicated, buggy copy is exactly how this got wrong the first time (see
docs/pipeline_v1.md 'Metric bug' note).
"""
import pandas as pd
from sklearn.metrics import roc_auc_score


def ts_auc(df: pd.DataFrame, score_col: str, target_col: str = "target") -> float:
    """df must be indexed by (id, time), `time` being the *absolute* index
    that continues counting from each series' historical segment (as in
    X_train/y_train). The competition's "online time step t" is *relative* --
    0, 1, 2, ... from the start of each series' own online segment, the same
    for every series -- so we recover it here as
    `time - time.groupby('id').min()` before grouping, rather than grouping
    on the raw absolute `time` column (which would cross-reference series at
    completely different stages of their own online segment, since
    historical-segment length varies 1,000-5,000 per series).

    Requires `df` to cover each included series' *entire* online segment
    (so the per-id min really is that series' online-segment start) --
    true for how both harnesses build their validation predictions.
    """
    df = df.reset_index()
    df["rel_t"] = df["time"] - df.groupby("id")["time"].transform("min")

    weighted_sum = 0.0
    weight_total = 0.0
    for _, grp in df.groupby("rel_t"):
        y = grp[target_col].values
        if y.min() == y.max():
            continue
        auc = roc_auc_score(y, grp[score_col].values)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        w = n_pos * n_neg
        weighted_sum += w * auc
        weight_total += w
    return weighted_sum / weight_total

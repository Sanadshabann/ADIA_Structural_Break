"""Every prior Chronos test collapsed the embedding to one scalar (a
distance or a forecast-violation rate) and checked that scalar's raw AUC --
throwing away any signal that lives in a specific direction/subset of the
embedding's dimensions rather than overall magnitude. This instead trains
an actual downstream classifier (regularized logistic regression, and
XGBoost) directly on the embedding vectors (historical, online, and their
difference), with proper k-fold cross-validation given the high
dimensionality (d_model=1024 for chronos-t5-large) relative to sample size.

Tests a spread of layers (early/mid/late) rather than all 25, given the
extra cost of training + CV per layer.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chronos import ChronosPipeline  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SERIES = 2000
HIST_WINDOW = 512
ONLINE_WINDOW = 64
LAYERS_TO_TEST = [0, 8, 16, 24]  # embed, early, mid, final (chronos-t5-large has 24 blocks)


@torch.no_grad()
def embed_all_layers(pipeline, series_list):
    context_tensor = pipeline._prepare_and_validate_context(context=series_list)
    token_ids, attention_mask, _ = pipeline.tokenizer.context_input_transform(context_tensor)
    encoder_out = pipeline.model.model.encoder(
        input_ids=token_ids.to(pipeline.model.device),
        attention_mask=attention_mask.to(pipeline.model.device),
        output_hidden_states=True,
    )
    return [h.cpu() for h in encoder_out.hidden_states]


def main(model_name: str = "amazon/chronos-t5-large"):
    print(f"Loading {model_name} (device={DEVICE})...")
    pipeline = ChronosPipeline.from_pretrained(model_name, device_map=DEVICE, torch_dtype=torch.float32)

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    rng = np.random.default_rng(0)
    ids = rng.choice(y_index.index.values, size=N_SERIES, replace=False)

    labels = []
    hist_embeds = {layer: [] for layer in LAYERS_TO_TEST}
    online_embeds = {layer: [] for layer in LAYERS_TO_TEST}

    for i, sid in enumerate(ids):
        s = X.loc[sid]
        hist = s.loc[s.period == 1, "value"].values[-HIST_WINDOW:]
        online = s.loc[s.period == 2, "value"].values
        if len(online) < ONLINE_WINDOW:
            continue
        final_window = online[-ONLINE_WINDOW:]

        hist_t = torch.tensor(hist, dtype=torch.float32)
        online_t = torch.tensor(final_window, dtype=torch.float32)
        all_layers = embed_all_layers(pipeline, [hist_t, online_t])

        broke = int(y_index.loc[sid, "tau_index"] != -1)
        labels.append(broke)
        for layer in LAYERS_TO_TEST:
            layer_embed = all_layers[layer]
            hist_embeds[layer].append(layer_embed[0].mean(dim=0).numpy())
            online_embeds[layer].append(layer_embed[1].mean(dim=0).numpy())

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ids)} series embedded")

    labels = np.array(labels)
    print(f"\nn={len(labels)}, break rate={labels.mean():.3f}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    print(f"{'layer':>8s}  {'feat':>8s}  {'LogReg AUC':>12s}  {'XGB AUC':>10s}")
    for layer in LAYERS_TO_TEST:
        H = np.stack(hist_embeds[layer])
        O = np.stack(online_embeds[layer])
        diff = O - H
        feature_sets = {
            "diff": diff,
            "hist+online": np.concatenate([H, O], axis=1),
        }
        for feat_name, feats in feature_sets.items():
            feats_scaled = StandardScaler().fit_transform(feats)
            lr = LogisticRegression(C=0.01, max_iter=2000)
            lr_scores = cross_val_score(lr, feats_scaled, labels, cv=cv, scoring="roc_auc")

            xgb_clf = xgb.XGBClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.5, random_state=0,
                tree_method="hist", eval_metric="logloss",
            )
            xgb_scores = cross_val_score(xgb_clf, feats, labels, cv=cv, scoring="roc_auc")

            name = "embed" if layer == 0 else f"block{layer}"
            print(f"{name:>8s}  {feat_name:>8s}  {lr_scores.mean():7.4f}+-{lr_scores.std():.4f}  "
                  f"{xgb_scores.mean():7.4f}+-{xgb_scores.std():.4f}")


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "amazon/chronos-t5-large"
    main(model_name)

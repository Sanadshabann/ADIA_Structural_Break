"""diagnostic.py used pipeline.embed(), which only exposes the FINAL
encoder layer's hidden states. This bypasses that and pulls every encoder
layer's hidden states directly from the underlying HuggingFace T5 model
(output_hidden_states=True), testing whether an earlier/intermediate layer
-- closer to raw local statistics, before the model integrates everything
toward its forecasting objective -- separates broken from non-broken series
better than the final layer did (AUC ~0.48-0.51, no signal)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chronos import ChronosPipeline  # noqa: E402

DATA = "Data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SERIES = 500
HIST_WINDOW = 512
ONLINE_WINDOW = 64


@torch.no_grad()
def embed_all_layers(pipeline: ChronosPipeline, series_list: list[torch.Tensor]) -> list[torch.Tensor]:
    """Returns a list of (batch, seq_len, d_model) tensors, one per encoder
    hidden-state layer (embedding output + each transformer block)."""
    context_tensor = pipeline._prepare_and_validate_context(context=series_list)
    token_ids, attention_mask, _ = pipeline.tokenizer.context_input_transform(context_tensor)
    encoder_out = pipeline.model.model.encoder(
        input_ids=token_ids.to(pipeline.model.device),
        attention_mask=attention_mask.to(pipeline.model.device),
        output_hidden_states=True,
    )
    return [h.cpu() for h in encoder_out.hidden_states]


def main(model_name: str = "amazon/chronos-t5-tiny"):
    print(f"Loading {model_name} (device={DEVICE})...")
    pipeline = ChronosPipeline.from_pretrained(model_name, device_map=DEVICE, torch_dtype=torch.float32)
    n_layers = len(embed_all_layers(pipeline, [torch.zeros(10)]))
    print(f"n_layers (incl. embedding output): {n_layers}")

    X = pd.read_parquet(f"{DATA}/X_train.parquet")
    y_index = pd.read_parquet(f"{DATA}/y_train_index.parquet")
    rng = np.random.default_rng(0)
    ids = rng.choice(y_index.index.values, size=N_SERIES, replace=False)

    labels = []
    layer_dists_l2 = [[] for _ in range(n_layers)]
    layer_dists_cos = [[] for _ in range(n_layers)]
    for sid in ids:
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
        for layer_idx, layer_embed in enumerate(all_layers):
            hist_mean = layer_embed[0].mean(dim=0)
            online_mean = layer_embed[1].mean(dim=0)
            dist_l2 = float(torch.norm(hist_mean - online_mean).item())
            dist_cos = float(torch.nn.functional.cosine_similarity(hist_mean, online_mean, dim=0).item())
            layer_dists_l2[layer_idx].append(dist_l2)
            layer_dists_cos[layer_idx].append(dist_cos)

    labels = np.array(labels)
    print(f"\nn={len(labels)}, break rate={labels.mean():.3f}\n")
    print(f"{'layer':>6s}  {'L2 AUC':>8s}  {'cos AUC':>8s}")
    for layer_idx in range(n_layers):
        l2 = np.array(layer_dists_l2[layer_idx])
        cos = np.array(layer_dists_cos[layer_idx])
        auc_l2 = roc_auc_score(labels, l2)
        auc_cos = roc_auc_score(labels, cos)
        name = "embed" if layer_idx == 0 else f"block{layer_idx}"
        print(f"{name:>6s}  {auc_l2:8.4f}  {auc_cos:8.4f}")


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "amazon/chronos-t5-tiny"
    main(model_name)

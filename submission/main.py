"""ADIA Lab Structural Break Challenge (Real Time Edition) -- submission entrypoint.

Pipeline (validation TS-AUC 0.6435 on the canonical 2000-series split):
  0.75 * [0.95 * (0.2 XGBoost + 0.4 CatBoost + 0.4 ExtraTrees on 177 streaming
  features: S1 statistics + BOCPD + AR/EWMA/PIT whitening + SSA / MiniROCKET /
  complexity) + 0.05 * CNN-encoder GRU]
  + 0.25 * mean of 3 reference-conditioned likelihood-ratio encoders
  (synthetically pretrained on clean-history pseudo-tasks, fine-tuned on labels).

Weights are trained locally by the included code (see model/structural_break.py
docstring) and shipped in resources/; submit with "No training".
Each online point is processed one at a time with fully causal per-series state.
"""
from model.structural_break import infer, train  # noqa: F401

# @crunch/keep:on
INFER_PARALLELISM = 4

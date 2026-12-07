# Three Different Approaches: BOCPD, GLR-CUSUM, Foundation Model Embeddings

Following the S1/S2 ablation ladders plateauing around 0.55–0.58 TS-AUC, three
genuinely different paradigms were tried (not more feature/architecture
tweaks on the same two approaches): Bayesian Online Change Point Detection,
a likelihood-ratio CUSUM using a real density model, and frozen foundation-
model embeddings. **Result: BOCPD, while weak standalone, adds real
incremental value combined with Solution 1's features — the new best result
of the entire project.**

## 1. BOCPD (Bayesian Online Change Point Detection)

Code: `bocpd/model.py`, `bocpd/build_cache.py`, `bocpd/run_eval.py`. Adams &
MacKay (2007) recursion, adapted so the historical segment seeds an
informative Normal-Inverse-Gamma prior (capped effective sample size
`kappa0_cap`) rather than BOCPD's usual uninformative prior — the "run"
already in progress when online monitoring starts represents the historical
regime. Score = P(a changepoint has occurred by t) = 1 − P(still the
original historical-seeded run). Fully causal/incremental by construction —
no batch/incremental duplication needed, unlike the feature-engineering
approaches.

**Sanity check** (synthetic 3σ mean shift): clean separation, 0.38 → 0.99
mean score before/after break — confirms correctness.

**Standalone on real data**: near-random (best grid cell: hazard_lambda=500,
kappa0_cap=100, **TS-AUC≈0.51**, confirmed across a wide hazard_lambda sweep
up to 10,000 with no improvement). Diagnosed why: per-series, BOCPD *does*
correctly separate pre/post-break scores (e.g. id=0: 0.07 pre vs 0.56 post),
but the *baseline* score level varies a lot **across** series for reasons
unrelated to whether a break occurred (model fit quality, heavy-tailedness,
etc.) — and TS-AUC compares scores *across* series at fixed t, so this
cross-sectional baseline noise swamps the real within-series signal. This
model is also fundamentally blind to pure distribution-shape or dependence
changes (Gaussian mean/variance only), missing 2 of the 4 break categories
from `eda_findings.md`.

**As a supplementary XGBoost feature** (`scripts/test_supplementary_features.py`):

| Feature set | TS-AUC |
|---|---|
| S1 alone | 0.5679 |
| BOCPD score alone (through XGBoost) | 0.5527 |
| **S1 + BOCPD score** | **0.5855** — new project best |

Despite ranking poorly on its own, BOCPD's score carries genuinely
complementary information — XGBoost combining it with the S1 feature set
beats S1 alone by +0.019, more than any single S1 ablation step or the
S1+S2-B ensemble (0.5767) achieved.

## 2. GLR-CUSUM (likelihood-ratio CUSUM with a real density model)

Code: `glrcusum/model.py`, `glrcusum/build_cache.py`, `glrcusum/run_eval.py`.
KDE-based (not moment-based) — compares each point's likelihood under a
fixed historical KDE vs. a KDE fit to a trailing window of recent online
points (the non-parametric GLR "MLE in place of unknown post-change
parameters" idea), accumulated via one-sided CUSUM. Explicitly designed to
catch pure distribution-*shape* changes BOCPD is blind to (causality
double-checked: the recent-window KDE never includes the point it's scoring,
avoiding a leave-none-out overfitting bias).

**Sanity check** (synthetic same-mean/var, Gaussian → heavy-tailed t(3)
shape-only change): real separation, 1.18 → 2.51 mean score before/after —
confirms it catches what BOCPD can't.

**Standalone on real data**: window=100, slack=0.1 best in a grid search,
**TS-AUC=0.541** at full scale (10k series) — better than BOCPD standalone
but still well below the tree/GRU approaches.

**As a supplementary feature**: **S1 + GLR-CUSUM = 0.5677** — essentially no
improvement over S1 alone (0.5679). Likely redundant with S1's existing
distribution (quantile-displacement) and sequential (CUSUM) features rather
than adding new information. Adding it on top of S1+BOCPD (all three
combined) gave **0.5836**, slightly *worse* than S1+BOCPD alone — pure noise
once BOCPD's contribution is already captured.

**Retest with the extended S1 feature set** (27 feat: + tail-mass, multi-lag
ACF, AR(1) residual CUSUM, see the Kaggle-forum section below):
S1-ext alone = 0.5755, S1-ext+GLR = 0.5753; S1-ext+BOCPD = 0.5916,
S1-ext+BOCPD+GLR = 0.5915. Same conclusion holds — GLR-CUSUM is genuinely
redundant, not just under-featured before; it does not get folded into the
ensemble.

## 3. Foundation model embeddings (Chronos)

Code: `chronos_probe/diagnostic.py`. `amazon/chronos-t5-tiny` (frozen,
`pipeline.embed()`) used as a feature extractor: embed the historical
segment and the final window of the online segment, compare via distance.
Tested 3 metrics (mean-pooled L2, last-token L2, mean-pooled cosine) as a
classifier for "did this series break at all" (a lean diagnostic on a fixed
comparison point, not a full per-step scorer — built to fail fast if there's
no signal at all before investing in a proper causal implementation).

**Result: no signal on any metric** (AUC 0.484–0.509, all indistinguishable
from random; class means nearly identical, e.g. mean-pooled L2:
broke=0.9504 vs no-break=0.9484). **Negative finding** — this small
pretrained model's embeddings, used this straightforwardly, don't encode
structural-break-relevant information via simple distance. Not pursued
further (a larger Chronos variant, fine-tuning, or per-token/optimal-
transport comparison might do better, but that's a much larger investment
for an already-negative signal at the cheap end).

**Follow-up: layer-wise embeddings, largest available model**
(`chronos_probe/layer_diagnostic.py`). Tried pulling embeddings from every
individual encoder layer (not just the final pooled output `pipeline.embed()`
exposes) via `output_hidden_states=True` on the underlying HF T5 model,
using `amazon/chronos-t5-large` (710M params, the largest Chronos
checkpoint, vs. `tiny`/`small` tried elsewhere). Tested all 25 layers
(embedding output + 24 transformer blocks) x 2 distance metrics (L2,
cosine) x mean-pooled historical vs. final-online-window embedding, same
methodology as the original diagnostic. **Result: every single layer, at
every depth, AUC 0.47-0.53** -- indistinguishable from chance throughout
the entire network (n=478). Also separately confirmed via a genuine
forecasting-based diagnostic (`chronos_probe/forecast_diagnostic.py`:
forecast quantiles for the immediate next ~64 steps from history via
`predict_quantiles`, then check how much the actual online observations
violate that band) that neither `tiny` nor `small` shows any signal there
either (AUC 0.45-0.51), and the forecast's 80% CI band is violated ~86% of
the time (should be ~20% if calibrated) -- Chronos's zero-shot forecasts
are badly miscalibrated on this data, plausibly because it's pretrained on
real-world series with exploitable trend/seasonality/autocorrelation
structure, while this dataset's series resemble standardized noise
processes with shifting distributional parameters. **This comprehensively
closes the Chronos/pretrained-embedding door**: neither model size, layer
depth, distance metric, nor the model's own native forecasting objective
surfaces any signal on this kind of data.

**Follow-up: supervised probe directly on embedding vectors** (`chronos_probe/train_on_embeddings.py`,
per external review). Every test above collapsed the embedding to one
scalar (a distance or a forecast-violation rate) and checked that
scalar's raw AUC -- discarding any signal that lives in a specific
direction or interaction of dimensions. This instead trains an actual
downstream classifier (L2-regularized logistic regression, and XGBoost)
directly on the embedding vectors (historical, online, and their
difference) with proper 5-fold cross-validation, across 4 layers of
`chronos-t5-large` (embedding output, and blocks 8/16/24 of 24) x 2
feature constructions (difference vector, concatenation). **Result: all 16
configurations, AUC 0.46-0.51** (n=1885), indistinguishable from chance
given CV fold variance. **This is the definitive, comprehensive negative**:
neither a hand-picked distance, nor a supervised probe with full freedom
to find any useful direction/interaction in the embedding space, nor the
model's own forecasting objective, nor model size, nor layer depth
surfaces any signal on this dataset. **The Chronos/pretrained-embedding
avenue is closed** -- do not revisit without a fundamentally different
mechanism (e.g. fine-tuning on labeled data, or an entirely different
foundation model family such as MOMENT, whose masked-reconstruction
pretraining is more suited to representation learning than Chronos's
forecasting objective -- untried, but a real engineering investment, not
a quick follow-up).

**Follow-up: as a supplementary XGBoost feature** (`chronos_probe/build_feature_cache.py`,
`scripts/test_chronos_feature*.py`) — the same pattern that worked for
BOCPD (near-random alone, +0.019 as a feature). Since a per-step embedding
is infeasible (one Chronos call per online step per series), computed the
historical-vs-online-so-far embedding distance only at a handful of causal
checkpoint lengths per series (8, 16, 32, ... up to available length),
forward-filled between checkpoints (CPU-only, forced off GPU since the S2-B
retrain was using it concurrently). At 500 series (100 val), `chronos_dist_l2`
looked promising (+0.0103 over S1-ext+BOCPD's 0.5553); at 2000 series (400
val, a much less noisy sample), **that reversed** — l2, cosine, and both
together all hurt slightly (0.5365 baseline -> 0.5236 / 0.5267 / 0.5246).
**Confirmed negative** — the 500-series result was small-sample noise, not
signal. Did not invest in the full 10k build.

## Bottom line

| Approach | Best TS-AUC |
|---|---|
| BOCPD standalone | ~0.51 |
| GLR-CUSUM standalone | 0.541 |
| Chronos embedding distance | ~0.50 (no signal) |
| S1 + BOCPD | 0.5855 |
| (for comparison) S1-G ensemble | 0.5694 |
| (for comparison) S2-B GRU peak | 0.579 |
| (for comparison) S1 + S2-B ensemble | 0.5767 |
| **S1 + BOCPD + S2-B (three-way, new project best)** | **0.5898** |

## Three-way ensemble: S1 + BOCPD + S2-B

Code: `scripts/final_ensemble_v2.py`. Blends the S1+BOCPD XGBoost (0.5855)
with S2-B's GRU predictions (0.5659, final-epoch weights).

| alpha (S1+BOCPD weight) | TS-AUC |
|---|---|
| 0.0 (S2-B alone) | 0.5659 |
| 0.5 | 0.5856 |
| 0.7 | 0.5895 |
| **0.8** | **0.5898 — new project best** |
| 0.9 | 0.5885 |
| 1.0 (S1+BOCPD alone) | 0.5855 |

S2-B still adds a small amount of complementary value on top of S1+BOCPD
(+0.0043), though far less than BOCPD's own contribution to S1 (+0.0176).
Consistent with the earlier finding that S2-B uses final-epoch (not
peak-epoch) weights — re-running with a proper best-checkpoint would likely
push this further.

**Current overall project best: 0.5898** (S1 features + BOCPD score,
XGBoost, blended 80/20 with S2-B's GRU). Worth exploring *why* BOCPD is
complementary to the tree features (its Bayesian recursion likely captures
a smoothed, differently-shaped "evidence accumulation" curve the tree's
window-based features don't replicate) to guide further feature design,
and worth adding early stopping to S2-B before the next ensemble pass.

## Kaggle-forum-inspired feature additions (2026-09-14, later same day)

A forum post suggested a specific set of streaming statistics. Cross-checked
against what S1 already had:

| Suggestion | Already had? |
|---|---|
| CUSUM of standardized residuals | Yes (`sequential` family) |
| Running variance vs. historical | Yes (`scale_basic`/`scale_multiscale`) |
| Tail-mass fraction beyond +/-2sigma / 3sigma | **No -- new** |
| Online autocorrelation at a few lags vs. historical | Partial (lag-1 only -- extended to lags 1/2/3) |
| Likelihood-ratio CUSUM under a historical AR model | Partial (had residual moments, not an accumulated CUSUM) |

Added to `s1/features.py`: `tail_mass` family (expanding fraction beyond
+/-2sigma/3sigma, compared to the series' own historical rate at that
threshold -- avoids flagging naturally heavy-tailed series), multi-lag ACF
drift (lags 1/2/3, up from lag-1 only), and `resid_cusum` (a proper two-sided
CUSUM of standardized AR(1) residuals, replacing/extending the windowed
residual-moment snapshot). 27 features total (was 20).

**Results** (full 10k series, same val split):

| Feature set | TS-AUC |
|---|---|
| S1 extended alone | 0.5755 (was 0.5679, **+0.0076**) |
| S1 extended + BOCPD score | **0.5916** (was 0.5855, **+0.0061**) |
| S1 extended + BOCPD (score+map_frac+entropy) | 0.5913 (no gain over score alone) |
| **S1 extended + BOCPD + S2-B (three-way, alpha=0.8)** | **0.5951 -- new project best** |

The tail-mass/multi-lag-ACF/residual-CUSUM additions were a genuine, if
modest, win on their own (+0.0076) and *also* stack with BOCPD's
contribution (+0.0061 on top, similar magnitude to before) -- the two
sources of improvement are complementary, not overlapping. BOCPD's extra
posterior byproducts (MAP run-length position, entropy) added nothing beyond
the raw score -- the single scalar already captures what's useful.

## Ensemble rerun with the Finding-3 fix and peak-checkpoint S2-B

Code: `scripts/final_ensemble_v3.py`. Two independent fixes folded in at
once, both from the prediction-analysis follow-up (`docs/prediction_analysis.md`):

1. `rel_t`/`log1p(rel_t)` added as explicit XGBoost features (lets the tree
   discount BOCPD's known hazard-driven time creep -- see Finding 3 there):
   S1(ext)+BOCPD alone 0.5916 -> **0.5919**.
2. S2-B retrained with early-stopping/best-checkpoint saving added to
   `scripts/train_gru_v2.py` (previously used final-epoch weights). Also
   fixed a real performance bug found via `py-spy` along the way:
   `model_gru/dataset.py`'s `SeriesDataset` was recomputing
   `historical_stats`/`batch_online_features` from scratch in `__getitem__`
   on *every* epoch instead of once per series -- a full retrain had been
   stuck for 75+ minutes without finishing even epoch 1. Fixed by
   precomputing every item once in `__init__`; epochs then took ~21s each.
   Peak checkpoint: epoch 10, **TS-AUC=0.5793** (up from the old
   final-epoch weights' 0.5659).

| alpha (S1+BOCPD+rel_t weight) | TS-AUC |
|---|---|
| 0.0 (S2-B alone, peak) | 0.5793 |
| 0.5 | 0.5963 |
| **0.7** | **0.5976 -- new project best** |
| 0.8 | 0.5967 |
| 1.0 (S1+BOCPD+rel_t alone) | 0.5919 |

**Current overall project best: 0.5976.** S2-B's contribution on top of
S1+BOCPD+rel_t is now +0.0057 (vs. +0.0043 with the old final-epoch
weights) -- consistent with the peak checkpoint being a genuinely better,
not just differently-calibrated, model.

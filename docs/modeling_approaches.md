# Top 2 Modeling Approaches — ADIA Structural Break 2026

Status as of 2026-09-11: `model/` currently implements an early, unstructured
prototype that overlaps with pieces of **Solution 1** below (expanding/rolling
moments, a CUSUM statistic, a KS-style distributional comparison, ACF drift,
tail-exceedance rate — see [`pipeline_v1.md`](pipeline_v1.md)). It has **not**
been organized into the clean ablation ladder (S1-A…S1-G) this doc specifies,
and uses `HistGradientBoostingClassifier` rather than XGBoost/LightGBM. Treat
the current `model/features.py` as a rough down payment on S1-A/B/C(partial)/
D(partial)/E, to be refactored into the structure below rather than restarted
from scratch. **Solution 2 (the GRU-based approach) has no code yet.**

This doc is the technical roadmap for Weeks 2–3 of
[`executive_plan.md`](executive_plan.md); that file's week-by-week plan should
be read as "implement this document," not as a separate parallel plan.

## Problem setup (recap)

Each series: a historical segment (length ~1,000–5,000, guaranteed break-free)
followed by an online segment (length ~10–1,000) revealed one point at a time.
A permanent structural break may occur anywhere in the online segment, or not
at all, affecting mean, variance, distributional shape, and/or dependence
structure. At each online step `t`, output a score in `[0,1]`: cumulative
confidence a break has already occurred. Scored by Time-Stratified AUC — a
cross-sectional AUC at each `t`, weighted and averaged — so **ranking series
against each other at fixed `t` matters more than calibration**.

**Non-negotiable validation rule**: never expose future online observations
when generating the prediction at time `t`. (`scripts/local_harness.py`
already enforces this structurally via single-pass generators — extend it,
don't bypass it, for both solutions below.)

---

## Solution 1 — Online Statistical Feature Ensemble (Priority 1)

### Motivation

The 2025 edition's winning approaches leaned on statistical change features,
distributional distances, dependence features, CUSUM-style features, and tree
models/stacking. The adaptation for 2026's unknown-breakpoint, sequential-
reveal setting: **at every timestep, compare the known-clean historical
regime against multiple trailing windows of the online prefix seen so far**,
answering "does the recent online behavior look different enough from history
to believe a persistent break has already happened?"

### Architecture

```text
Historical segment H                    Online x_t
       |                                     |
Precompute baseline stats            rolling windows
(once per series)                    [4, 8, 16, 32, 64, 128, 256]
       |                                     |
       +---------- comparisons vs H ---------+
                        |
              multiscale feature vector
                        |
                XGBoost / LightGBM
                        |
                     score_t
```

Optionally, specialist models (location / scale / distribution / dependence /
general) combined by weighted average first, then stacking with **out-of-fold**
predictions only (never train a meta-model on first-level predictions from
models trained on the same rows/series).

### Historical preprocessing (once per series)

- **Basic moments**: mean, std, var, median, MAD, IQR, skew, kurtosis.
- **Quantiles**: q01/05/10/25/50/75/90/95/99.
- **Dependence**: ACF at lags 1/2/3/5/10/20; optionally PACF, var/mean-abs of
  first differences, second-difference stats.
- **Distribution representation** for fast online comparison: empirical
  quantiles / ECDF (already have `HistoricalContext.sorted` +
  `HistoricalContext.cdf` in `model/features.py` — extend, don't replace).
- **Spectral/temporal** (optional, gate behind demonstrated CV value):
  spectral entropy, dominant-frequency energy, low/high-frequency power
  ratio, permutation/approximate entropy.

### Online multiscale windows

`WINDOWS = [4, 8, 16, 32, 64, 128, 256]` plus the full prefix `online[:t+1]`
— captures both abrupt recent changes and slow persistent drift. Missing
windows (early `t`) represented consistently (NaN + `window_available` flag,
or 0 as currently done — revisit which the tree model handles better).

### Feature families

- **A. Location**: `online_mean_w - hist_mean` (raw/abs/standardized via
  `z_{μ,w} = (μ_online,w - μ_H) / (σ_H/√w + ε)`), median/quantile/trimmed-mean
  shifts, Welch statistic.
- **B. Variance/scale**: std ratio (raw + log), MAD/IQR ratio, Levene /
  Brown-Forsythe / Fligner-Killeen statistics. Guard against near-zero
  historical variance.
- **C. Distribution shape**: Wasserstein distance, KS statistic (have a
  version of this — `ks_stat` in `model/features.py`, currently window=50
  only, not multiscale), Jensen-Shannon / Hellinger (histogram-based),
  quantile displacement (mean/max/weighted abs quantile diff) — likely more
  stable than density estimates for small windows.
- **D. Dependence/ACF change**: `online_acf_lag_k - hist_acf_lag_k` for
  multiple lags (have lag-1 only via `acf1_drift` — extend to lags 2/3/5/10),
  sum/max abs ACF difference, `std(diff(x))` / `mean(abs(diff(x)))` vs
  historical.
- **E. Sequential change statistics** (important): two-sided CUSUM (have a
  version — extend to try several drift values `k`, add
  `cusum / sqrt(t)` normalization, running-max CUSUM), Page-Hinkley,
  optionally a likelihood-ratio feature (historical params vs recent-window
  params under a simple parametric assumption).
- **F. Forecast residuals**: fit a cheap model (historical mean, or AR(1)) on
  the historical segment only; online, track rolling residual mean/var/abs,
  residual CUSUM, residual autocorrelation. Don't refit per step.

### Feature dynamics

Don't feed only levels — include `feature_t - feature_{t-1}`, running max,
EWMA, so the model can distinguish a one-off spike from growing persistent
evidence.

### Modeling

- Start with XGBoost as primary baseline; LightGBM and RF/ExtraTrees as
  diversity models for a later ensemble.
- Rows: `(series_id, t) -> feature_vector -> y_t`, `y_t = 1 if tau <= t else 0`
  (`0` throughout for no-break series) — matches what `model/structural_break.py`
  already builds.
- **Validation splits by `series_id`, never by row** (already true in
  `scripts/local_harness.py` via `GroupShuffleSplit`) — rows from the same
  series are highly correlated.
- Training-set size: millions of `(series, t)` rows: consider not training on
  every timestep — keep all timesteps near the breakpoint, subsample early
  negatives and long-after-break positives, retain multiple horizons. Always
  **validate** on every timestep the official scorer would use, regardless of
  train-time subsampling.
- Objective: start with plain binary logistic / BCE — even though TS-AUC is
  ranking-based, tree models under logistic loss tend to already rank well.
  Ranking-oriented training is Solution 2's territory (and a later ablation
  here too, see S1 ablations).

### Specialist ensemble (after one general model works)

Location / scale / distribution / dependence specialists (feature subsets per
family above) + a general (all-features) model, combined by weighted average
first; stacking only with out-of-fold predictions.

### Required ablations (run in order, log each)

```text
S1-A: basic mean/std + XGBoost
S1-B: + multiscale windows
S1-C: + distribution distances
S1-D: + dependence features
S1-E: + sequential CUSUM/Page-Hinkley
S1-F: + residual/forecast features
S1-G: specialist ensemble
```

This tells us where performance actually comes from — don't skip straight to
S1-G. (Current `model/features.py` is roughly a messy S1-A+partial-C+partial-D+
partial-E blend; the permutation-importance check on 2026-09-10/11 already
showed 2 of those ad hoc features — `hist_skew`, `hist_acf1` as a raw value —
were net-negative, which is exactly the kind of finding this ablation ladder
is meant to catch systematically instead of by accident.)

---

## Solution 2 — Historical Encoder + Causal Sequence Detector (Priority 2)

### Motivation

Instead of hand-designing every baseline comparison, learn a representation
of what this series' clean historical regime looks like, then run a strictly
causal sequence model over the online points that accumulates evidence for
change.

### Architecture

```text
Historical sequence H                Online x_t -> online features
        |                                        |
 historical encoder                        causal GRU  <---+
        |                                        |         |
 baseline embedding z_H  ----------------->  hidden h_t ----+ (persists)
        |                                        |
 explicit historical stats  ---> c_H = [z_H, s_H]  (concat every step, and/or
                                                     init h_0 = MLP(c_H))
                                                 |
                                            break logit a_t
                                                 |
                                              score_t
```

Recommended first version: historical encoder + explicit historical stats +
online multiscale features + GRU (don't rely solely on a learned embedding
from the start).

### Historical encoder

First architecture: 1D temporal CNN → pooling (concat avg+max) → MLP →
embedding (64–128 dims). Cheaper than running a GRU over up to 5,000 historical
points. Second experiment: small GRU over downsampled/chunked history.
Avoid large Transformers initially. **Computed once per series** (this is the
one place bidirectional/non-causal processing is fine — the entire historical
segment is given up front before monitoring starts; only the *online* segment
must stay strictly causal).

Optional: chunk history into fixed-size blocks (e.g. 64 points) → local CNN
encoder per chunk → mean/attention pooling → `z_H`. Handles the 1,000–5,000
length range more gracefully than a single fixed-size input.

Always concatenate the learned embedding with explicit stats (`s_H`: mean,
std, median, IQR, skew, kurtosis, selected ACF lags, diff variance, selected
quantiles) — safer than expecting the encoder to rediscover simple statistics
from scratch. `c_H = [z_H, s_H]`.

### Online input vector (per step)

`x_t`, standardized `x_t` vs history, `x_t - hist_mean`, `|x_t - hist_mean|`,
first difference + abs first difference, running online mean-shift/variance-
ratio, short-window (e.g. `[4, 8, 16, 32, 64]`) mean/variance shift. Lighter
than Solution 1's full feature set — the GRU can learn interactions itself.

### Causal GRU + output head

`h_t = GRU(v_t, h_{t-1})`, `v_t = [online_t, c_H]` (concatenate context every
step — simplest, do first) and/or `h_0 = MLP(c_H)` (initialize hidden state
from history — "monitoring begins from a baseline-regime state"). First
output head: unconstrained `s_t = σ(W h_t + b)` — confidence can rise *and*
fall, which may matter since TS-AUC is hurt by a false alarm that can't be
retracted.

### Monotonicity variants — compare, don't assume

The ground-truth label sequence is monotonic (`0,0,...,0,1,1,...,1`), but
TS-AUC scores each `t` independently, so a false alarm early on could damage
every subsequent timestep's ranking if the model can't walk it back. Test:

1. **Unconstrained**: `p_t = σ(a_t)`, free to move either direction. Baseline.
2. **Soft monotonicity penalty**: add `L_mono = Σ_t max(0, p_{t-1} - p_t)` to
   the loss (`L = L_BCE + λ_mono · L_mono`), sweep small `λ_mono`. Encourages
   without forcing.
3. **Hazard-based cumulative probability**: predict instantaneous hazard
   `q_t = σ(a_t) ≈ P(τ=t | τ≥t, obs so far)`, accumulate via log-survival for
   numerical stability: `log S_t = Σ_j log(1 - q_j)`, `p_t = 1 - exp(log S_t)`.
   Guarantees `p_t ≥ p_{t-1}` by construction, no penalty needed. Online
   update: `survival_t = survival_{t-1} * (1 - q_t); p_t = 1 - survival_t`.

**H5/H6 below are exactly "which of these wins" — settle empirically, the doc
author explicitly does not want strict monotonicity assumed a priori.**

### Losses

- **BCE** (masked for series shorter than the batch's max length):
  `L_BCE = -Σ_t [y_t log p_t + (1-y_t) log(1-p_t)]`.
- **Within-timestep pairwise ranking loss** (aligned with how TS-AUC actually
  scores): sample a positive series `i` and negative series `j` **at the same
  `t`** (never cross-`t` pairs — the metric never compares across `t`),
  `L_rank = log(1 + exp(-(a_i,t - a_j,t)))` on pre-sigmoid logits.
  `L = L_BCE + λ_rank · L_rank` (+ `λ_mono · L_mono` optionally).
- **Breakpoint-focused weighting** (after a plain baseline exists): upweight
  the first few post-break steps to reward fast detection; select any such
  weighting by validation TS-AUC, never by BCE.

### Streaming inference (must stay cheap)

```python
context = historical_encoder(history)   # once per series
hidden = initialize_hidden(context)
for x_t in stream:
    online_features = update_features(x_t)   # incremental, O(1)/O(window)
    hidden = gru_step(online_features, hidden)
    score = prediction_head(hidden)
    output(score)
```
Historical encoding computed once; GRU hidden state persists; rolling stats
update incrementally; never recompute the full prefix per step — same
discipline as `model/features.py`'s `IncrementalFeaturizer` today.

### Sizing (start small — only thousands of independent series)

CNN encoder channels 16→32→64, embedding 64–128; explicit history features
~20–50; online feature vector ~20–60; GRU 1–2 layers, hidden 64–128; MLP head
→32→1. Per-series overfitting is a real risk with only ~10k independent
series (row count is inflated by timestep expansion, not real independence).

### Optional: self-supervised historical encoder pretraining (later, not Phase 1)

Since the historical segment is guaranteed clean, it's free self-supervised
signal: next-step prediction, masked reconstruction, or contrastive window
learning (two windows from the same series' history should embed similarly;
other series are negatives). Only pursue if the directly-supervised encoder
plateaus.

### Required ablations

```text
S2-A: explicit history statistics + GRU, no learned historical encoder
S2-B: historical CNN encoder + GRU
S2-C: historical CNN + explicit historical statistics + GRU
S2-D: + multiscale online statistics
S2-E: unconstrained probability
S2-F: soft monotonicity
S2-G: hazard cumulative probability
S2-H: BCE + within-time ranking loss
```
This settles whether the learned encoder earns its complexity over explicit
stats alone (H3), and which of unconstrained/soft/hazard scoring wins (H5/H6)
— on the **same** architecture, not confounded with other changes.

---

## Validation protocol (applies to both solutions)

- **Split by whole series** (`GroupKFold`/`GroupShuffleSplit` by `id`, already
  what `scripts/local_harness.py` does), ideally stratified by break/no-break
  and roughly by break location.
- **Simulate real online inference** exactly: observe `x_1` → predict → observe
  `x_2` → predict → ... No future data may enter rolling stats, sequence
  state, normalization, features, or predictions — enforced structurally, not
  just by convention (single-pass generators, as today).
- **Use the official/exact TS-AUC implementation**, not an approximation
  (already implemented in `scripts/local_harness.py::ts_auc`).
- **Report beyond the single overall number**: TS-AUC/AUC sliced by timestep
  range (`1–10, 11–25, 26–50, 51–100, 101–250, 251–500, 500+` — cross-reference
  against the weight-by-step distribution already computed in
  `eda_findings.md` §5), and by break delay / break type / break magnitude
  where derivable. Two models can share an overall TS-AUC with very different
  behavior — this is how you'd catch that.

### Diagnostics to compute for every model

- AUC relative to time-since-breakpoint (`0–2, 3–5, 6–10, 11–25, 26–50, 50+`
  points after break) — measures detection speed specifically.
- False-alarm behavior: score distribution over time for no-break series.
- Pre-break score behavior: does confidence creep up before the true break on
  break series (informative but shouldn't be mistaken for "detection")?
- Example score trajectories plotted against the true series and breakpoint —
  cheapest way to catch a pathological model.

### Accumulation-function experiment (applies to raw per-step evidence from
either solution)

Compare `r_t` (raw), `EWMA(r_t)`, running max, soft cumulative transform,
hazard accumulation. **Don't assume running max is good** — it permanently
preserves false positives, which is exactly what hurts TS-AUC's later-step
weight (recall EDA: steps 100–500 carry ~69% of total metric weight).

---

## Implementation order (don't build everything at once)

1. **Exp 1** — simple statistical tree baseline: mean/std/median/IQR diffs,
   windows 8/32/128, CUSUM, XGBoost. *(Superseded by the existing v1/v2
   prototype — revisit once refactored into the S1 ladder rather than redoing
   from scratch.)*
2. **Exp 2** — full multiscale XGBoost (S1-B through S1-E combined) = Solution
   1's real baseline.
3. **Exp 3** — simple neural detector: explicit historical stats + online
   features + GRU + unconstrained BCE. No learned encoder yet (S2-A).
4. **Exp 4** — add historical CNN encoder (S2-B/C), compare against Exp 3.
5. **Exp 5** — unconstrained vs soft-monotonic vs hazard, same architecture
   (S2-E/F/G).
6. **Exp 6** — add within-timestep ranking loss (S2-H).
7. **Exp 7** — ensemble best tree + best neural model, weight tuned on OOF
   predictions; try simple averaging before stacking.

## Ensemble

`s_t = α·s_t^tree + (1-α)·s_t^GRU`, `α` tuned entirely on out-of-fold
predictions, simple averaging tried before stacking. Rationale: trees likely
win on obvious/interpretable location/scale/distribution differences and
engineered dependence stats; the GRU potentially wins on subtle temporal
patterns, weak-evidence accumulation, and feature interactions/history-specific
representations it learns rather than has hand-fed. Worth combining only if
their errors are actually different — check this empirically (e.g. error
correlation on OOF predictions) before assuming the ensemble will help.

## Hypotheses to settle empirically (none are assumed true)

- **H1**: multiscale historical-vs-online statistical features are very
  competitive because the historical regime is guaranteed clean.
- **H2**: CUSUM-like sequential evidence adds value beyond static window
  comparisons.
- **H3**: a learned historical representation adds information beyond
  explicit historical statistics.
- **H4**: a causal GRU accumulates weak evidence more effectively than
  independent tree predictions.
- **H5**: strict monotonicity may hurt because false alarms can't be
  retracted.
- **H6**: soft monotonicity may beat strict hazard accumulation.
- **H7**: within-timestep pairwise ranking loss improves TS-AUC beyond BCE
  alone.
- **H8**: tree and neural models make different-enough errors that blending
  helps.

## Suggested code organization (target structure, migrate incrementally)

```text
src/
    data/               # loader.py, labels.py
    metrics/            # official_ts_auc.py
    features/           # historical.py, rolling.py, distribution.py, dependence.py, sequential.py
    models/             # xgb_detector.py, historical_encoder.py, gru_detector.py, hazard_head.py
    training/           # train_tree.py, train_neural.py, ranking_loss.py
    validation/         # streaming_runner.py, folds.py, diagnostics.py
    ensemble/           # blend.py, stack.py
experiments/            # one record per experiment (see below)
```

Current `model/` and `scripts/` are a smaller, flatter precursor to this;
migrate when Solution 1's ablation ladder work begins rather than as a
separate refactor task, to avoid rewriting code that's about to change shape
anyway.

## Required experiment logging

For every experiment (S1-* and S2-* ablations, and beyond), record: config,
fold, seed, features used, model params, overall TS-AUC, TS-AUC/AUC by
timestep-range diagnostics, runtime, and **out-of-fold predictions** (required
for any ensembling — never train a meta-model or tune a blend on predictions
from a model that saw those rows/series during its own training). Never
compare candidate models on leaderboard score alone — that burns weekly quota
and is a noisier, later signal than OOF TS-AUC.

## Priority

1. **Solution 1** (multiscale historical-vs-online statistical features +
   XGBoost + optional specialist ensemble) — strong precedent from the 2025
   edition, robust, interpretable, cheap. Build this out first/most.
2. **Solution 2** (historical encoder + explicit stats + causal GRU +
   unconstrained/soft/hazard scoring) — directly models 2026's streaming
   nature, learned evidence accumulation.

Likely strongest final submission: an ensemble of both, tuned on OOF
predictions — not either alone.

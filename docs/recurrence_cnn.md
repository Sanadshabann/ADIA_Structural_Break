# Research Stage 7: Cross-Recurrence CNN (2026-09-28/29)

**Question**: does cross-recurrence between the current causal state
trajectory and the series' guaranteed-clean historical state space carry
label-corrective information that SSA / ROCKET / complexity / the
statistical ensemble / S2 do not already contain?

**Answer: yes, modestly.** The best small blend into the 0.6316 ensemble
gains **+0.0017** (gate band "INTERESTING"). The corrections are
concentrated at break ages 0–128, including exactly where S2 helps. As a
**replacement for S2** it gives **S1 + CNN = 0.6331**, against 0.6316 for
S1 + S2.

## Representation and model (`stage7/cross_recurrence.py`)

- **States**: m=3 lag vectors, two channels.
  - Raw: history median/MAD scaling.
  - PIT: the existing AR(BIC) → EWMA → ECDF-PIT stream.
- **Rows**: R=64 reference states, evenly spaced over all valid history lag
  vectors. They are fixed per series and chosen without labels or online
  data.
- **Columns**: the most recent min(t+1, 64) states ending at online steps
  0..t, right-aligned. Missing columns are zero and flagged by a validity
  mask.
- **Scale σ**: the median distance between 2000 random pairs of historical
  states (per series, per channel).
- **Channels**: raw d/σ, raw exp(−½(d/σ)²), PIT d/σ, PIT similarity,
  validity mask. The image is 5 × 64 × 64, built on the GPU per batch and
  never materialised.
- **Causality check** (`selftest`): changing every online value after t by
  +7 leaves the image bit-identical. A hand-computed entry matches
  (|Δ| < 1e-4).
- **CNN**: 3 conv blocks (32/64/128, BatchNorm, ReLU, 2 max-pools), global
  average pooling, then a 32-unit MLP. **98k parameters**, image-only (no
  t input), plain BCE, bf16.
- **Sampling** (training only): 16 uniform online steps per series, plus 16
  steps in [τ−32, τ+128] for break series. Evaluation always uses complete
  validation trajectories.
- **Throughput**: 12.7k samples/s training, 2.1GB peak GPU memory.
- **Checkpoint selection**: a 10% holdout of train series, not the
  canonical validation set. The validation set is also where the pairwise
  gate is measured, so selecting epochs on it would bias the gate.
  Validation TS-AUC was logged every epoch for transparency.

A first design (`stage7/recurrence_cnn.py`) used the last 64 history points
as a fixed block shared by every sample of a series. It memorised series
identity (train BCE 0.44 → 0.18 while holdout TS-AUC fell 0.525 → 0.510)
and was abandoned.

## Training curve (15 epochs, OneCycle)

| Epoch | 0 | 1 | **2** | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Train BCE | .656 | .647 | .639 | .624 | .598 | .560 | .510 | .469 | .424 | .389 | .360 | .339 | .326 | .313 | .313 |
| Holdout | .580 | .433 | **.590** | .479 | .555 | .561 | .534 | .530 | .513 | .500 | .557 | .551 | .549 | .499 | .474 |
| Val | .566 | .481 | .555 | .484 | .524 | .542 | .516 | .529 | .538 | .500 | .539 | .533 | .538 | .488 | .502 |

- **Epochs 0–4 are unstable** (holdout swings across 0.5), which fits a
  weak content signal early in training.
- **Epochs 5+ overfit**: train BCE falls steadily while holdout declines.
  The per-series reference bank is fixed, which likely still allows some
  memorisation.
- **Selected checkpoint: epoch 2.** A better-regularised run (e.g. a
  randomly re-sampled reference bank per sample during training, fewer
  samples per series, dropout) is the obvious next lever.

## Gate results (validation, epoch-2 checkpoint)

**Standalone** it scores **0.5552**. Correlation with the stage-6 S1 is
0.447, with S2 0.423, and with the 0.6316 ensemble 0.451. That is very
low: the CNN's ranking is largely independent of everything else.

**Pairwise vs 0.6316**, blending as (1−a)·baseline + a·CNN:

| a | TS-AUC | Δ | fix | break | net | corrective eff |
|---|---|---|---|---|---|---|
| 0.05 | 0.6327 | +0.0011 | 0.01339 | 0.01229 | +0.00110 | 0.521 |
| **0.10** | **0.6333** | **+0.0017** | 0.02645 | 0.02475 | +0.00170 | 0.517 |
| 0.20 | 0.6324 | +0.0009 | 0.05044 | 0.04959 | +0.00085 | 0.504 |

This is a peaked curve: a real but small signal.

## Break-age diagnostics

AUC by break age (each bin's positives vs all same-step negatives):

| | 0–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129+ |
|---|---|---|---|---|---|---|---|
| old 0.6260 | 0.5282 | 0.5428 | 0.5459 | 0.5550 | 0.5831 | 0.6213 | 0.6675 |
| stage-6 S1 | 0.5238 | 0.5350 | 0.5380 | 0.5504 | 0.5837 | 0.6257 | 0.6785 |
| S2 | 0.5237 | 0.5330 | 0.5345 | 0.5419 | 0.5542 | 0.5712 | 0.6049 |
| ensemble 0.6316 | 0.5252 | 0.5366 | 0.5386 | 0.5507 | 0.5833 | 0.6249 | 0.6791 |
| recurrence CNN | 0.5189 | 0.5310 | 0.5351 | 0.5424 | 0.5723 | 0.5821 | 0.5456 |

Pairwise vs 0.6316 by break age, at a=0.10 (net / corrective eff):

| | 0–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129+ |
|---|---|---|---|---|---|---|---|
| net | +0.0064 | +0.0064 | +0.0058 | +0.0056 | +0.0064 | +0.0031 | −0.0017 |
| eff | 0.538 | 0.539 | 0.535 | 0.537 | 0.548 | 0.530 | 0.477 |

**The CNN is corrective at every break age up to 128 and harmful only on
mature breaks (129+).** Those are the most numerous pairs, which is why the
overall net is smaller than any per-age net below 129. Its value covers the
0–16 region where S2 helps and extends through 17–128, where S2 does not
help.

TS-AUC by relative time: CNN 0.4715 (steps 0–15, *inverted*), 0.5361
(16–63), 0.5751 (64–255), 0.5453 (256+).

## False alarms (Part I)

| | fa_nobreak | fa_prebreak |
|---|---|---|
| ensemble 0.6316 | 0.3664 | 0.4073 |
| recurrence CNN (standalone) | 0.4487 | 0.4477 |

Pairwise attributed to the negative side of each pair:

| a | no-break negatives: net / eff | pre-break negatives: net / eff |
|---|---|---|
| 0.05 | +0.0008 / 0.517 | +0.0017 / 0.529 |
| 0.10 | +0.0011 / 0.511 | +0.0030 / 0.527 |
| 0.20 | −0.0006 / 0.497 | +0.0038 / 0.517 |

- **In the blend it suppresses pre-break false alarms** and is neutral to
  slightly helpful on no-break series up to a=0.10. At a=0.20 it starts
  creating no-break false alarms.
- **It is noisier on long no-break prefixes.** The mean |Δscore| between
  consecutive steps on no-break series is 0.0119 for the CNN against 0.0049
  for the ensemble (2.4×). It reacts to transient geometry.

## Redundancy (Part J)

Pairwise net at a=0.10, restricted to pairs whose positive comes from:

| Series group | net | eff |
|---|---|---|
| series where stage-6 S1 **improved** over old S1 | −0.0021 | 0.479 |
| series where stage-6 S1 did **not** improve | **+0.0058** | **0.554** |

**Not redundant with SSA/ROCKET.** The CNN's value sits exactly on the
series the Stage-6 representations did not help.

## Component replacement (second-phase check)

Coarse weights only (`results/recurrence_cnn_replacement.json`):

| Stack | Weights | TS-AUC |
|---|---|---|
| stage-6 S1 only | | 0.6314 |
| A: S1 + S2 (current) | α=0.95 | 0.6316 |
| **B: S1 + CNN** | 0.90 / 0.10 | **0.6331** |
| C: S1 + S2 + CNN | 0.85 / 0.05 / 0.10 | 0.6333 |

**The recurrence CNN can replace S2** (+0.0015 over S1+S2). Keeping S2 as
well adds only +0.0002 more.

## Decision

- **Gate: INTERESTING** (+0.0017, in the +0.001 to +0.003 band). It shows
  positive correction exactly where S2 helps and beyond, low correlation
  with everything, and a positive fix/break asymmetry.
- **Not PROMOTE** (+0.003 not reached).
- **Allowed follow-ups** (the brief permits them now that the gate is
  passed), one at a time:
  1. Regularisation to fix the post-epoch-2 overfitting. This is not a
     representation change, and is likely the cheapest real gain.
  2. W=128.
  3. m=5.
  4. A within-online recurrence channel.
  5. Two-resolution (W=32 / W=128) towers.
- **Deployment cost**: this is a 98k-parameter CNN on a 5×64×64 image per
  step, and the image needs a 64×64 distance matrix per step. CPU per-point
  inference cost has not been measured. It must be timed before this can
  replace S2 in a streaming submission.

## Artifacts

- Validation predictions: `artifacts/recurrence_cnn_val_preds.parquet`
  (series_id, rel_t, target, recurrence_score, stage6_s1_score, s2_score,
  baseline_06316_score).
- Checkpoint: `stage7/cache/xrec_best.pt` (epoch 2).
- Training log: `stage7/cache/xrec_train_log.json`. The first attempt at
  writing it crashed on float32 JSON serialisation; that is fixed, but the
  log for this run was not written (the epoch table above is from stdout).
- Full metrics: `results/recurrence_cnn.json`.

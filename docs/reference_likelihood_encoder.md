# Research Stage 8: Amortized Reference-Conditioned Likelihood-Ratio Encoder (2026-09-29)

**Question**: can a network that learns to compare a causal online query
against the series' own clean history (a learned, amortized
log P(O|changed,H)/P(O|same,H)) add information the Stage-6 ensemble lacks?
It is pretrained on synthetic pseudo-tasks cut from clean histories and
fine-tuned on real labels.

**Answer so far: yes, and the gain comes entirely from the synthetic
pretraining.**
- **The step-4000 pretrained, fine-tuned model adds +0.0045 to the 0.6316
  ensemble.** It is corrective at every break age and positive in 4 of 5
  validation folds.
- **The same architecture trained from scratch on real labels adds
  −0.0002.**

## Implementation (`stage8/prep.py`, `stage8/model.py`, `stage8/gate.py`)

**Views** (4 channels):
- raw: history median/MAD scaling
- PIT: the exact `whitening/model.py` pipeline, re-run on the GPU
- log conditional scale
- a query/history flag

The GPU recomputation reproduces the stored raw and log-scale views to
about 5e-7 and the real online PIT stream exactly. For in-history segments
the PIT differs by one ECDF rank at most (max 0.12 at the extreme tails),
because a history point is ranked against its own ECDF entry and float32
vs float64 rounding can shift that by one. It affects SAME and CHANGED
tasks alike, so it is not a label cue. The real query path is verified
causal.

**Tokens**:
- 48 history reference windows (length 32, evenly spaced strictly before
  the boundary)
- 6 query tokens: TCN features pooled over the last {all available ≤128,
  8, 16, 32, 64, 128} query points, each valid only when that many points
  exist

**Model**: a shared causal dilated TCN (d=64, dilations 1/2/4/8), then 2
cross-attention blocks (Q attends to H, 4 heads, FFN 256), then masked
pooling to a 64-d embedding. The heads are BCE plus an auxiliary
break-strength regression. **158k params.**

**Synthetic tasks** (pretraining uses histories of non-validation series
only, no labels):
- **SAME**: a genuine later continuation inside clean history.
- **CHANGED**: the post-break part of the query is altered by one of 8
  families: mean shift, level ramp, scale, AR(1) re-filter, MA(1)
  re-filter, heavy tail, skew, sinusoid.
- **Hard positives (25% of CHANGED)**: a **cross-series splice** from a
  history-phenotype KNN neighbour (ACF 1/2/5, \|x\| ACF, kurtosis, skew),
  affine-matched to the series' own history mean/std.
- **Strength curriculum**: 30% easy / 40% moderate / 30% near-limit.
- **Hard negatives**: SAME snapshots the model scored in its top 10% are
  replayed as a quarter of the SAME tasks.
- **Altered views**: every synthetic alteration goes through the same
  whitening recursion as real data.

**Bug fixed before any result**: the first version drew both query length
and break age log-uniformly (median n about 16, age about 1–3). Most
CHANGED tasks then had 1–3 altered points, which is label noise:
pretraining stalled at loss above ln 2 and synthetic AUC about 0.49 even
for mean shifts. The fix was n log-uniform on [8, 256], age uniform on
[1, n], and lr 5e-4 (the 1e-3 OneCycle peak was also unstable).

**Checkpoint selection**: a 10% train-series holdout, the same one as
Stages 7/7.5. The canonical validation set is only used for the gate.

## Pretraining (4000 steps × 512 tasks ≈ 2M tasks, ~10 min)

| Step | Synthetic AUC | mean | ramp | scale | AR | MA | tail | skew | sine | splice | near-limit | **zero-shot real holdout TS-AUC** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 0.578 | 0.73 | 0.60 | 0.53 | 0.59 | 0.56 | 0.48 | 0.57 | 0.62 | 0.56 | 0.53 | 0.5895 |
| 2000 | 0.625 | 0.76 | 0.70 | 0.71 | 0.62 | 0.59 | 0.60 | 0.58 | 0.58 | 0.59 | 0.55 | **0.6124** |
| 3000 | 0.612 | 0.75 | 0.71 | 0.65 | 0.61 | 0.57 | 0.55 | 0.56 | 0.58 | 0.58 | 0.53 | 0.6113 |
| 4000 | **0.634** | 0.75 | 0.69 | 0.68 | 0.64 | 0.63 | 0.63 | 0.57 | 0.58 | 0.60 | 0.55 | 0.6106 |

**Zero-shot, with no real labels at all, the pretrained model reaches about
0.61 on real data**, close to the fully supervised 39-feature S1 (0.621).
Real transfer peaks around step 2000 while synthetic AUC keeps rising. That
fits later pretraining specialising to the generator distribution.

## Fine-tuning on real labels (identical data / sampling / optimizer / epochs)

Holdout TS-AUC by epoch (epoch −1 = zero-shot):

| Init | −1 | 0 | 1 | 2 | 3 | 4 | 5 | Best |
|---|---|---|---|---|---|---|---|---|
| step 4000 | 0.6106 | 0.6042 | 0.6088 | 0.6107 | **0.6144** | 0.6073 | 0.6082 | epoch 3, 0.6144 |
| scratch | | 0.5644 | 0.5875 | **0.6058** | 0.5944 | 0.5852 | 0.5870 | epoch 2, 0.6058 |

- **The step-4000 dip at epoch 0 (0.6106 → 0.6042) recovered** by epoch 2,
  so it was not catastrophic forgetting, and the conservative variant was
  not needed.
- **Scratch overfits much harder**: final train BCE 0.49 vs 0.58 for
  step-4000, and its holdout BCE rises from epoch 3.

## Gate (canonical validation set)

| Model | Val standalone | corr ens 0.6316 | corr stage-6 S1 | corr CNN | Blend vs 0.6316 a=.05 / .10 / .20 | Eff (a=.10) |
|---|---|---|---|---|---|---|
| **step-4000 + FT** | **0.6033** | 0.657 | 0.655 | 0.555 | +0.0029 / **+0.0045** / +0.0046 | 0.532 |
| scratch + FT | 0.5711 | 0.643 | 0.635 | 0.620 | −0.0000 / −0.0002 / −0.0017 | 0.498 |

The step-4000 + FT model against the (seed-unstable) 0.6333 ensemble:
+0.0028 / **+0.0040** / +0.0032 (0.6373 at a=0.10).

**Corrective efficiency by break age** (step-4000 + FT, a=0.10, vs
0.6316):

| Age | 0–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129+ |
|---|---|---|---|---|---|---|---|
| eff | 0.511 | 0.509 | 0.525 | 0.542 | **0.565** | 0.537 | 0.516 |

It is corrective at every age, including mature breaks where the
recurrence CNN was harmful.

**Fold stability** (5 series-level folds of validation, a=0.10): +0.0101 /
+0.0045 / +0.0056 / +0.0030 / −0.0003. That is **4/5 positive, mean
+0.0046** (a=0.20: +0.0115 / +0.0061 / +0.0048 / +0.0018 / −0.0019). It is
clearly more stable than the Stage-7 CNN (3/5, worst −0.0011). It is
still a **single fine-tuning seed**.

## Follow-up (user update: step 2000 vs 4000, scratch, zero-shot, seeds)

**Step-2000 regeneration is bit-exact.** Rerunning pretraining on the same
4000-step schedule and stopping at 2000 reproduces the original logs
exactly: step 1000 loss 0.66339606 / zero-shot 0.58945; step 2000
zero-shot 0.61237. Checkpoints are now saved every 1000 steps.

**Holdout vs validation caveat for zero-shot.** Pretraining used the
*histories* of all non-validation series, including the 800 holdout
series. It used no labels and no online data, but the model had already
seen those exact clean histories as SAME examples. Zero-shot scores are
therefore inflated on the holdout: **0.6124 on the holdout vs 0.5646 on
validation** for step 2000. Validation histories were never pretrained on,
and neither will real test histories be, so **validation numbers are the
honest ones**. The ranking "step 2000 is the best zero-shot checkpoint"
came from the inflated holdout.

### Checkpoint table (validation set; blend = a·candidate into 0.6316)

| Checkpoint | Zero-shot holdout | Zero-shot val | Zero-shot blend a=.10 | Best FT epoch | FT holdout | FT val | FT corr ens | **FT blend a=.10** | FT folds + |
|---|---|---|---|---|---|---|---|---|---|
| step 1000 | 0.5895 | – | – | – | – | – | – | – | – |
| step 2000 | 0.6124 | 0.5646 | +0.0001 (eff 0.501) | 1 | 0.6163 | 0.6032 | 0.715 | +0.0013 (eff 0.514) | 3/5 |
| step 3000 | 0.6113 | – | – | – | – | – | – | – | – |
| step 4000, seed 0 | 0.6106 | 0.5645 | +0.0007 (eff 0.513) | 3 | 0.6144 | 0.6033 | 0.657 | **+0.0045** (eff 0.532) | 4/5 |
| step 4000, seed 1 | (same) | | | 4 | 0.6109 | 0.5923 | 0.605 | +0.0023 (eff 0.513) | 3/5 |
| scratch | – | – | – | 2 | 0.6058 | 0.5711 | 0.643 | −0.0002 (eff 0.498) | – |
| **avg(4k s0, 4k s1, 2k)** | | | | | | | | **+0.0033** | **5/5** |
| avg(4k s0, 4k s1) | | | | | | | | +0.0036 | 4/5 |

Fold deltas (a=0.10) for the 3-model average: +0.0095 / +0.0017 / +0.0021
/ +0.0041 / +0.0001. At a=0.20 the individual seeds start to hurt (seed 1
−0.0006), so **a≈0.10 is the right blend weight**.

**Zero-shot (step 2000) correlation** with the Stage-6 S1 is 0.155, with the
recurrence CNN 0.045, with S2 −0.054, and with the ensemble 0.144. It is
almost independent of everything, but as a blend it is coin-flip: it hurts
ages 0–32 (eff 0.47–0.48) and helps only 33–128.

### Answers to the update's primary questions

1. **Does step 2000 fine-tune better than step 4000?** No. Standalone is
   identical (0.6032 vs 0.6033), but step-2000 FT is more redundant with
   the ensemble (corr 0.715 vs 0.657) and adds a third as much (+0.0013 vs
   +0.0045). The more synthetically mature step-4000 representation stays
   more complementary after fine-tuning.
2. **Does any pretrained initialisation beat scratch?** Decisively yes.
   Scratch fine-tuning of the identical architecture scores val 0.5711 and
   adds −0.0002. Every pretrained fine-tune adds +0.0013 to +0.0045. **The
   entire gain is transferable representation learning from the synthetic
   tasks**, not ordinary supervised optimisation.
3. **Does fine-tuning raise standalone AUC without destroying
   complementarity?** It raises standalone (0.565 → 0.59–0.60) and raises
   correlation with the ensemble (0.14–0.22 → 0.61–0.72). That extra
   correlation is exactly what makes it *useful*: zero-shot predictions are
   complementary but not label-aligned (blend ≈ 0).
4. **Does zero-shot step 2000 already improve the ensemble?** No (+0.0001).
   Zero-shot step 4000: +0.0007.
5. **Which embedding helps trees most?** None helps the *ensemble*
   meaningfully (see the tree-feature table). The best (step-4000
   zero-shot) gives +0.0005. The scalar fine-tuned head blend (+0.0033)
   is the way to use Stage 8.

### Tree-feature test (`stage8/trees.py`)

The Stage-6 feature set (177 cols) plus the 64-d embedding goes into the
same learners, split and frozen weights as 0.6316. Only the embedding
columns change.

| Embedding | XGBoost | CatBoost | ExtraTrees | **Ensemble vs 0.6316** | Eff |
|---|---|---|---|---|---|
| step-4000 zero-shot | 0.6269 → 0.6296 (+0.0027) | 0.6274 → 0.6295 (+0.0021) | 0.6056 → 0.6136 (+0.0080) | **+0.0005** | 0.502 |
| step-2000 zero-shot | → 0.6312 (+0.0043) | → 0.6285 (+0.0011) | → 0.6103 (+0.0047) | **+0.0001** | 0.501 |
| fine-tuned (step 4000) | → 0.6184 (−0.0085) | → 0.6161 (−0.0113) | → 0.6184 (+0.0128) | **−0.0101** | 0.480 |

- **Individual learners improve but converge on the same information**, so
  the ensemble gains nothing.
- **The fine-tuned embedding is label-leaky on training rows** (it was
  fine-tuned on those labels), exactly as flagged in advance: XGBoost and
  CatBoost over-trust it. A fair test needs out-of-fold fine-tuned
  embeddings. That is not done, and is not worth doing given how little
  the clean zero-shot embeddings add.
- **Combining does not help.** The step-4000-embedding trees plus a 0.10
  FT-average blend give 0.6343, against 0.6349 for the plain 0.6316 plus
  FT-average, and one fold drops to −0.0065.

Operational: the first tree run (pandas concat/hstack, ~14GB peak) took
the WSL VM down again via Windows commit exhaustion. The rewrite fills
pre-allocated float32 train/val matrices one column block at a time
(~9GB peak). ExtraTrees `n_jobs` went from 28 to 8 and CatBoost threads
from 28 to 16. A free-commit guard kills the job below 1.5GB and stops the
queue.

## Recommendation (Stage 8 closed for the prototype)

**Deploy: 0.6316 ensemble × 0.90 + 0.10 × mean(step-4000 FT seed 0,
step-4000 FT seed 1, step-2000 FT) = 0.6349.** It is positive in 5/5
validation folds (+0.0095 / +0.0017 / +0.0021 / +0.0041 / +0.0001). This is
the first seed- and fold-stable gain since Stage 6.

**Port risks** (not yet measured):
1. **Per-point CPU inference cost of three RefLR models.** History tokens
   are computed once per series; per step there is a TCN over a 158-point
   window plus 2 cross-attention blocks over 6×48 tokens. This needs the
   same benchmark as the Stage-7.5 CNN (~3ms/pt). The TCN could be made
   incremental.
2. **Pretraining inside the platform's `train()`.** It is about 10 min on
   this GPU; the platform's hardware is unknown. The alternative is shipping
   pretrained/fine-tuned weights as model artefacts, if the rules allow it
   (to check in `Challenge_doc.md`).

## Pending (only if time allows after the port)

- Out-of-fold fine-tuned embeddings for a fair tree test.
- The ablations list from the brief (no hard negatives / no splice / raw
  only / PIT only / no cross-attention), which is only justified if Stage 8
  becomes a primary branch.
- More fine-tuning seeds for the head average.

## Stage 8.1: optimising the pretraining distribution (2026-09-29)

**Objective.** The post-fine-tuning ensemble gain, not synthetic or
zero-shot AUC. The architecture and fine-tuning procedure were frozen.

**Setup.**
- **Comparison unit.** Each variant uses **2 fine-tuning seeds (0, 1),
  averaged**, blended into the 0.6316 ensemble at a=0.10. Single seeds
  differ by ~0.002, so single-seed comparisons would be noise.
- **Reference.** The full generator (Stage 8), seeds 0,1: **+0.0036**.
- **Scripts.** `stage8/ablate_cmp.py`, `stage8/cmp_a.py`,
  `stage8/compare.py`.

**Selection fix found on the way.** Epoch −1 (zero-shot) was selectable on
the holdout, but pretraining sees the holdout series' histories, which
inflates zero-shot holdout scores. Seed 2 of the full generator picked it
(val 0.5645 = zero-shot). Epoch −1 is now logged but never selected.

### Replicating the full generator (step-4000 FT seeds)

| Seed | 0 | 1 | 3 |
|---|---|---|---|
| gain | +0.0045 | +0.0023 | +0.0030 |

The average of seeds 0,1,3 gives +0.0038 (5/5 folds), i.e. 0.6354.

### Generator ablations (remove one ingredient, re-pretrain, 2 FT seeds)

| Variant | 2-seed gain | Seeds | Eff | Reading |
|---|---|---|---|---|
| full (reference) | +0.0036 | +0.0045 / +0.0023 | 0.524 | |
| no near-limit strengths | +0.0005 | −0.0012 / +0.0018 | 0.504 | essential (fresh-break eff collapses to 0.47) |
| no cross-series splice | +0.0017 | +0.0025 / +0.0006 | 0.517 | important (mature ages 129+ drop to 0.48) |
| no AR/MA re-filter | +0.0020 | +0.0026 / +0.0012 | 0.521 | important (ages 9–32) |
| no mean/scale/ramp | +0.0026 | +0.0032 / +0.0012 | 0.522 | helpful |
| no heavy tail | +0.0044 | +0.0049 / +0.0038 | 0.540 | tail family slightly harmful |
| **no hard-negative replay** | **+0.0078** | **+0.0075 / +0.0078** | **0.566** | **the online replay was the problem** |

**The online hard-negative replay** re-fed a small, moving buffer of the
model's own top-scored clean snapshots as a quarter of all SAME tasks.
Without it, standalone val rises to **0.624** (above the 39-feature
supervised S1, 0.621) while correlation with the ensemble stays 0.67–0.69.

### Follow-ups on the no-replay base

- **Third seed**: +0.0068. The three seeds are +0.0075 / +0.0078 /
  +0.0068, and the 3-seed average is +0.0075 at a=0.10 (5/5 folds, worst
  +0.0053).
- **Blend weight.** The stronger model supports a larger weight
  (3-seed average):

  | a | 0.10 | 0.15 | 0.20 | **0.25** | 0.30 | 0.35 | 0.40 | 0.50 | 0.60 |
  |---|---|---|---|---|---|---|---|---|---|
  | gain | +0.0075 | +0.0098 | +0.0112 | **+0.0119** | +0.0122 | +0.0120 | +0.0115 | +0.0098 | +0.0074 |
  | worst fold | +0.0053 | +0.0068 | +0.0076 | +0.0074 | +0.0066 | +0.0052 | +0.0033 | −0.0014 | −0.0065 |

  The gain plateaus at a=0.25–0.35. **Recommended: a=0.25 → 0.6435**, just
  below the peak as a margin against choosing the weight on validation.
  Above about a=0.3, fresh-break (ages 0–8) efficiency drops below 0.5
  while mature ages gain.
- **Reweighted generator without replay** (no tail, splice ×1.6, AR/MA
  ×1.5, strength mix 20/35/45): **+0.0048** over 3 seeds (+0.0047 /
  +0.0051 / +0.0034), *worse* than plain no-replay. **The family-level
  ablation effects were measured with the harmful replay on and do not
  stack once it is off.** The original family mix stays best.
- **Time-stratified pairwise rank loss** (positive vs negative at the
  same step, softplus(−(s⁺−s⁻)), added to BCE) at λ=0.05: **+0.0039**
  (a=0.10) / +0.0070 (a=0.25), against +0.0078 / +0.0121 without it. Both
  seeds agree. **Killed quickly** per the brief; λ=0.1/0.2 were not run.
  The likely reason is that the ranking term aligns the model with what
  the ensemble already ranks correctly, and so erodes its complementary
  signal.
- **Static mined hard-negative pool.** 102,230 clean history snapshots
  were scored by the no-replay FT model; the top 10% (score ≥ 0.471, vs a
  median clean score of 0.289) were replayed as a quarter of SAME tasks,
  with online replay off. Result: **+0.0035** (a=0.10) / +0.0038 (a=0.25)
  vs +0.0078 / +0.0121. Both seeds agree (+0.0028 / +0.0033). **Hard
  negatives hurt in both forms**, online-replayed and statically mined.
  They appear to teach the model to suppress genuine-but-unusual clean
  variation, which erodes the corrective signal the ensemble needs.

### Stage 8.1 conclusion

The only change that helped was **removing** a component (hard-negative
replay, which nearly doubled the gain). Every *addition* hurt:
reweighting, the rank loss and a mined pool. The winning recipe is the
original Stage-8 generator family mix with **no hard negatives at all**,
plain BCE fine-tuning, 3 seeds averaged, and blend weight 0.25.

### CPU streaming cost (`stage8/bench.py`)

Single thread, one new point at a time, history tokens computed once per
series:

| | Median | p95 | p99 |
|---|---|---|---|
| per point | **1.42ms** | 1.73ms | 2.14ms |
| history tokens (once per series) | 61ms | | |

That is **about 2h per model for 5M points**, or about 6h for a 3-seed
average in one process. Parallel inference processes, or an incremental
TCN, would reduce it. Pretraining (~10 min GPU) and fine-tuning run
locally. Per `Challenge_doc.md`, pre-trained weights may be submitted
together with the training code ("No training" run option).

### Current best

**0.6435** = 0.75 × [stage-6 S1 (xgb .2 / cat .4 / ET .4) × 0.95 + S2 ×
0.05] + 0.25 × mean(no-replay Stage-8 FT seeds 0,1,2).
Checkpoints: `stage8/cache/ft_pre_no_hardneg{,_seed1,_seed2}.pt`.
Pretrained: `stage8/cache/pretrained_no_hardneg.pt`.

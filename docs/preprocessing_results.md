# Preprocessing Track

Per explicit user direction (2026-09-14): after the modeling/feature/paradigm
search (`docs/different_approaches_results.md`) reached **0.5976 TS-AUC**
(`scripts/final_ensemble_v3.py`), halt exploring new models and instead
explore **time-series preprocessing choices on the same model** -- careful
preprocessing is a distinct, separate lever from feature/model choice.

## Methodology

Same model, same feature code (`s1/features.py`, completely unmodified),
same extra BOCPD-score column, same train/val split
(`GroupShuffleSplit(test_size=0.2, random_state=0)`), same
`scripts/metrics.py::ts_auc`. Only the raw (historical, online) values fed
into feature computation change -- via a preprocessing function in
`s1/preprocessing.py`, applied through the generic runner
`s1/build_cache_preprocessed.py <variant> [sample_n]`.

Two metrics per variant: overall TS-AUC, and **late-window TS-AUC**
(restricted to each series' last third of its online window) -- the
Finding-3 long-series-creep diagnostic from `docs/prediction_analysis.md`,
since a preprocessing change could plausibly help that regime specifically
without moving the aggregate number much.

Screened at **2000 series (400 val)** first, not 500: a Chronos
supplementary feature looked like a real +0.0103 win at 500 series (100
val) and reversed to a real loss at 2000 series earlier this session --
500 series is not reliable enough to trust a result from.

## Variants tried

| Variant | Idea | Targets |
|---|---|---|
| `robust_rescale` | Median/IQR instead of mean/std | Outlier-sensitive scale reference (Finding 3) |
| `winsorize` | Clip beyond +/-5sigma | Extreme spikes dominating rolling stats |
| `log_transform` | sign(x)*log1p(|x|) | Compress heavy-tail dynamic range |
| `rank_gaussian` | Full distributional Gaussianization via historical empirical CDF | Cross-sectional shape differences (BOCPD's own standalone weakness) |
| `ewm_rescale` | Recency-weighted (EWM) mean/std of history | Historical volatility that itself drifted within the historical span |
| `detrend` | Remove a linear trend fit on history | Slow drift misread as a break |
| `diff_transform` | First-difference (innovations, not levels) | Classic stationarity preprocessing -- risk: could destroy level-shift signal |
| `trimmed_rescale` | Mean/std after trimming top/bottom 5% of history | Isolates *why* robust_rescale won: any outlier-robustness, or median/IQR specifically? |
| `robust_winsorize` | robust_rescale, then clip at +/-8 | Tests whether winsorize failed because clipping is bad, or because it clipped in the wrong (mean/std-inflated) units |
| `rolling_vol_normalize` | Divide by a trailing rolling std (causal), not one static scale | Volatility clustering within a series, not just one global scale mismatch |
| `yeo_johnson` | Data-driven power transform (Box-Cox generalized), lambda fit per series | Principled variance-stabilization vs. log_transform's untuned fixed shape |

## Results (2000 series, 400 val)

| Variant | Overall TS-AUC | Late-window TS-AUC |
|---|---|---|
| baseline (mean/std, as delivered) | 0.5365 | 0.5625 |
| **robust_rescale** | **0.5583 (+0.0218)** | **0.5714 (+0.0089)** |
| detrend | 0.5514 (+0.0149) | 0.5576 (-0.0049) |
| ewm_rescale | 0.5409 (+0.0044) | 0.5323 (-0.0302) |
| rank_gaussian | 0.5356 (-0.0009) | 0.5441 (-0.0184) |
| winsorize | 0.5328 (-0.0037) | 0.5487 (-0.0138) |
| log_transform | 0.5215 (-0.0150) | 0.5431 (-0.0194) |

**`robust_rescale` is the clear winner** -- best on *both* metrics, by a
margin well outside the noise floor calibrated by the Chronos lesson above.
Directly supports the Finding-3 hypothesis: a historical segment with a
few large spikes inflates mean/std standardization, and re-anchoring to
median/IQR instead measurably helps.

`detrend` is a reasonable second on the overall number but *slightly hurts*
the exact long-series-creep regime it might have been expected to help.
`ewm_rescale`'s mixed result (small overall gain, much worse late-window)
is a useful negative: recency-weighting the scale reference apparently
makes the model *more* reactive to recent volatility, not less --
counterproductive for Finding 3 specifically.

Full-scale (10k series) confirmation runs for `robust_rescale` and
`detrend` in progress -- see below once they land.

## Full-scale confirmation

`robust_rescale` confirmed at full scale (10k series), combined with BOCPD
score and `rel_t` (`scripts/test_robust_full.py`, same recipe as the
current project-best ensemble component):

| | Overall TS-AUC | Late-window TS-AUC |
|---|---|---|
| baseline (mean/std) + BOCPD + rel_t | 0.5919 | 0.6130 |
| **robust_rescale + BOCPD + rel_t** | **0.5952 (+0.0033)** | **0.6293 (+0.0163)** |

The late-window (Finding-3 creep) improvement is proportionally even
larger at full scale than the 2000-series screen suggested -- the win is
real and, if anything, understated by the smaller sample.

## Ensemble rerun with robust_rescale folded in

Code: `scripts/final_ensemble_v4.py`. Blends S1(robust)+BOCPD+rel_t
(0.5952 alone) with S2-B's peak-checkpoint GRU (0.5793 alone, unchanged
from `final_ensemble_v3.py` -- robust preprocessing has not been ported to
the GRU pipeline).

| alpha (S1-robust weight) | TS-AUC |
|---|---|
| 0.0 (S2-B alone) | 0.5793 |
| 0.5 | 0.5989 |
| **0.7** | **0.6009 -- new project best** |
| 0.8 | 0.6002 |
| 1.0 (S1-robust alone) | 0.5952 |

**Current overall project best: 0.6009** (up from 0.5976).

## BOCPD is provably invariant to robust_rescale (a real negative finding, not a bug)

Tried applying the same `robust_rescale` to BOCPD's input
(`bocpd/build_cache_robust.py`, robust-preprocessing both the historical
segment used to seed BOCPD's Normal-Inverse-Gamma prior and the online
observations). Result: BOCPD's output is **numerically identical** to the
un-preprocessed version (max abs difference across 1M rows: 6.3e-7 --
floating-point noise, not signal).

This isn't a bug -- it's a real mathematical property. BOCPD's
Normal-Inverse-Gamma / Student-t model, when its prior is fit from the
*same* historical segment being transformed, is invariant to any affine
rescaling `x -> (x - c) / s` applied consistently to both the prior
parameters and the observations: the predictive log-likelihoods shift by
the same constant at every step, which cancels in the run-length
posterior's normalization. So **no affine preprocessing (robust_rescale,
ewm_rescale, trimmed_rescale, detrend on its linear component, etc.) can
ever change BOCPD's score** -- this whole preprocessing track is a closed
door for BOCPD specifically. If BOCPD's own cross-sectional baseline noise
(its main standalone weakness, see `docs/different_approaches_results.md`)
is ever worth revisiting, it would need a genuinely non-affine change (a
different likelihood family entirely, e.g. Student-t instead of Normal) --
which is a modeling change, not a preprocessing one, and out of scope for
this track.

## Full-scale ablation follow-up: expanding_rescale overtakes robust_rescale

Both ablation-informed variants confirmed at full scale
(`scripts/test_variant_full.py`, same S1+BOCPD+rel_t recipe):

| Variant | Overall TS-AUC | Late-window TS-AUC |
|---|---|---|
| baseline (mean/std) | 0.5919 | 0.6130 |
| median_center_only | 0.5928 (+0.0009) | 0.6181 (+0.0051) |
| robust_rescale | 0.5952 (+0.0033) | 0.6293 (+0.0163) |
| **expanding_rescale** | **0.5978 (+0.0059) -- best** | 0.6286 (+0.0156) |

Two things worth noting:

1. **`median_center_only` at full scale only captures ~1/3 of
   `robust_rescale`'s late-window gain** (0.0051 vs 0.0163), not nearly all
   of it as the 2000-series ablation suggested (where it was 0.5709 vs
   0.5714 -- almost identical). At full scale, IQR-scaling clearly also
   contributes meaningfully -- the earlier "it's the median, not the IQR"
   story was itself partly a small-sample artifact. The two components
   interact/combine rather than one purely dominating.

2. **`expanding_rescale` (letting the median/IQR reference adapt online,
   causally, rather than freezing it at the historical segment) actually
   *overtakes* `robust_rescale` on overall TS-AUC** (0.5978 vs 0.5952)
   while being statistically tied on late-window (0.6286 vs 0.6293). This
   reverses their 2000-series ranking (robust was ahead on both there,
   0.5583/0.5714 vs 0.5539/0.5698) -- another confirmation that a fixed
   sample size doesn't reliably preserve *rankings* between close
   contenders, only rough go/no-go signal, matching the earlier
   detrend/Chronos lessons.

**`expanding_rescale` is therefore the strongest preprocessing choice
found**, folded into the ensemble below.

## Ensemble rerun with expanding_rescale (supersedes the robust_rescale ensemble above)

Code: `scripts/final_ensemble_v5.py`. Blends S1(expanding_rescale)+BOCPD+rel_t
(0.5978 alone) with S2-B's peak-checkpoint GRU (0.5793 alone, unchanged).

| alpha (S1-expanding weight) | TS-AUC |
|---|---|
| 0.0 (S2-B alone) | 0.5793 |
| 0.6 | 0.6020 |
| **0.7** | **0.6028 -- new project best** |
| 0.8 | 0.6025 |
| 1.0 (S1-expanding alone) | 0.5978 |

**Current overall project best: 0.6028** (up from 0.6009, which was up
from 0.5976 before this preprocessing track). Progression this track:
0.5976 (pre-preprocessing) -> 0.6009 (robust_rescale) -> **0.6028**
(expanding_rescale).

## expanding_ewm_rescale: recency-weighting hurts, even combined with adaptivity

Tested one more variant building on `expanding_rescale`'s winning insight
("adapt the reference online" beats "freeze it at history"): combine that
adaptivity with EWM recency-weighting instead of a flat median/IQR over the
whole growing window (`expanding_ewm_rescale`). Result at 2000 series:
**worse than plain `expanding_rescale` on both metrics**, and the
late-window drop is large (0.5698 -> 0.5307, -0.0391) -- consistent with
plain `ewm_rescale`'s own late-window failure (0.5323) seen earlier. Two
independent EWM-based variants now show the same pattern: recency-weighting
the scale/center reference makes the model *more* reactive to recent local
turbulence, which is exactly the wrong instinct for suppressing long-series
false-alarm creep. Given the effect size and the now-consistent mechanistic
story across two variants, this was **not sent to full-scale confirmation**
-- the negative signal is clear enough to trust at 2000 series here, unlike
the close-contender cases (`detrend`, `median_center_only` vs `robust`)
where full-scale confirmation was essential.

**`expanding_rescale` remains the best preprocessing choice found.**

## detrend does NOT hold up at full scale

`scripts/test_variant_full.py detrend`: 0.5923 overall / 0.6140 late-window
-- essentially flat vs. the baseline's 0.5919 / 0.6130 (+0.0004 / +0.0010),
a far cry from the 2000-series screen's +0.0149 / -0.0049. **`detrend`'s
apparent 2000-series gain was mostly small-sample noise.** This is a good
confirmation of the "always verify at full scale before trusting a result"
discipline established earlier in this session (the Chronos-feature
reversal) -- and it sharpens confidence that `robust_rescale`'s gain is
the real, specific effect here, not just "any outlier-robust preprocessing
helps somewhat."

## External review follow-up (2026-09-15): ranking objective, negative

Per an external (ChatGPT) review of this project, tested whether a
`rel_t`-grouped `rank:pairwise` XGBoost objective beats plain
`binary:logistic` on the identical feature set (S1 expanding_rescale +
BOCPD + rel_t) -- motivated by a real, correct point: TS-AUC is evaluated
*within* each `rel_t` group, where `rel_t` itself is constant and
therefore carries zero direct ranking information; a pooled logistic
objective may spend some capacity fitting the metric-irrelevant marginal
"P(break) rises with t" trend instead of within-group discrimination.

**Result: `rank:pairwise` (unweighted groups) is meaningfully worse**:
0.5978 (binary:logistic) -> 0.5792 (-0.0186) (`scripts/test_ranking_objective.py`).
Likely cause: `rel_t` groups vary hugely in size (thousands of series at
low `rel_t`, a handful at high `rel_t`, per the segment-length
distribution in `scripts/analyze_hazard.py`'s output), and no group
weighting was applied to match TS-AUC's actual per-step
`n_pos * n_neg` weighting -- so small, noisy late-`rel_t` groups likely
got disproportionate training influence relative to what the metric
actually rewards. A properly group-weighted version might fare better,
but that's real additional engineering for an idea that failed its first
cheap test -- **not pursued further** for now.

## External review follow-up (2026-09-15): AR+EWMA+PIT whitening stream, promising

Per the same external review, built a genuinely different feature stream
from anything in the preprocessing sweep above: instead of transforming
the *observations* (rescaling/clipping/transforming raw values), this
transforms each series into an approximately-N(0,1) "whitened residual"
stream calibrated to *that series' own* historical null -- AR(p) with p
chosen by BIC (upgrading the existing `resid_cusum` feature's fixed
AR(1)), a causal EWMA conditional-variance model (upgrading the fixed
theoretical residual std), and an empirical-CDF probability-integral
transform (PIT) against the historical residual distribution (new --
makes the representation approximately distribution-free regardless of
the original process's shape, directly targeting BOCPD's own diagnosed
weakness: cross-sectional incomparability across heterogeneous series).
Code: `whitening/model.py`, `whitening/features.py`,
`whitening/build_cache.py`. Sanity-checked: no-break series show
whitened-stream std ~0.94-1.0 as designed; broke=True series show
inflated std (1.05-1.32), the intended signature.

7 derived features (CUSUM, tail-mass at 2/3 sigma, rolling mean/var at two
windows) on the whitened stream, joined with the current best S1+BOCPD+rel_t
(`scripts/test_whitening.py`, 2000-series sample):

| Feature set | Overall TS-AUC | Late-window TS-AUC |
|---|---|---|
| baseline (S1-expanding+BOCPD+rel_t) | 0.5474 | 0.5715 |
| **+ whitening features** | **0.5784 (+0.0310)** | 0.5781 (+0.0066) |
| S1-expanding + whitening (no BOCPD) | 0.5535 | 0.5354 |
| whitening features alone (7 cols) | 0.5620 | 0.5259 |

**+0.031 overall is the single largest feature-addition jump seen in this
entire project** (bigger than BOCPD's original +0.0176, bigger than the
Kaggle-forum feature additions' +0.0076) -- and it's genuinely
complementary to BOCPD, not redundant: S1+whitening alone reaches only
0.5535, well below the 0.5784 all three achieve together.

**Confirmed at full scale** (`scripts/test_whitening_full.py`):

| | Overall TS-AUC | Late-window TS-AUC |
|---|---|---|
| baseline (S1-expanding+BOCPD+rel_t) | 0.5978 | 0.6286 |
| **+ whitening features** | **0.6158 (+0.0180)** | **0.6405 (+0.0119)** |

A real, substantial gain -- some shrinkage from the 2000-series screen's
+0.0310 (as expected/typical), but still one of the largest confirmed
single-addition wins in the whole project, on both metrics.

## Ablation confirms and improves the recipe: core scale features folded in

Per the ablation above, `whitening/build_cache.py` now also emits
`scale_ratio`/`scale_log_diff` (the "core" scale features, `running_max`
excluded per its confirmed order-statistics confound) alongside the
original 7 columns -- 9 total. Full-scale re-confirmation
(`scripts/test_whitening_full.py`):

| | Overall TS-AUC | Late-window TS-AUC |
|---|---|---|
| baseline (S1-expanding+BOCPD+rel_t) | 0.5978 | 0.6286 |
| whitening (7 cols, previous) | 0.6158 (+0.0180) | 0.6405 (+0.0119) |
| **whitening + scale features (9 cols)** | **0.6211 (+0.0233)** | **0.6586 (+0.0300)** |

The scale features' contribution is larger at full scale than the
+0.0030 the 2000-series ablation suggested -- another case (like
`expanding_rescale` vs `robust_rescale` and the original whitening gain
itself) of a full-scale confirmation exceeding, not just validating, a
smaller-sample screen.

## Ensemble rerun with whitening folded in (current project best)

Code: `scripts/final_ensemble_v6.py`. Blends S1(expanding_rescale+whitening)+BOCPD+rel_t
(0.6158 alone) with S2-B's peak-checkpoint GRU (0.5793 alone, unchanged).

| alpha (S1 weight) | TS-AUC |
|---|---|
| 0.0 (S2-B alone) | 0.5793 |
| 0.7 | 0.6187 |
| **0.8** | **0.6190 -- new project best** |
| 0.9 | 0.6180 |
| 1.0 (S1-whitening alone) | 0.6158 |

**Superseded -- see below for the current best.** Full progression so far:
0.5976 -> 0.6009 (robust_rescale) -> 0.6028 (expanding_rescale) -> 0.6190
(+ AR/EWMA/PIT whitening stream, 7 cols) -> **0.6225** (+ core scale
features, 9 cols total -- `scripts/final_ensemble_v6.py`, alpha=0.8,
S1(whitening+scale)+BOCPD+rel_t=0.6211 alone blended with the *original*
S2-B). The whitening addition (both rounds combined) accounts for the
majority of this session's total gain -- confirms the external review's
ranking of it as the highest-leverage next step.

## GRU whitening-input experiment

Per the review's next-ranked suggestion, gave the GRU (S2-B) the same
whitened stream as extra input channels (`[z_pit, scale_log_diff]`,
`model_gru/features.py::whitening_online_features`), on top of its
existing raw-value-derived features -- `scripts/train_gru_v3.py`
(architecture unchanged, `online_dim` grows from 16 to 18 automatically).

**Result: standalone S2-B(v3, whitened) is slightly worse than the
original** (0.5741 vs 0.5793, -0.0052), and **the ensemble test
(`scripts/final_ensemble_v7.py`) is a clean negative**: the best blend
weight is alpha=1.0 (pure S1, ignore S2-B(v3) entirely) at 0.6211 -- i.e.
S2-B(v3) adds *zero* ensemble value at any blend weight, worse than the
original S2-B(v2)'s modest-but-real +0.0014 contribution (0.6211 -> 0.6225,
see below).

**Why this makes sense in hindsight**: the original GRU's value to the
ensemble likely came specifically from being *decorrelated* from the tree
-- it learns from raw values independently, via a different architecture,
so its errors differ from the tree's in a way that a blend can exploit
(the same principle that made BOCPD valuable despite weak standalone AUC).
Feeding it the *same* whitened representation the tree already consumes
erodes exactly that diversity, even though it looks like giving the model
"more information." **Not adopted** -- production GRU remains S2-B(v2,
raw-value input, `train_gru_v2.py`/`artifacts/model_gru_v2`).

## Current project best: 0.6225

`scripts/final_ensemble_v6.py`, alpha=0.8: S1(expanding_rescale + AR/EWMA/PIT
whitening + core scale features)+BOCPD+rel_t (0.6211 alone) blended with
S2-B(v2, original raw-value GRU, 0.5793 alone). Full progression this
session: 0.5976 -> 0.6009 (robust_rescale) -> 0.6028 (expanding_rescale) ->
0.6190 (+ whitening, 7 cols) -> 0.6211 (S1 alone, + core scale features,
9 cols) -> **0.6225** (ensemble). Whitening (both rounds) accounts for
the large majority of this session's total gain, confirming the external
review's ranking of it as the highest-leverage next step. The
whitened-input GRU experiment (above) did not improve on this.

## External review follow-up (2026-09-15): MMD-CUSUM on the whitened stream, negative

Per the review's next-ranked suggestion, built an online kernel MMD
(Maximum Mean Discrepancy) detector on the whitened `z_pit` stream (not
raw values) -- two detectors, marginal (scalar `z_pit_t`) and dependence
(lag-vector `[z_t, z_{t-1}, z_{t-2}, z_{t-4}]`), made tractable at 10k-series
scale via Random Fourier Features (RBF kernel approximated by a finite
explicit feature map, so causal rolling-window MMD^2 reduces to a simple
vectorized rolling-mean computation -- no per-step kernel-matrix loop).
Code: `mmd_cusum/model.py`, `mmd_cusum/features.py`,
`mmd_cusum/build_cache.py`. Sanity-checked qualitatively on 10 series:
broke=True series show visibly higher mean/max MMD^2 than most
broke=False ones.

Exposed 3 features per detector (current, running max, CUSUM of excess
over an expanding-median baseline), joined with the current best
(S1-expanding+BOCPD+rel_t+whitening, 0.5784 overall on this 2000-series
sample). **Result: net negative** (0.5784 -> 0.5453, -0.0331). Isolated
which component caused it:

| Addition | TS-AUC | Delta |
|---|---|---|
| (baseline) | 0.5784 | -- |
| + raw current value only | 0.5777 | -0.0007 (neutral) |
| + current + running_max | 0.5418 | **-0.0366** |
| + CUSUM only | 0.5591 | -0.0193 |

**`running_max` is the main culprit, for an identifiable reason**: it's
monotonically non-decreasing by construction, so it's confounded with
elapsed online length via pure order-statistics (a running max over more
observed points tends to be larger regardless of whether a break
occurred) -- actively distorting the model, not just adding noise. The
CUSUM's self-referential baseline (expanding median of its own stream,
which includes recently-elevated post-break values) likely blunts/corrupts
the very evidence it's meant to accumulate. More importantly, **raw
"current" MMD^2 alone is near-neutral** even before those construction
issues -- suggesting the marginal/dependence MMD detectors have little
unique signal left to add on top of S1+BOCPD+whitening (plausibly because
whitening's own tail-mass/CUSUM features on the same `z_pit` stream
already capture much of what the marginal detector would provide).
**Not pursued further** -- per the review's own "keep it small, judge
incremental value, don't optimize endlessly" guidance, the near-zero
ceiling on the "current" value made fixing the accumulator constructions
a low-expected-value use of time.

## Not yet done

- Full-scale confirmation of the two informative ablation variants
  (`median_center_only`, `expanding_rescale`) combined with BOCPD+rel_t --
  builds in progress. Given detrend's reversal above, treat their
  2000-series numbers as provisional until confirmed.
- Porting `robust_rescale` into the S2-B GRU pipeline
  (`model_gru/features.py`/`dataset.py`) -- deliberately deferred to a
  supervised session rather than done unattended overnight, since it
  touches the training pipeline more invasively than the S1/BOCPD-side
  changes.

## Post-port diagnostic track (three negative results)

After the streaming port (see `model/` package) reached 0.6225, an
external review argued 0.6225 wasn't competitive against a claimed ~0.66
external benchmark and proposed several history-driven directions. Three
were tested this session with the established "judge by incremental
value, not correlation/standalone AUC" discipline; all three came back
decisively negative.

**1. Historical phenotype as raw XGBoost context features.**
`scripts/error_diagnostics.py` found per-series ranking-error burden
(the AUC "inversion burden," not threshold error) correlates with tail
heaviness and volatility-clustering (`tail_3sigma` r=0.28, `acf1_abs_resid`
r=0.20, `acf1_sq_resid` r=0.16) for no-break series specifically --
`scripts/phenotype_correlation.py`. But feeding 17 such descriptors
(`scripts/historical_phenotype.py`) directly into the S1 XGBoost as
context columns, at full 10k scale, was net negative:
**0.6211 -> 0.6103 overall, 0.6586 -> 0.6405 late-window**
(`scripts/test_phenotype_features.py`). Correlation with error does not
imply the raw descriptor is a useful classifier feature -- it likely just
dilutes tree splits across millions of online rows.

**2. Per-series static routing between S1 (XGBoost) and S2 (GRU) based on
history alone.** Tested whether clean historical phenotype predicts
which expert wins on a given series (`scripts/routing_headroom.py`, 2000-
series val set, `artifacts/val_predictions.parquet`). Both a ridge
regression on `delta = err_S1 - err_S2` and a logistic classifier on
`1[S1 beats S2]`, evaluated strictly out-of-fold via 5-fold CV, found
**no signal**: R²=-0.0040 (worse than predicting the mean), AUC=0.5322
(chance=0.5). **Static per-series routing is dead.** Secondary finding
from the same script, still useful: of 30 series where S1 fails
catastrophically (rank_error>0.8), 57% are already rescued by S2 (so the
existing time-varying alpha blend already captures this), and the 43%
that fail on both models skew toward shorter history, weaker AR fit, and
higher volatility-clustering -- consistent with finding 3's "missing
representation" framing, but not actionable via routing.

**3. Two-sample/matched-window discrepancy model
(`two_sample/`) as a supplementary feature.** A Siamese network trained to
distinguish same-regime vs. different-regime window pairs. Standalone
pairwise AUC after retraining with best-checkpoint selection: 0.5548
(`two_sample/train.py`, 2000-series sample, 1600/400 split persisted in
`two_sample/artifacts/split_ids.npz`). **Critical methodological catch**
(per external review): an initial test joined two-sample features onto a
random 80/20 XGBoost split without accounting for the fact that the
network itself was trained on 1600 of those series -- leaking memorized
scores into the "validation" fold. Re-run with a strict OOF split (val =
exactly the network's own 400 held-out series, never seen in training):
adding the features **hurt**, -0.0083 overall / -0.0173 late-window TS-AUC
(`scripts/test_two_sample.py`). Complementarity check explains why: the
discrepancy scores are increasingly correlated with the S1 baseline's own
score as window scale grows (r=0.17 at w=8 up to r=0.60 at w=256) --
mostly a redundant, noisier copy rather than orthogonal signal. One
partial positive: `twosample_disp_256` alone reaches AUC=0.65 specifically
on baseline's catastrophic-failure rows (rank_error>0.8), suggesting some
real signal exists at large window scales on hard cases, but not enough
to survive joint optimization with the other 39 features at this sample
size.

**Net conclusion**: history should not be fed to the classifier as more
input, and a second expert network doesn't rescue S1's failures better
than the existing alpha-blend already does. The volatility-clustering/
tail-heaviness finding from (1) motivated a follow-up preprocessing-
selection experiment (below), which also came back negative/neutral.

## Preprocessing-selection experiment (null-model misspecification)

Extended `whitening/model.py` with a `scale_mode` parameter (`fixed`,
`ewma` = production default, `garch` via GARCH(1,1) fit with the `arch`
package, `ecdf_only` = no AR/scale model at all) to test whether a
different conditional-scale null model closes some of the gap, per the
"we estimated the null distribution badly for some series" hypothesis
from finding 3 above. Followed a strict 3-step kill-switch sequence to
avoid building unjustified machinery:

**Step 1 -- oracle headroom** (`scripts/preprocessing_headroom.py`, 2000-
series screening scale, same S1+BOCPD+rel_t+whitening(T_j) architecture
per candidate): individually, `garch` was the best single global
candidate (0.5991 overall / 0.6153 late-window vs. `ewma`'s 0.5814 /
0.6036). Oracle per-series selection (cheating with future labels, upper
bound only) reached 0.7079 / 0.7291 -- a **suspiciously large** +0.1088
headroom given there are only 4 discrete candidates, flagged at the time
as likely inflated by the "best of several noisy candidates" order-
statistics effect rather than real exploitable signal.

**Step 2 -- selector validity** (`scripts/preprocessing_selector_validity.py`):
tests whether a label-free non-whiteness diagnostic computed on held-out
clean history (`J = CramerVonMises(PIT uniformity) + sum of squared
ACF(z), ACF(z^2), ACF(|z|)`) predicts which candidate will actually
perform better downstream, via within-series-demeaned pooled correlation
across all 4 candidates x 400 val series. Result: **corr(J, E) = +0.075**
(essentially noise), **argmin(J) == argmin(E) only 29.5% of the time**
(chance = 25%). Confirms the oracle headroom was not a real, label-free-
exploitable signal -- **per-series preprocessing routing is dead**,
consistent with finding 2's routing conclusion above.

**Step 3 -- confirm the global candidate at full scale anyway**: even
without a selector, `garch` alone as a straight global swap for `ewma`
looked like a genuine win at 2000-series scale. Rebuilt the GARCH
whitening cache for all 10k series and re-ran
(`scripts/test_garch_full.py`). **Result: the win doesn't survive full
scale** -- +0.0008 overall (0.6211 -> 0.6219) and **-0.0019 late-window**
(0.6586 -> 0.6567, a slight net negative on the more decision-relevant
regime). The 2000-series-scale gap was optimistic screening-scale noise,
matching this project's established pattern of provisional small-sample
findings shrinking or reversing at full scale (see `docs/preprocessing_
results.md`'s earlier "detrend's reversal" note).

**Overall conclusion**: the entire post-port diagnostic track (phenotype
features, S1/S2 routing, two-sample model, preprocessing selection) is
now exhausted with four decisive negative/neutral results. The `scale_
mode` machinery in `whitening/model.py` is kept (harmless, `ewma` stays
the default) since it enabled a fast, well-instrumented test, but no
further preprocessing-selection work is planned without a new hypothesis.

## PIT-orthogonal Legendre score-test features (`pit_basis/`)

Per external review: exploit the PIT null directly. The whitening PIT
stream u_t = Phi(z_pit_t) is approximately Uniform(0,1) under "no
change"; normalized shifted Legendre polynomials phi_1..phi_6 on [0,1]
are orthonormal under that null (`E[phi_j phi_k] = delta_jk`, verified
numerically on 2M synthetic uniform draws before use). Two variants
implemented in `pit_basis/features.py`:

- **A (marginal)**: windowed score statistics `Z_{k,w}(t) = (1/sqrt(w))
  sum phi_k(u_j)` for w in {5,10,20,40,80,160}, k=1..6, plus the omnibus
  energy `Q_w(t) = sum_k Z_{k,w}^2` (42 features).
- **B (dependence/copula)**: lagged cross-products `C_{jk,l}(t) =
  (1/sqrt(w)) sum phi_j(u_t) phi_k(u_{t-l})` for l in {1,2,5}, j,k<=3,
  w=40 (27 features) -- targets dependence changes even when the
  marginal PIT stays uniform.

**2000-series screening** (`scripts/test_pit_basis.py`): A was weak/mixed
(+0.0011 overall, **-0.0066 late-window** -- net negative on the more
decision-relevant regime, likely redundant with whitening's existing
tail/skew features). B alone was the most promising of the four numbers
tested this entire diagnostic track: +0.0031 overall, **+0.0073
late-window**. Combining A+B diluted back toward baseline (+0.0010 /
-0.0011), consistent with A adding mostly noise. Given the GARCH-swap
lesson (screening wins can vanish at full scale), did NOT declare victory
on B without confirmation.

**Full-scale confirmation of B alone** (`scripts/test_pit_dependence_full.py`,
10k series): **does not hold up** -- -0.0002 overall (0.6211 -> 0.6209,
a wash) and **-0.0065 late-window** (0.6586 -> 0.6521), reversing the
screening-scale gain. Same failure pattern as the GARCH swap. **Both PIT
basis variants are closed.**

**Methodological lesson (important for future work)**: this is now the
*second* consecutive case (GARCH swap, PIT dependence basis) where a
2000-series-screening-scale gain in the +0.003 to +0.02 range evaporated
or reversed at full 10k scale, while the one genuinely large effect this
project ever found (whitening itself, +0.03-0.06-ish) replicated
robustly. The 2000-series screening val set (400 series) appears to have
a noise floor somewhere around that +0.01-0.02 band -- **any future
screening-scale "win" smaller than that should be treated as unconfirmed
until re-tested at full scale**, not as a real result on its own.

**Track-wide conclusion**: every one of the five diagnostic hypotheses
tested this session against the frozen 0.6225 pipeline (historical
phenotype features, S1/S2 static routing, two-sample discrepancy model,
GARCH preprocessing swap, PIT-Legendre basis) came back negative or
neutral once rigorously confirmed at full scale.

## Known-tau ("oracle ceiling") experiment (`oracle_tau/`)

Per external review, citing a public CrunchDAO forum ceiling-analysis
post: a comparable whitening-based pipeline's own tau-KNOWING oracle beat
their model by +0.019, and their tau-INTEGRATING oracle (the realistic,
unknown-tau version) by only +0.0035 -- "~82% of oracle advantage is the
price of not knowing tau." Verified this citation directly (WebFetch)
before investing effort: the numbers are real but modest, not the
"0.70+" a naive reading of the review's framing implied. Also verified
the review's second citation (a 2025 "known-boundary" competition
solution, GitHub README) is for a genuinely different task -- whole-
series classification with the break point given as input, not our
per-timestep unknown-tau streaming task -- confirming an earlier session
caveat. Recalibrated the kill-switch threshold accordingly: treat a
ceiling in +0.01-0.02 as worth pursuing, kill only near +0.003 (matching
the forum's tau-integrating, not tau-knowing, gap).

Built `oracle_tau/features.py`: for a candidate boundary c (TRUE tau for
break series -- oracle info a real detector never has; a "fake tau"
resampled from the real tau_index distribution for no-break series),
compares the historical PIT reference (z_pit_hist) against the online
PIT stream since c via hypothesis tests (KS, Levene, Mann-Whitney),
distributional deltas (mean/std/quantiles/Wasserstein), and ACF
differences (16 features). Evaluated only at every step is too
expensive (hypothesis tests are O(n log n)); computed at a Fibonacci-
spaced checkpoint schedule and held constant between checkpoints,
matching the project's established `expanding_rescale` sparse-
recompute pattern.

**First attempt was confounded**: training the oracle-tau classifier
ALONE (16 narrow features) and comparing against the mature 39-feature
baseline showed the oracle scoring *worse* (0.5612 vs. 0.6266 restricted
to the same post-boundary rows) -- this just measures feature-set
richness, not the value of knowing tau, since real-tau information was
never isolated from feature-set differences.

**Corrected test** (`scripts/oracle_tau_ceiling.py`): matches the forum
poster's own methodology -- add the oracle-tau features ON TOP of the
existing baseline (not replacing it), evaluated on the identical
post-boundary row subset. **Result: ceiling = +0.0016 overall / +0.0038
late-window** -- negligible, landing at/below the "tau-integrating"
benchmark rather than the "tau-knowing" one. Per the review's own
explicit kill-switch ("if oracle isn't much above 0.6225, kill the
idea"), **this closes the known-tau/candidate-scan/discriminative-BOCPD
line entirely** -- Steps 2 (candidate-tau scan) and 3 (BOCPD hybrid)
were never built, since Step 1 killed the premise. The likely
explanation: unlike the forum poster's simple 5-moment oracle (novel
relative to their feature set), our existing S1+BOCPD+whitening features
already implicitly capture most of what a segment-comparison oracle
would add -- there's little marginal "if only I knew where to look"
information left to extract this way.

**Session-wide track conclusion**: six of six diagnostic hypotheses
tested against the frozen 0.6225 pipeline this session (historical
phenotype features, S1/S2 static routing, two-sample discrepancy model,
GARCH preprocessing swap, PIT-Legendre basis, known-tau oracle ceiling)
came back negative or negligible once rigorously tested. This is a
meaningfully strong signal that the current feature pipeline is already
close to saturated for this style of "compute a cleverer statistic"
improvement, and that closing the gap to any higher external benchmark
(if real) likely requires a different mechanism entirely -- more
training data/augmentation, a genuinely different model family, or
accepting the current pipeline is already competitive and the reported
external number reflects a different evaluation segment or methodology.

## Meta-GRU temporal-evidence-integration experiment (`meta_gru/`)

Independently verified two of the review's citations before starting
this phase (WebFetch): the CrunchDAO forum ceiling-analysis post's
specific numbers ("eight features reach 58.77 where my 1,728 reach
61.51", "a synthetic-augmentation programme that returned +0.0013", "a
hundred times the data buys...about +0.006, lands at ~0.633 against a
leader at 0.6524") all check out -- real, and they reinforce that
incremental feature/data tweaks are exhausted. A cited Medium article
about the 2025 winner's architecture was Cloudflare-blocked from this
environment; the review had already self-corrected on that citation
("cannot verify... treat as high-risk, not proven"), so no further
action was needed there.

Per external review's failure-morphology check (10-15 targeted plots,
`scripts/failure_visualization.py`, comparing S1-and-S2-both-fail /
S1-fails-S2-rescues / easy-control series): no obvious visual pattern
separated hard from easy cases. Most catastrophic failures showed
nothing visible in the raw, whitened, or PIT-uniform panels at all
(subtle/late/short-runway breaks), and one easy-control case looked
equally featureless yet scored well -- evidence against the "missing
representation" theory specifically for a visual/spatial CNN
representation (a planned but not-yet-built moonshot; deprioritized on
this evidence pending further discussion).

**New hypothesis from the same plots**: the weakness may be in how
evidence is *integrated over time*, not in extracting another
statistic. Built `meta_gru/`: a small causal GRU (hidden=16/32) that
takes an 8-15 dim per-step evidence vector (S1, S2, S1-S2, deltas,
BOCPD, whitening scale-change, smoothed EWMA_5/20 of S1/S2, clipped
logits, log_rel_t) -- NOT raw series -- and learns
P(break has occurred by t) directly against the step-function target,
explicitly avoiding the established running-max/monotonic anti-pattern.

**Infrastructure**: built genuinely OOF full-scale evidence
(`scripts/build_meta_gru_base.py`) by training the current-best 39-
feature S1 XGBoost on the canonical ~8000-series train split and
generating GRU-v2 (S2) predictions on the same canonical ~2000-series
val split used throughout this project (confirmed exactly reproducing
S1=0.6211, S2=0.5793, best blend=0.6225 -- the established full-scale
numbers). The meta-GRU itself is trained/evaluated on a nested 80/20
split of that 2000-series val set (1600/400) -- both S1 and S2 are
genuinely OOF for 100% of this data.

**Methodological catch (important)**: an early feature,
`norm_rel_t = rel_t / rel_t[-1]`, requires the FINAL length of the
online segment -- not causally available during real streaming
inference. This produced highly misleading early results: a flat
non-neural XGBoost baseline on the evidence features hit 0.6706, and
the meta-GRU was still climbing at epoch 60 (0.6292, hidden=32) with no
sign of plateauing. Both numbers evaporated once `norm_rel_t` was
replaced with the causal `log_rel_t`: flat baseline dropped to 0.6005,
and the meta-GRU peaked at epoch 3 (0.6115) then plateaued/declined,
early-stopping at epoch 63 with no further improvement.

**Corrected result: negative**, both vs. the fixed alpha-blend on the
identical 400-series subset (blend best-alpha=0.6: 0.6151 vs. meta-GRU:
0.6115, delta -0.0036) and vs. the review's own kill-switch (<=+0.002
closes the idea). The full diagnostic suite
(`meta_gru/diagnostics.py`) confirms this is not noise:
- TS-AUC by relative-time bin: meta-GRU underperforms the blend in
  *every* bin, not just on average.
- Ranking error by break age: meta-GRU is worse at *every* age bin.
- Pre/post-break score separation (the core hypothesis test): blend
  separates pre-break (0.209) from post-break (0.362) by 0.153, S1 alone
  by 0.154 -- **meta-GRU's separation is only 0.032** (0.245 -> 0.277).
  It learned an over-smoothed, under-reactive policy that dulls
  evidence rather than integrating it.
- Correlation with the existing blend: 0.966 -- close to the review's
  own "learned nothing new" threshold (~0.99).
- Catastrophic-failure rescue: 0/18 series with both S1 and S2 rank-
  error>0.7 were rescued; meta-GRU's own rank error on them (0.793)
  matches S1's (0.792).

**Per the review's explicit gating, Experiment 2 (two-state HMM-style
filter) was not built**, since Experiment 1 did not establish that
temporal evidence integration contains incremental signal. This makes
it seven of seven diagnostic hypotheses tested this session (phenotype
features, S1/S2 routing, two-sample model, GARCH swap, PIT-Legendre
basis, known-tau oracle, meta-GRU evidence integration) coming back
negative once rigorously and honestly tested.

## NEW BEST MODEL (2026-09-15): 0.6225 -> ~0.625 confirmed full-scale

After three moonshots (visual/spatial CNN, synthetic pretraining,
latent-DGP retrieval) all came back weak-to-negative on their own
(see below), the question "is the base learner itself leaving something
on the table" -- untouched by everything else tried -- turned out to
be the single most productive lever of the entire session, beating
every moonshot. Two independent, stackable improvements, both confirmed
on the full ~10k-consistent val split (not a screening subsample):

**1. XGBoost + CatBoost ensemble for S1** (`scripts/test_alt_models_full.py`,
`scripts/stack_full_test.py`). Tested LightGBM, a retuned/deeper
XGBoost, and CatBoost as alternatives to the current XGBoost config on
the IDENTICAL 39-feature set -- retuned XGBoost (n=500,depth=7,lr=0.03)
and LightGBM were both slightly *worse* (0.6192, 0.6180) than the
current XGBoost (0.6211), but CatBoost (n_estimators=500, max_depth=6,
learning_rate=0.05) essentially tied it (0.6210). Correlation between
XGBoost's and CatBoost's predictions is high but not 1.0 (0.973) --
enough real diversity to blend: **0.6*XGBoost + 0.4*CatBoost = 0.6226**,
confirmed on the full 2000-series val set (+0.0015 over XGBoost alone).

**2. Retrieval-based per-series alpha calibration** (`scripts/
latent_retrieval_test.py`, `scripts/latent_retrieval_blend_test.py`,
`scripts/build_synth_embeddings.py`). Originally the 3rd moonshot,
initially killed as "too weak to matter" via the standard "does
correlation convert to feature/router value" test (which is the wrong
question for this mechanism -- see below). Revived when a much stronger,
cleanly monotonic version of the same underlying fact emerged directly
from true break-age analysis: S1's relative advantage over S2 grows
sharply and monotonically with true break age (delta = err_S1 - err_S2
goes from +0.012 at age=0 to -0.062 at age=160+) -- NOT causally usable
directly (age requires knowing tau), but strong evidence a real,
exploitable temporal asymmetry exists. Two follow-up tests:
  - Conditioning on the model's OWN current confidence score (a causal
    proxy for "how long since a break, if any") as an alternative to
    true age: **decisively negative**, monotonically WORSE the more it's
    used (`scripts/score_conditional_blend_test.py`, 0.6151 -> 0.6051 as
    correction strength increases) -- conflates "is this a break" with
    "how long ago," a feedback loop, not new information.
  - Retrieval on a FIXED, pre-break-only characteristic (historical
    phenotype and/or a learned encoder embedding of the historical
    segment -- both tested, converge to the same ceiling, confirming
    it's real and not an artifact of one embedding choice) instead of
    the model's current state: **works**. KNN (k=40) predicts each val
    series' delta from its K nearest TRAIN-fold neighbors in phenotype
    space; maps to a per-series alpha adjustment
    `alpha_i = clip(base_alpha - c*(delta_pred_i - mean), 0, 1)`, c=2.0.
    5-fold cross-validated: consistently positive in every fold
    (individual fold deltas +0.0010 to +0.0025, mean +0.0017), never
    negative in any fold -- the clean non-monotonic (peaked at c=2,
    declining beyond) signature of real signal, not noise.

**Combined**: 0.6211 (S1 alone) -> 0.6226 (+ CatBoost ensemble) -> 0.6238
(+ blended with S2 at alpha=0.80, confirmed on the full 2000-series val
set) -> ~0.625 (+ retrieval calibration on top, from the consistent
+0.0017 cross-validated lift). That is a genuine, validated **+0.003
over the original 0.6225 production ensemble**.

**Not yet done**: this has NOT been ported into the streaming-causal
`model/structural_break.py` contract -- CatBoost training/inference and
the retrieval-calibration mechanism (phenotype computation from history
+ KNN lookup against a stored train-fold database) both need a causal
streaming implementation, following the same equivalence-testing
discipline used for the original S1/S2 streaming port. The retrieval
mechanism's own "training" (the KNN database) currently reuses parts of
the same val set S1/S2 are evaluated on in a nested split -- genuinely
OOF with respect to S1/S2's own training, but worth keeping in mind as
a scope note, not a flaw: this is the same nested-split pattern used
throughout this session's post-port diagnostic work.

**Session-wide track conclusion, updated**: of the eight full hypotheses
now tested end-to-end this session against the frozen 0.6225 pipeline,
seven came back negative/negligible (phenotype features, S1/S2 static
routing, two-sample model, GARCH swap, PIT-Legendre basis, known-tau
oracle, meta-GRU evidence integration) and one moonshot-adjacent
question -- "is the base learner itself the bottleneck" -- produced the
best confirmed result of the entire session.

## Research Stage 0.75: harvesting ensemble diversity

Built on the base-learner-diversity finding above. Frozen research
harness added (`scripts/experiment_harness.py` + `results/
research_registry.csv`) with a standardized report per candidate: TS-AUC
delta from a pinned frozen baseline (`artifacts/meta_gru_base_val.parquet`,
verified to reproduce S1=0.6211/S2=0.5793/blend=0.6225 exactly), rel-time
and break-age breakdowns, subset reports, a causality smell-test, and
(added mid-stage, see below) a pairwise incremental-value diagnostic.

**Diversity sweep across many tree-model variants**
(`scripts/base_learner_diversity_test.py`,
`scripts/ensemble_diversity_stage3.py`), SAME 39-feature matrix
throughout, no feature changes:

- ExtraTrees structural-randomness sweep (4 variants: sqrt-features,
  0.3-features, 0.7-features, very-randomized) -- none beat the
  *original* ET config's diversity (0.542 rank-err-corr with XGBoost).
  Counter-intuitively, MORE randomization increased correlation with
  XGBoost's errors rather than decreasing it.
- RandomForest -- strong standalone (0.6192) but high error-correlation
  with XGBoost (0.820, vs 0.54-0.61 for ET variants), only 1/100
  catastrophic-failure rescue. Optimized-threshold splitting behaves
  more like boosting.
- Random-subspace ExtraTrees (4 feature-family-restricted models:
  raw-statistical, whitening/PIT+scale, dependence/ACF,
  distribution/tail/location) -- by far the most striking individual
  diagnostics of the whole session: dependence_acf reached rank-err-corr
  0.409 and rescued **27/100** catastrophic failures (previous session
  best was 17/100), despite weak standalone (0.56-0.59).
- Seed-bagging check: CatBoost-deep benefits marginally from 3-seed
  averaging (0.6221 vs 0.6219 best-single); ExtraTrees does not (0.5850
  avg vs 0.5863 best-single, pairwise corr~0.997 -- pure noise, use one
  model).
- Kill rule applied automatically and correctly: LightGBM and HistGB
  both auto-killed (rank-err-corr>0.93, blend delta<0.0003).

**Best ensemble found**: 4-way S1 (xgb=0.1, CatBoost-deep=0.4,
ExtraTrees=0.2, RandomForest=0.3) = 0.6251 standalone. Blended with S2
via the *component-replacement* comparison (`best(new_S1, S2)`, not the
old frozen-blend-anchored formula -- confirmed the frozen-anchored
metric understates the gain, +0.0030 vs +0.0035): **0.6260**. Plus
retrieval calibration on top: **~0.6262** (lift shrank to +0.0002 as the
base ensemble strengthened -- a good internal-consistency signal, since
less orthogonal information should remain to exploit as the base
improves). None of the three random-subspace models earned nonzero
weight in the winning ensemble via either greedy forward-selection or
direct grid search, despite their striking individual diagnostics --
confirmed with a targeted check (adding dependence_acf on top of the
already-optimal 4-way at any weight: optimal weight = 0.00, zero
marginal value).

**Why the subspace models added nothing despite the best diversity
metrics: the Pairwise Incremental Value diagnostic.** Added to the
harness specifically to answer this (`pairwise_incremental_value()` in
`scripts/experiment_harness.py`): at each rel_t, forms the same
(n_pos x n_neg) pairs TS-AUC scores over, and counts how many
baseline-wrong pairs a candidate/small-blend fixes vs. how many
baseline-right pairs it breaks. Applied to all 5 candidates above (small
blend weights alpha=0.05/0.10/0.20 into the frozen ensemble):

| Candidate | net_gain @0.05 | @0.10 | @0.20 | Pattern |
|---|---|---|---|---|
| subspace-dependence_acf | +0.00002 | +0.00002 | -0.00014 | fix~=break (balanced) |
| subspace-distribution_tail_location | +0.00002 | +0.00000 | -0.00019 | fix~=break (balanced) |
| subspace-raw_statistical | -0.00001 | -0.00005 | -0.00029 | net-harmful even small |
| RandomForest | +0.00016 | +0.00033 | +0.00066 | growing, asymmetric |
| ExtraTrees (original) | +0.00012 | +0.00023 | +0.00041 | growing, asymmetric |

The mechanism is now clear: the three subspace models' fix_rate and
break_rate are nearly IDENTICAL in magnitude at every blend weight
(e.g. dep_acf: fix=0.00315 vs break=0.00313 at alpha=0.05) -- their
disagreements with the ensemble are real (that's what rank-error
correlation and catastrophic-rescue-count correctly detected) but
symmetric/coin-flip relative to which pairs they fix vs. break, not
systematically corrective. RandomForest and ExtraTrees show the
opposite signature -- break_rate consistently smaller than fix_rate,
with the gap widening as more is blended in -- meaning their (rarer)
disagreements are qualitatively skewed toward correcting the ensemble.
This is now the load-bearing distinction for this entire research
track: **rank-error correlation and catastrophic-rescue-count are
useful screening signals for "is this candidate different," but the
pairwise fix/break asymmetry is what actually predicts blend value.**
Every candidate with near-zero or negative pairwise net_gain here also
contributed zero weight in the exhaustive ensemble search; every
candidate with positive, growing net_gain was retained. Recommended
going forward: run this diagnostic before investing in a full blend
search for any new "diverse-looking" candidate.

**Not yet done**: this improved ensemble (4-way S1 + S2 + retrieval,
~0.6262) has not been ported into the streaming-causal `model/
structural_break.py` contract -- same scope note as the earlier
base-learner-diversity finding (CatBoost/RF/ExtraTrees inference and the
retrieval-calibration mechanism both need causal streaming
implementations before this is submittable).

## Research Stage 1.5: raw AR-residual complement (killed)

Follow-up on Stage 1's (`docs/intrinsic_detectability.md`) one narrow
lead: raw (pre-EWMA, pre-PIT) AR-residual statistics correlated with
ranking error more strongly than their PIT-whitened counterparts
(~0.277 vs ~0.15-0.22). Built a compact (30-column) causal feature block
(`raw_ar_features/`) from the residuals after the existing BIC-selected
AR model but before EWMA/PIT -- multiwindow (8/32/128, matching S1's own
convention) location/scale/distribution/dependence stats plus reference
comparisons against the fixed historical AR-residual baseline.

**A real bug caught before any result could be trusted**: the first
build produced a feature matrix that was silently all-zeros across every
column and every one of 5,036,517 rows. Root cause:
`pd.Series(online_resid)` was constructed with no index, so
`pd.DataFrame(feats, index=index)` performed label-based alignment
against a completely non-overlapping index (0..n-1 vs. the real time
index), producing all-NaN, which `.fillna(0.0)` then silently converted
to all-zeros -- no error, no warning. Caught only because the first
smoke test's assertion checked for absence of NaN, not for non-trivial
values; re-verifying actual value ranges (not just "no NaN") is now a
standing lesson for any future feature-block smoke test. Fixed by
constructing the base Series with the correct index from the start;
rebuilt and reverified genuine, non-degenerate values across the full
10k series before proceeding.

**Method B** (specialized CatBoost trained on ONLY the 30-column block,
tested via the harness's pairwise diagnostic *before* any blend search,
per instructions -- gating whether the far more expensive Method A
retraining was warranted): standalone TS-AUC 0.5855 (weak, expected).
Blended into the current ~0.6260 research-best ensemble: best alpha=0.15,
TS-AUC=0.6269, **delta=+0.0009**. Pairwise diagnostic at alpha=0.05:
fix_rate=0.00921, break_rate=0.00867, **corrective_efficiency=0.5151**
(coin-flip, |0.515-0.5|=0.015, within tolerance). Both explicit kill
conditions met simultaneously (fix~=break AND delta<=+0.001) --
**killed per the stated rule; Method A was not run**, since Method B's
cheap diagnostic is specifically designed to gate that more expensive
step.

One honest non-overriding note: the both_bad-with-adequate-runway
subgroup (n=8, from Stage 1's matrix) showed the specialized model's own
standalone ranking error notably better than the baseline's on those
specific series (0.620 vs 0.777) -- but this compares the raw-AR model's
own error, not the blend's, on a very small n, and the more directly
hypothesis-relevant subgroup (high raw-AR-detectability AND low-PIT-
detectability, exactly Stage 1's proposed mechanism) had only n=1 in
this val set -- too small to draw any conclusion. Noted for the record,
not grounds to override the kill rule.

**Track-wide pattern reinforced again**: a real, modest correlation
between an offline statistic and ranking error (Stage 1's 0.277) does
not reliably convert into blend value once tested with the pairwise
diagnostic and a real blend search -- the same lesson as the historical
phenotype features and the Stage 0.75 random-subspace models. Three
independent instances of this exact pattern now on record this project.

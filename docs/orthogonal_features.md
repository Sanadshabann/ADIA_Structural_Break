# Research Stage 6: Orthogonal Spectral / SSA / Ordinal / Complexity / ROCKET Features (2026-09-24)

**Question**: Stage 5 showed that S1 is limited by its features, not by
data volume or its training objective. Can ONE compact block of
information plausibly absent from S1's 39 features move the needle? The
target families were spectral, SSA trajectory, ordinal, cheap nonlinear
complexity, and MiniROCKET.

**Gate (from the brief)**: evaluate each family alone as a block added to
frozen S1. Test combinations only if a family gains ≥ +0.003 reliably. If
every block gains ≤ +0.002, close the whole handcrafted-expansion branch.

## Construction (`orthogonal/features.py`, `orthogonal/build_cache.py`)

The same recipe applies to every family:

- **Causal windows.** A statistic is computed on the causal window of the
  last `w` observations of the full stream (history + online so far).
- **History as the null.** The same statistic at about 256 reference
  positions whose windows lie entirely inside the break-free history gives
  a per-series null distribution.
- **z-scored output.** Every online value is reported as a z-score against
  that null, clipped at ±20. This makes features comparable across series
  without hand tuning.
- **Two representations.** `raw` is the series standardised by the
  history's mean/std. `wht` is the AR/EWMA/PIT whitened stream
  (`z_pit_hist ++ z_pit`).
- **No accumulated extrema.** Max/min only appear inside a single window
  or across kernels/bins at a single step.
- **Causality check.** Features at step t are bit-identical whether or not
  later points exist (verified: max diff 0.0).

| Family | Windows | Per window × representation (all z-scored vs history) | Cols |
|---|---|---|---|
| spec | 32–256 | Hann-tapered periodogram: spectral entropy, flatness, centroid, low/high band energy, top-bin fraction, JS distance to mean historical spectrum | 56 |
| ssa | 32–256 | Hankel embedding L=8 (window demeaned), lag-covariance eigenvalues: variance fraction of SV1/2/3, singular-value entropy, participation ratio, L1 distance to historical SV profile | 48 |
| ord | 16–256 | permutation entropy d=3/4/5, ordinal-pattern JS distance vs full history (d=4), up/down imbalance, monotone-run fraction (d=3) | 60 |
| cplx | 16–256 | zero-crossing rate about the historical median, turning-point rate, Wald–Wolfowitz runs z | 30 |
| rocket | 16–256 | MiniROCKET's 84 fixed kernels × dilations {1,4,16}, bias = historical quantile (0.25/0.5/0.75), PPV per window. Reduced across the 252 channels to mean\|z\|, RMS z, p90\|z\|, and mean\|z\| per dilation | 60 |

**Sample entropy / ApEn were not built**: they cost O(w²) per step. At
about 5M steps × 2 representations that is roughly 50G operations, which
is not viable under the brief's "cheap only" rule. The other complexity
statistics are all O(1) per step via cumulative sums.

Build time is about 5.5 min for all 10k series (28 processes).

## Evaluation (`scripts/eval_orthogonal_families.py`)

- **Model and split.** Same 39-feature S1 XGBoost config as every earlier
  stage, on the canonical 8000/2000 split.
- **Seeds.** 3 per arm. The baseline's seeds give 0.6211 / 0.6208 / 0.6187
  (seed-averaged 0.6208), so seed noise is about 0.0024.
- **"hf err"** is the mean per-series ranking error on Stage 1's 53
  validation series that were clearly detectable yet the baseline failed
  (overall_detect ≥ 0.70 and err_baseline ≥ 0.55). Lower is better; the
  baseline is 0.624.
- **ρ** is the median, over the block's columns, of each column's maximum
  \|Spearman\| against the 39 base columns.

### Single families

| Family | Mean Δ | Seed Δs | Seed-avg TS-AUC | Gain share | ρ | hf err | Verdict |
|---|---|---|---|---|---|---|---|
| **ssa** | **+0.0043** | +0.0030 / +0.0036 / +0.0062 | 0.6250 | 0.093 | 0.11 | 0.618 | **passes** |
| **rocket** | **+0.0034** | +0.0028 / +0.0025 / +0.0049 | 0.6243 | 0.146 | 0.22 | 0.602 | passes on mean |
| cplx | +0.0022 | +0.0017 / +0.0010 / +0.0040 | 0.6233 | 0.050 | 0.40 | 0.615 | below gate |
| spec | +0.0018 | −0.0006 / +0.0021 / +0.0040 | 0.6227 | 0.072 | 0.12 | 0.613 | below gate |
| ord | −0.0022 | −0.0036 / −0.0014 / −0.0015 | 0.6189 | 0.112 | 0.05 | 0.607 | **killed** |

**The ordinal family is a textbook overfit.** It has the lowest overlap with
existing features (ρ 0.05) and a high importance share (11%, driven mostly
by `pe5` at w=16, which is permutation entropy over 120 patterns from only
12 samples), yet it is negative on every seed.

**SSA's winning columns are almost entirely new information.** The top
columns (SV entropy and participation ratio at w=256, both
representations) have ρ between 0.05 and 0.16.

### Combinations (run only because SSA and ROCKET passed)

| Arm | Cols | Mean Δ | Seed Δs | Seed-avg TS-AUC | hf err |
|---|---|---|---|---|---|
| ssa+rocket | 108 | +0.0057 | +0.0042 / +0.0054 / +0.0075 | 0.6265 | 0.605 |
| **ssa+rocket+cplx** | 138 | **+0.0066** | **+0.0058 / +0.0064 / +0.0076** | **0.6274** | 0.604 |
| ssa+rocket+spec | 164 | +0.0057 | +0.0042 / +0.0046 / +0.0084 | 0.6266 | 0.587 |
| ssa+rocket+cplx+spec | 194 | +0.0061 | +0.0064 / +0.0040 / +0.0078 | 0.6270 | 0.583 |

**Selected block: `ssa+rocket+cplx`.** It has the best mean, and its worst
seed (+0.0058) is more than twice the baseline's seed spread. Spectral adds
no TS-AUC on top, but it does give the best results on the hard-case set
(hf err 0.583–0.587). Worth remembering if that subgroup ever matters on
its own.

### Where the gain comes from (mean ranking error by bin, seed-averaged preds)

| Bin | base | ssa | rocket | ssa+rocket+cplx |
|---|---|---|---|---|
| negatives, no-break series | 0.3784 | 0.3755 | 0.3739 | 0.3745 |
| negatives, pre-break | 0.4201 | 0.4120 | 0.4141 | 0.4106 |
| positives, age 0–15 | 0.4679 | 0.4704 | 0.4680 | 0.4734 |
| positives, age 16–63 | 0.4273 | 0.4314 | 0.4281 | 0.4318 |
| positives, age 64–255 | 0.3656 | 0.3625 | 0.3594 | 0.3580 |
| positives, age 256+ | 0.3153 | 0.3004 | 0.3070 | 0.2957 |

**The gain is entirely fewer false alarms plus better ranking of mature
breaks (age 64+).** Fresh breaks (age 0–63) get slightly *worse* with every
family. That is consistent with the features being long-window (w=256
dominates the importance lists): they sharpen "this series has settled into
a different regime" but add noise at the moment of change. A shorter-window
or change-point-anchored variant is the obvious follow-up if detection
latency ever becomes the target.

## Full-ensemble check (`scripts/stage6_ensemble.py`)

This retrains the Stage-0.75 4-way S1 (same configs, seed 0, same
canonical split) on base-39 + `ssa+rocket+cplx` (177 cols) and re-blends
with S2. The script asserts that the val index is identical to the saved
Stage-0.75 preds, and the old ensemble reproduces 0.6260 exactly.
Preds: `artifacts/stage6_ensemble_val_preds_ssa_rocket_cplx.parquet`.

| Learner | 39 cols | + ssa+rocket+cplx | Δ |
|---|---|---|---|
| XGBoost | 0.6211 | 0.6269 | +0.0058 |
| CatBoost-deep | 0.6219 | 0.6274 | +0.0055 |
| ExtraTrees | 0.5863 | 0.6056 | +0.0193 |
| RandomForest | 0.6192 | 0.6225 | +0.0033 |

| Ensemble | TS-AUC | Δ vs 0.6260 |
|---|---|---|
| old research best (old learners, weights .1/.4/.2/.3, S2 α=0.90) | 0.6260 | |
| new learners, **old weights**, α=0.80 / 0.85 / 0.90 / **0.95** / 1.00 | 0.6294 / 0.6302 / 0.6308 / **0.6310** / 0.6308 | up to **+0.0050** |
| new learners, re-searched weights (xgb .2, cat .4, ET .4, RF 0), S1 only | 0.6314 | +0.0054 |
| new learners, re-searched weights, α=0.95 | **0.6316** | **+0.0056** |

**Verdict: the gain survives into the full ensemble.** +0.0050 at the
old, untouched weights is the honest number. The re-tuned +0.0056 carries
the usual mild optimism of tuning weights on val.

Two structural consequences:

- **S2 (the GRU) is now nearly redundant.** The new S1 alone scores
  0.6308–0.6314, and S2 adds about +0.0002 at α=0.95. Dropping it would
  simplify the streaming port and inference time considerably.
- **RandomForest drops out of the re-tuned blend** (weight 0) once
  ExtraTrees has the new block. That is one fewer model to port.

Gap to the ~0.66 benchmark: about 0.029 (was about 0.034).

**Not yet done**: none of this is in the streaming `model/` contract. A
port needs SSA eigen-decompositions, 252 dilated convolutions + PPV
windows, and the complexity cumulative sums, all computed per point, plus
CatBoost/ExtraTrees inference. Time the per-point cost before committing
to it.

## Stage 6.5: recovering early-break performance (2026-09-25 → 09-28)

**Brief**: keep the ≥64-step gain while recovering fresh-break sensitivity.
No new architecture.

**Setup.**
- **Frozen settings.** Every arm uses the Stage-0.75 learner configs and
  frozen weights (0.1/0.4/0.2/0.3) on the canonical split. The S2 blend
  weight α is the better of {0.90, 0.95}.
- **Scripts.** Arms are built by `scripts/stage6_ensemble.py --no-search`;
  every table comes from `scripts/stage65.py` (results in
  `results/stage65.json`).
- **Age-bin AUC.** Each bin's positives are scored against all negatives at
  the same `rel_t`, with TS-AUC's n_pos·n_neg weighting. The same metric
  over all positives reproduces TS-AUC exactly (0.6260 / 0.6310).
- **fa_nobreak.** Mean fraction of same-step positives scored below each
  negative of a no-break series (lower is better).

### Part A: which family carries the gain

| Arm | α | TS-AUC | Δ vs 0.6260 | fa_nobreak | fa_prebreak | pairwise net vs old | corrective eff |
|---|---|---|---|---|---|---|---|
| old | .90 | 0.6260 | | 0.3679 | 0.4210 | | |
| +ssa | .90 | 0.6282 | +0.0022 | 0.3683 | 0.4145 | +0.00219 | 0.510 |
| +rocket | .95 | 0.6267 | +0.0007 | 0.3682 | 0.4163 | +0.00073 | 0.503 |
| +cplx | .90 | 0.6253 | −0.0007 | 0.3710 | 0.4168 | −0.00071 | 0.496 |
| +ssa+rocket | .95 | 0.6303 | +0.0043 | 0.3670 | 0.4109 | +0.00431 | 0.515 |
| +ssa+cplx | .90 | 0.6284 | +0.0024 | 0.3686 | 0.4124 | +0.00242 | 0.510 |
| +rocket+cplx | .95 | 0.6263 | +0.0003 | 0.3702 | 0.4146 | +0.00032 | 0.501 |
| **+ssa+rocket+cplx** | .95 | **0.6310** | **+0.0050** | **0.3670** | **0.4078** | **+0.00503** | **0.517** |

- **SSA is the anchor** (+0.0022 alone). Nothing without SSA reaches
  +0.001.
- **ROCKET is weak alone (+0.0007) but strongly complementary with SSA.**
  SSA+ROCKET gives +0.0043, more than the sum of the two parts (+0.0029).
- **Complexity is net-harmful alone (−0.0007)** and only earns its place
  on top of SSA+ROCKET (+0.0007).
- **Where the gain shows up.** Most of it is in pre-break false alarms
  (0.4210 → 0.4078). No-break-series false alarms barely move.

### Part C: AUC by break age

| Arm | 0–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129+ |
|---|---|---|---|---|---|---|---|
| old 0.6260 | **0.5282** | **0.5428** | **0.5459** | **0.5550** | **0.5831** | 0.6213 | 0.6675 |
| current 0.6310 (ssa+rocket+cplx) | 0.5249 | 0.5369 | 0.5388 | 0.5494 | 0.5813 | **0.6237** | **0.6792** |
| + short-horizon block (0.6300) | 0.5254 | 0.5364 | 0.5380 | 0.5482 | 0.5812 | 0.6218 | 0.6783 |

TS-AUC by relative time: every new arm improves steps 0–63 (for example
0.5118 → 0.5317 at steps 16–63) and steps 256+. Steps 64–255 are roughly
flat. So the early-age loss is not about "early steps" of the stream: it
is about fresh breaks, whenever they occur.

**The early-age deficit appears in every arm, including SSA alone and
ROCKET alone.** It is not caused by one long-window family crowding out
short-window signal. Adding any strong regime-level evidence shifts the
learners toward "has this series settled into a different regime", at a
small cost for breaks under about 64 steps old.

### Part B: short-horizon block, killed

The block (`orthogonal/features.py::short_block`, 42 cols) adds SSA at
w=16 (L=4), complexity at w=8, and ROCKET restricted to dilations {1,2}
(receptive field 9–17) summarised over 8/16/32/64-step windows. Causality
was verified exact, and the refactor reproduces the cached Stage-6 blocks
bit-exactly.

Added to the current block it scores **0.6300 (−0.0010 vs 0.6310)**, and
early ages are not repaired: 0–4 is +0.0005, and 5–32 is 0.0005–0.0012
worse. That meets the brief's kill rule (≤ +0.001 with no material
early-age repair).

### Part E: S2 reassessment, retained

S2 blended onto the new S1 (S1 alone 0.6308):

| α | TS-AUC | Δ | pairwise net |
|---|---|---|---|
| 0.95 | 0.6310 | +0.0002 | +0.00019 |
| 0.90 | 0.6308 | −0.0000 | −0.00004 |
| 0.80 | 0.6294 | −0.0015 | −0.00146 |

At α=0.95, by break age (net pairwise / corrective efficiency): 0–4
+0.0020 / 0.534, 5–8 +0.0021 / 0.538, 9–16 +0.0010 / 0.519, 17–32
+0.0004 / 0.508, 33–128 slightly negative, 129+ +0.0004. By relative time
it hurts steps 16–63 (efficiency 0.433) and helps 0–15.

**S2's value is concentrated in the first ~16 post-break steps, exactly
where the new S1 lost ground.** Retained per the brief's rule. An age-
aware blend is not possible (age is unknown causally). A rel_t-dependent
α is possible in principle, but it would be tuned on the same val set:
noted, not done.

### Part D: short-window specialist

The specialist is ExtraTrees (same config as the ensemble's ET) on 149
short-window columns only:
- S1 features at windows ≤32 plus the cumulative ones
- the short whitening features
- the ssa/rocket/cplx columns at w ≤ 64
- the short block
- BOCPD and rel_t

Standalone it scores 0.5895. Blended into the 0.6310 ensemble:

| Specialist weight | TS-AUC | Δ | Net pairwise | Efficiency | Age 0–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129+ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (base) | 0.6310 | | | | 0.5249 | 0.5369 | 0.5388 | 0.5494 | 0.5813 | 0.6237 | 0.6792 |
| 0.05 | 0.6312 | +0.0001 | +0.00015 | 0.511 | 0.5256 | 0.5375 | 0.5395 | 0.5497 | 0.5820 | 0.6242 | 0.6789 |
| 0.10 | 0.6312 | +0.0002 | +0.00024 | 0.508 | 0.5263 | 0.5379 | 0.5402 | 0.5499 | 0.5827 | 0.6248 | 0.6786 |
| 0.20 | 0.6313 | +0.0003 | +0.00027 | 0.504 | 0.5278 | 0.5387 | 0.5414 | 0.5506 | 0.5839 | 0.6257 | 0.6775 |
| 0.30 | 0.6310 | −0.0000 | −0.00004 | 0.500 | 0.5290 | 0.5394 | 0.5426 | 0.5514 | 0.5852 | 0.6264 | 0.6759 |
| old 0.6260 (reference) | | | | | 0.5282 | 0.5428 | 0.5459 | 0.5550 | 0.5831 | 0.6213 | 0.6675 |

**Its disagreements are directionally corrective for early breaks**
(efficiency 0.52–0.535 at ages 0–32, above the 0.50 coin-flip level).
At weight 0.2 it fully restores ages 0–4 and lifts 33–128 above both
baselines.

**It only partly repairs ages 5–32**, recovering about a third of the
loss, and it gives back part of the 129+ gain. Overall it adds **+0.0003**,
below the +0.001 bar. **Verdict: marginal, not retained.** A fifth
model to port for a noise-level gain is not worth it. Preds are in
`artifacts/stage65_specialist_val_preds.parquet` if it is ever revisited.

### Stage 6.5 conclusion

- The Stage 6 block's early-age cost is structural: it appears with every
  family.
- Neither short-window features added to the ensemble nor a short-window
  specialist repairs it at a meaningful overall gain.
- S2 already supplies most of the early-break correction that is available
  and stays in the stack.
- **The best model remains the Stage-6 ensemble at 0.6310** (0.6316 with
  re-tuned weights: xgb .2 / cat .4 / ET .4 / RF 0, S2 α=.95).

### Deployability (2026-09-28)

| Config (base-39 + ssa+rocket+cplx) | TS-AUC |
|---|---|
| XGB only + S2 (α .90) | 0.6278 |
| CatBoost only + S2 (α .90) | 0.6282 |
| XGB .5 + Cat .5 + S2 (α .90) | 0.6299 |
| XGB .2 + Cat .4 + ET .4 + S2 (α .95) | **0.6316** |

- **ExtraTrees single-row cost.** sklearn `predict_proba` takes 4.24ms per
  row, about 5.9h for 5M points: too slow. A plain per-tree traversal in
  Python gives identical output in 0.62ms, about 0.9h. So ET is deployable
  with a custom predictor.
- **RandomForest is dropped** by the re-tuned weights, so it never needs
  porting.

## Operational notes

- **Every "session died" interruption today was actually the whole WSL VM
  restarting.** The system journal shows an unclean shutdown, including
  one restart with nothing running and at least 8GB RAM free. The cause is
  outside our jobs. Both scripts are resumable (build: per-chunk spill
  files; eval: merges `results/stage6_orthogonal.json` + preds), and long
  jobs are launched with `setsid nohup`.
- The eval uses a float32 array + `QuantileDMatrix` path. It reproduces
  the old pandas/XGBClassifier baseline to 7 digits (0.6211328).

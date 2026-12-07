# Research Stage 3: Historical Process Prior / Latent-Family Hazard

**Hypothesis**: different data-generating process families might have
different base rates of P(ever breaks), P(tau<=t), or break-timing
hazard -- if so, a low-SNR online series could still be ranked using
online evidence PLUS a historical-process prior, independent of anything
S1/S2/routing/calibration already do.

**Current research baseline**: ~0.6260 TS-AUC.

**Code**: `historical_prior/representations.py` (Part A: history-only
descriptors), `historical_prior/build_cache.py`,
`historical_prior/part_b_ever_break.py` (Part B). Artifacts:
`artifacts/historical_prior_representations.parquet` (39 new columns,
all 10k series), `artifacts/history_prior_oof_preds.parquet` (strict
5-fold OOF predictions for every representation x model combination).

## Part A: history-only representations built

Two representations, never touching online observations:

- **A (compact classical descriptor)**: reused the existing
  `artifacts/historical_phenotype_full.parquet` (hist_length, ar_order,
  ar_r2, acf_1/2/3/5/10, ljung_box, acf1_abs_resid, acf1_sq_resid,
  kurtosis, skew, tail_2/3sigma, spectral_entropy, trend_strength_r2 --
  17 cols) and added the missing pieces: AR coefficient vector (padded
  to 8), innovation/residual scale, robust scale (MAD), quantiles
  (q10/q25/q75/q90), and 3-band frequency-energy ratios + dominant
  frequency/power (19 more cols) -- 36 total.
- **B (whitened-process descriptor)**: AR-residual ACF/abs-ACF/sq-ACF at
  lags 1/2/3/5, EWMA scale persistence (lag-1 ACF of the conditional
  scale itself) and scale quantiles/IQR, PIT histogram deviation
  (chi-square vs. uniform) and PIT tail rates (20 cols).

Representations C (spectral PCA) and D (MiniROCKET-style embedding)
were **not built** -- Part B's result (below) made them unnecessary per
the explicit instruction not to keep inventing embeddings once the
cheap gate fails.

## Part B: can history predict EVER-BREAK at all? -- NO

Strict 5-fold StratifiedKFold OOF (10,000 series, 49.67% ever-break
rate, well-balanced), 4 representations x 3 models (logistic
regression, shallow XGBoost, KNN k=25) = 12 independent tests:

| Representation | Logistic | XGBoost | KNN |
|---|---|---|---|
| A_phenotype_only (17 feat) | 0.5095 | **0.5237** | 0.4945 |
| A_full (36 feat) | 0.5129 | 0.5150 | 0.4983 |
| B_whitened (20 feat) | 0.4973 | 0.4970 | 0.4960 |
| A+B_combined (56 feat) | 0.5089 | 0.5116 | 0.4958 |

**Control**: history-length alone (logistic) gets AUC=0.5047, fold_std=0.0035.
**Base rate** (no model): AUC=0.5000 by definition.

**Every one of the 12 representation x model combinations lands in the
0.494-0.524 range** -- indistinguishable from chance and from the
trivial history-length control. The single best result (A_phenotype_only
+ XGBoost, 0.5237) is still inside the pre-specified "0.50-0.53" kill
band, and several sophisticated combinations (B_whitened, A+B combined)
actually score at or slightly *below* the naive length-only control.
Fold-to-fold AUCs are noisy and inconsistent in sign of improvement
(e.g. A_phenotype_only+XGBoost ranges from 0.510 to 0.545 across folds)
-- consistent with sampling noise around a true null, not a real but
noisy effect.

## Decision: CLOSED at Part B, per the explicit gate

Per the stated decision rule ("If history-only ever-break AUC <= ~0.53
... CLOSE the history-prior/latent-family branch. Do not keep inventing
embeddings"), **this branch is closed here**. Parts C (break-timing/
hazard survival modeling), D (conditional break prior + prior-alone
TS-AUC), E (logit-blend with the 0.6260 detector), F (low-detectability
breakdown), and G (nearest-neighbor family test) were **not built** --
building any of them presupposes history contains exploitable label
information about the break EVENT itself, and Part B found none, across
every representation and model class tried, with a well-powered strict-
OOF design (10,000 series, not a screening subsample).

This is a cleaner, earlier kill than any other branch this session: Stage
1's oracle-detectability analysis, Stage 1.5's raw-AR block, and Stage
2's pseudo-null calibration all found *some* statistically real
correlation with ranking error that later failed to convert into blend
value. Here, even the most basic possible target (does a break happen
at all, ignoring timing/tau completely) shows no history-side signal
whatsoever. The two are different findings: the process family
generating a series' clean history apparently carries no information
about whether that series will break online -- a stronger and more
fundamental negative than "the correlation doesn't survive blending."

## What this does and doesn't rule out

This result specifically rules out a **global, generalizable**
process-family prior over break occurrence, learnable from compact
history-only statistics via standard ML. It does not test whether
specific *individual* series have literal near-duplicate or
affine-transformed counterparts elsewhere in the dataset with
informative shared labels -- a distinct, narrower hypothesis, tested
separately below (Stage 3.1) as the one remaining narrow loophole.

## Stage 3.1: near-duplicate / parent-series smoke test -- also KILLED

One short experiment (`historical_prior/near_duplicate_test.py`, no
model training -- pure similarity search): built 5 cheap fingerprints
per series (standardized/downsampled raw history, standardized/
downsampled first-difference, normalized ACF vector, binned log-
spectrum, AR-coefficient+residual-scale vector) and found each series'
nearest and second-nearest neighbor (excluding itself) under each,
across all 10,000 series.

**A. No separated near-duplicate tail.** NN1-distance gap indicators
(p10 / min) were modest across every real fingerprint: 4.5x
(raw/diff-downsampled), 2.4x (ACF), 2.7x (log-spectrum) -- a smoothly
thickening distribution, not the order-of-magnitude cliff genuine
duplicates would produce. The AR-coefficient fingerprint showed a
"0.0x gap" (many exact-zero distances), but this is a construction
artifact, not a finding -- many series have BIC-selected AR order=0,
collapsing to identical all-zero coefficient vectors regardless of
their actual dynamics.

**B. Zero label enrichment.** Ever-break agreement among the 50
closest pairs (by the raw-downsampled fingerprint): 0.460, vs. a
random-pairs baseline of 0.462 -- statistically indistinguishable.
Inspecting the pairs directly confirmed why: the single closest pair in
the entire dataset (correlation=-0.017, affine R^2=0.000) isn't even
genuinely similar in shape. "Closest by Euclidean distance" among
~50 million possible pairs finds noise, not shared generators -- 0/50
of the closest pairs showed |correlation|>0.9, sign-flip, or affine
R^2>0.9.

Both of the explicit kill conditions triggered simultaneously (smooth
continuum, no label enrichment in extreme neighbors) -- **killed
immediately**, per instructions. This closes the entire historical-
process-prior/latent-family branch (Stage 3 + 3.1) with no remaining
untested loophole.

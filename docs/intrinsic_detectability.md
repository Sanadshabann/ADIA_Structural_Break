# Research Stage 1: Intrinsic Break Detectability

**Purpose**: before building another detector, determine whether the
frozen ensemble's (~0.6225 TS-AUC) remaining failures correspond to
structural breaks that are objectively detectable even with hindsight
(true tau, full pre/post regimes), or whether most failures are
genuinely weak signal that no representation could realistically catch.

**Scope**: DIAGNOSTIC ONLY. Every quantity here uses the true tau and
the complete post-break segment (oracle information). None of this may
become an inference feature -- the real streaming detector never knows
tau. Restricted to the 993 broken series in the canonical ~2000-series
val split (the only series with genuine OOF S1/S2/baseline ranking
errors from the frozen ensemble, `artifacts/meta_gru_base_val.parquet`).

**Code**: `intrinsic_detectability/distances.py` (the offline distance
battery), `build_matrix.py` (series x statistic matrix,
`artifacts/intrinsic_detectability_matrix.parquet`), `analysis.py`
(correlations, category comparisons, `artifacts/
intrinsic_detectability_matrix_scored.parquet`), `make_plots.py` (21
representative plots, `artifacts/intrinsic_detectability_plots/`).

## Method

For each of the 993 broken val series, compared the true PRE (history +
online before tau) and POST (online from tau onward) regimes on 5
representations -- raw standardized, AR residual, AR->EWMA-standardized
residual, PIT residual z, PIT uniform u -- using ~25-31 distance
statistics per representation (155 columns total): marginal
(standardized mean diff, log-variance ratio, skew/kurtosis diff,
normalized KS/CvM, Wasserstein, energy distance, histogram JS, tail
probability diffs) and dependence (ACF/squared-ACF/abs-ACF diffs at
lags 1-20 as z-scores, AR(2) coefficient-vector distance, Ljung-Box
diff, spectral JS distance) plus optional spectral/permutation-entropy
and ordinal-pattern statistics. Sample-size normalization is described
in `distances.py`'s docstring (sqrt(n) scaling for KS/CvM, standard-error
scaling for ACF diffs, pooled-std normalization for distance metrics).

Each series was also tagged with tau, post-break length, and a category
from its genuine OOF ranking errors (baseline = the frozen S1+S2 blend,
bad=rank_error>0.7, good=rank_error<0.35): **easy** (361), **mixed**
(611, neither clearly good nor bad), **both_bad** (11, S1 and S2 both
fail), **s2_rescues** (4), **s1_rescues** (6).

### A methodological correction made mid-study

The first attempt aggregated each family's ~55-80 individual statistic
columns into a single "detectability" score by taking the **max**
percentile-rank across all of them. This is a severe multiple-comparisons
problem: with that many roughly-independent draws, the max is pushed
near 1.0 for almost every series regardless of category. Verified
directly -- under that scheme, "easy" series showed the same ~0.97 mean
score as "both_bad" series, which is not a real finding, just arithmetic.
**Fixed** by using the **mean** percentile-rank within each family (marginal,
dependence, spectral) as that family's score, reserving a max only across
the 3 family scores themselves (a defensible, small multiple-comparisons
scope) for the "detectable by at least one major family" question. All
numbers below use the corrected methodology.

A second, subtler issue surfaced from the representative plots (see
below): very short post-break runways (single-digit n) can produce
dramatic-looking but spurious high "detectability" scores from pure
sampling noise (verified visually: `high_detect_baseline_fails_5125`
has n_post=5 and shows large-looking histogram/ACF spikes that are
almost certainly noise, not signal). The headline numbers below are
reported both with and without a `post_break_len >= 30` filter for this
reason.

## Findings

**1. Which offline distances correlate most strongly with baseline
ranking error?** (Spearman, full 993-series population, so well-powered
despite modest effect sizes). Top result: `ar_residual__log_var_ratio`,
|rho|=0.277 (R^2~=0.077 of rank-error variance). Next: `ar_residual__
tail_prob_diff_2sigma` (0.260), `ar_residual__cvm_stat_norm` (0.235),
`ar_residual__ks_stat_norm` (0.231). Notably, **the raw AR-residual
representation correlates more strongly with failure than the fully
whitened PIT representations** (`pit_z`/`pit_u` versions of the same
statistics land around 0.15-0.22) -- a real, if modest, hint that some
whitening/PIT normalization may be smoothing away part of the very
signal the detector needs (echoes an earlier-session finding from the
whitening ablation work, `docs/preprocessing_results.md`). All
top-25 correlations are marginal-family statistics; the strongest
dependence-family correlate doesn't crack the top 25, though dependence
statistics are not irrelevant (see Finding 5).

**2. Distribution comparison by category.** Both_bad's `pit_z__ks_stat_norm`
median (0.859) is only modestly below easy's (0.957); `ar_ewma_z__
ljung_box_diff` is actually *higher* for both_bad (10.06) than easy
(7.61). Category medians for individual raw statistics are not sharply
separated -- consistent with Finding 1's modest correlation magnitudes,
not a clean bimodal split.

**3. Top-percentile overlap.** With the runway artifact controlled for
(`post_break_len >= 30`, n=8 of the 11 both_bad series -- small, flag
accordingly): **1/8 (12.5%) of both_bad cases reach the top 25% of
detectability by at least one major family; 0/8 reach the top 10% or
top 5%.** Without the runway filter (n=11, contaminated by the small-n
noise artifact): 3/11 (27.3%) top-25%, 0/11 top-10%/5%. Either way, the
overwhelming majority of catastrophic failures do **not** carry
top-tier oracle-detectable signal.

**4. Short vs long post-break runway.** Median split at 216 points.
Mean `overall_detect_score` is 0.686 (short) vs 0.558 (long) *before*
the runway-noise correction -- this gap is now understood to be
substantially a small-sample artifact (Finding above), not a real
"short breaks are more detectable" effect; after restricting to
`post_break_len >= 30`, both_bad's score drops further (0.538), *below*
easy (0.606) and mixed (0.587) medians -- the cleanest single number in
this study.

**5. What kind of signal do both_bad cases have?** Classifying each
both_bad series by which family (marginal/dependence/spectral) is
elevated (threshold: LOW<50th percentile, HIGH>=75th percentile within
family): **moderate_mixed_signal (7/11)** -- neither clearly low nor
clearly high in any family; **intrinsically_low_signal (3/11)** -- low
in all three families; **marginal_only_missed (1/11)**. Zero cases
showed `dependence_only_missed` or `strong_signal_both_families_missed`.
The dominant pattern is an ambiguous middle ground, not a clean
"strong-signal-missed" story.

**6. PCA.** 2 components explain ~87% of variance across the 3 family
scores (62% + 25%). PC1 loads heavily on spectral+marginal (0.59, 0.80),
PC2 on marginal+dependence. Category means in PC space are close
together with heavy overlap (both_bad: [-0.04, 0.01]; easy: [0.00,
0.04]; mixed: [0.00, -0.02]) -- no clean separating direction, consistent
with Finding 2.

**7. Representative plots** (21 total, `artifacts/
intrinsic_detectability_plots/`, 7 per bucket). Visual inspection:
- `high_detect_baseline_fails_1261` (n_post=114, decent runway): a
  genuinely visible PIT-u distributional shift (post-tau mass
  concentrates below u=0.5 with distinct structure) and a real ACF
  shift at lags 2/3/5/10 -- yet the baseline still fails
  (err_baseline=0.628). One of the few plausible "real representation
  gap" cases found.
- `low_detect_baseline_fails_6452` (n_post=356, ample runway): PIT-u
  histograms for pre/post look essentially the same shape, ACF diffs
  are all tiny (<0.04) -- a clean example of a genuinely low-signal
  failure, not a detection failure, even with abundant hindsight data.
- `high_detect_baseline_succeeds_528`: for calibration -- shows what a
  correctly-detected real shift looks like (clear PIT-u peak
  concentration, clear ACF lag-1/2/3 shift), useful as a visual
  reference point for judging the "fails" examples against.
- `high_detect_baseline_fails_5125` (n_post=5): the runway-artifact
  case flagged above -- included deliberately as a cautionary example,
  not evidence of a real representation gap.

## Main decision

The evidence points toward **(A): most baseline failures are genuinely
weak-signal even with hindsight**, not **(B): strong changes our
representation fails to detect** -- though the picture is not clean-cut,
and a real, modest, distinct signal exists supporting a specific version
of (B) worth flagging rather than dismissing:

- The cleanest, artifact-controlled number (Finding 3/4, runway>=30
  subset) shows both_bad detectability *below* the easy/mixed
  population, not above it -- the opposite of what (B) would predict.
- Finding 5's dominant category (7/11, "moderate mixed signal") argues
  against a clean "strong signal missed" narrative for most cases.
- BUT Finding 1's raw-AR-residual-beats-PIT-representation correlation
  pattern, together with the one qualitatively convincing example
  (series 1261), suggests whitening/PIT normalization may be discarding
  a small amount of real, usable signal for a minority of series -- a
  narrower, more targeted version of (B) than "build a stronger general
  detector."

**Recommendation**: prioritize priors/retrieval/calibration-style
improvements over building another general-purpose detector -- consistent
with this session's other findings (the retrieval-calibration result in
`docs/preprocessing_results.md`'s "NEW BEST MODEL" section is a genuine,
if modest, positive result in exactly this direction). The raw-AR-
residual correlation pattern is narrow enough to be worth one targeted,
cheap follow-up (does exposing a *raw*, non-PIT-normalized residual
statistic alongside the existing whitened features help, tested through
the standardized harness) rather than a new detector architecture.

## Quantitative answer

**Is there still substantial observation-level signal left on the table?**

**No, not substantially, and what remains is narrow rather than general.**
Supporting numbers:
- The single best offline detectability statistic explains only
  ~7.7% of the variance in baseline ranking error (Spearman rho=0.277,
  full 993-series population) -- real, but modest.
- Once the small-sample runway artifact is controlled for, catastrophic
  (both_bad) failures show *below-typical* detectability (median
  percentile 0.538 vs 0.606 for easy series) -- failures are biased
  toward the low-signal end, not the high-signal-but-missed end.
- Only 1 of 8 runway-adequate catastrophic failures reaches the top
  quartile of oracle detectability by any measured family; zero reach
  the top decile or top 5%.
- The one identified potential real gap (raw AR-residual statistics
  outperforming their PIT-normalized counterparts at explaining
  ranking error) is a single, narrow, already-actionable lead -- not
  evidence of a large reservoir of undetected signal requiring a new
  general detector.

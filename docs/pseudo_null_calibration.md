# Research Stage 2: Per-Series Pseudo-Online Null Calibration

**Hypothesis**: different series have different natural false-alarm
propensity under the frozen detector -- e.g. series A's stable regime
might naturally produce scores around 0.30-0.40 while series B stays
around 0.05, so treating a raw score of 0.35 as equivalent evidence
across both is suboptimal. Every series' historical segment is
guaranteed no-break; use it to estimate the detector's own null
behavior per series, then calibrate the real online score against that
series-specific null.

**Current research baseline**: ~0.6260 TS-AUC (Stage 0.75's 4-way tree
ensemble + S2 + retrieval calibration).

**Code**: `pseudo_null/safety_checks.py` (Phase 0), `pseudo_null/
generate.py` (Phase 1 pseudo-run generation), `pseudo_null/
validity_test.py` (Phase 1 gate), `pseudo_null/calibrate.py` (Phase
2/3). Artifacts: `artifacts/pseudo_null_trajectories.parquet` (1,024,000
pseudo-run rows), `artifacts/pseudo_null_detector_stats.parquet`
(per-series summary).

## Phase 0: feature-pipeline safety

Added `pseudo_null.safety_checks.check_feature_matrix()`, a generic
assertion run on every generated matrix before any model training:
finite fraction, nonzero fraction, per-column std/min/max/unique count,
sampled rows, and explicit failure conditions (all-zero, all-constant,
>90% constant columns, >50% fillna-replaced). Verified it correctly
raises on a synthetic all-zero matrix and passes a normal one. Applied
to both the pseudo-run feature matrix (1,024,000 x 39, passed cleanly:
96.1% nonzero, 0 constant columns) and the final calibrated-score matrix
(1,017,479 x 6, passed cleanly) -- this check would have caught the
Stage 1.5 all-zeros incident immediately rather than requiring a human
to notice by hand.

## Phase 1: pseudo-run generation

**Scope decision**: the pseudo-null validity gate was tested using
**S1 (XGBoost) alone**, not the full current-best ensemble. S1 dominates
every blend weight found this session (typically 0.7-0.9 combined
across the tree ensemble's S1-derived components), `model.s1_training.
_series_features()` already provides an exact, reusable single-call
implementation of the full causal S1+BOCPD+whitening feature pipeline
for an arbitrary (history, online) pair, and GRU pseudo-scoring would
have required substantially more infrastructure for a first validity
check. If a later phase needs it, this can be extended -- Phase 2/3
below never needed to, since the gate's downstream result was negative.

For each of 2000 val series, the last `4 x H` points of the guaranteed-
clean history (H=128, matching S1's own multiscale window convention)
were split into 4 non-overlapping H-length pseudo-online blocks, each
preceded by everything before it as `pseudo_history` (k=0 nearest the
real online boundary, k=3 furthest -- all 2000 series had history length
>=1001, comfortably above the 4x128+50 minimum, so none were skipped).
For each block, `historical_whitening_fit`/BOCPD/`build_features` were
refit from `pseudo_history` only (never touching real online data) and
scored causally with a **freshly retrained but deterministically
identical** S1 XGBoost (verified bit-exact against the existing frozen
artifact: max_abs_diff=0.000000 on a spot check before trusting anything
downstream).

## Phase 1: the validity gate -- PASSED

**Key gate metric**: `corr(pseudo-null mean score, real pre-break/no-break
false-positive ranking burden)` = **Spearman rho=+0.2277** (Pearson
r=+0.2342), p=7x10^-25, n=1995 series. Per the pre-specified criteria
(<0.1 kill, ~0.2+ continue, ~0.4+ very promising), this is a clean
**MODERATE / continue** result -- real, not a screening-scale fluke
(p-value is not close to any reasonable significance threshold).

The decile table confirms a clean, monotonic relationship: series in
the lowest pseudo-null-mean decile show real false-positive ranking
burden of 0.363; the highest decile shows 0.511 -- a genuine, orderly
gradient, not noise.

Two further findings, both directly actionable per the instructions:

- **Context length has no effect**: pseudo-null score vs. cut index k
  (a proxy for pseudo-history length, since k=0 uses the longest
  available history and k=3 the shortest) is flat (means 0.0917-0.0923
  across k=0..3, regression slope=-0.00007, r=-0.003, p=0.78). No
  context-length correction (options A/B/C in the brief) was needed --
  cutting near the historical end, as specified, already avoids this
  confound entirely, since even the shortest pseudo-history removes at
  most 512 points from a median ~3000-point history.
- **Relative pseudo-time has a large effect**: mean pseudo-null score
  rises nearly 9x within a single pseudo-run, from 0.014 at t=0-8 to
  0.126 at t=64-128 -- even though NOTHING has changed (guaranteed null
  throughout). This confirms the detector's own score inherently drifts
  upward with elapsed online time regardless of whether a break occurs
  (plausibly from BOCPD/CUSUM-style features that mechanically
  accumulate with exposure), and validates the instructed decision to
  condition calibration on time bins rather than a single flat
  per-series offset.

## Phase 2/3: calibration candidates -- KILLED

Built per-(series, time-bin) null statistics (bins 1-8/9-16/17-32/
33-64/65-128, pooling all 4 pseudo-cuts within each bin; 129+ falls back
to the widest available bin since H=128 pseudo-runs don't cover it) and
constructed all 5 requested candidates (A: mean-subtracted, B: z-scored,
C: empirical percentile, D: normal-score transform of C, E: logit-
difference) plus the GLOBAL non-series-specific control.

**Pairwise gate result (alpha=0.05, baseline = current-best 0.6260)**:

| Candidate | fix_rate | break_rate | net_gain | corrective_efficiency |
|---|---|---|---|---|
| A (mean-diff) | 0.01227 | 0.01290 | -0.00063 | 0.4875 |
| B (z-score) | 0.02204 | 0.02404 | -0.00201 | 0.4782 |
| C (percentile) | 0.01918 | 0.02157 | -0.00239 | 0.4707 |
| D (normal-score) | 0.01918 | 0.02157 | -0.00239 | 0.4707 |
| E (logit-diff) | 0.01351 | 0.01402 | -0.00051 | 0.4907 |
| GLOBAL (control) | 0.00932 | 0.00953 | -0.00022 | 0.4942 |

**All six show coin-flip pairwise behavior** (corrective efficiency
0.47-0.49, all within the pre-specified coin-flip tolerance of the
theoretical 0.5) and all show slightly *negative* net gain. Per the
explicit kill rule, this closes the branch immediately -- **no full
blend search was run**, exactly the computational saving the pairwise
gate is designed to provide.

**The GLOBAL control's result is an important, reassuring sanity
check**: since a shared (non-series-specific) monotonic transform at
fixed t cannot change cross-sectional ordering by construction, it
should show ~zero pairwise effect regardless of whether the underlying
hypothesis is true or false -- and it does (0.4942, the closest of all
six to the theoretical 0.5). This confirms the calibration-application
and pairwise-diagnostic pipeline itself is working correctly; the
negative results for candidates A-E are a genuine property of the
signal, not a bug in this implementation.

## Interpretation: why did a real, significant correlation fail to convert?

This is now the **fourth** time this session that a statistically real
correlation between an offline/diagnostic quantity and ranking error
failed to produce pairwise-asymmetric or blend value once tested
properly (after historical phenotype features, the Stage 0.75 random-
subspace tree models, and the Stage 1.5 raw-AR-residual block) -- a
consistent, now well-established meta-pattern for this project. The
most likely mechanism here specifically: the current ~0.6260 ensemble
is *already* 70-90%-weighted toward S1-derived tree models trained on
the same 39-feature matrix the pseudo-null calibration also operates on
-- so even a genuine per-series null-offset correction to S1's own score
is substantially redundant with information the ensemble's dominant
components already encode indirectly (e.g. via `rel_t`, `bocpd_score`,
and whitening's own scale features, all of which already carry some
series-specific calibration signal). A correlation of 0.23 (R^2~=0.05)
was real enough to pass the validity gate, but too small and too
overlapping with existing ensemble information to survive as an
independent correction once blended.

## Success-criteria summary

- Phase 1 gate: rho=+0.23 -- **passed** ("continue" tier).
- Phase 3 full-validation delta: **effectively 0** (candidates never
  reached a formal blend-search delta because the pairwise gate closed
  the branch first; the sign of the raw pairwise net_gain at alpha=0.05
  was uniformly negative for every real candidate).
- Final verdict: **KILL**, per the explicit rule (fix~=break AND, by
  extension, no meaningful full-scale delta expected).

## Saved artifacts (for future variants without recomputing the detector)

- `artifacts/pseudo_null_trajectories.parquet`: every pseudo-run's raw
  score at every pseudo-time t (id, cut, t, pseudo_score) -- 1,024,000
  rows. Sufficient to rebuild any of candidates A-E, try different time
  binning, or extend to more cutpoints/horizons without rerunning the
  detector.
- `artifacts/pseudo_null_detector_stats.parquet`: per-series pooled
  summary (pn_mean/median/std/q75/q90/q95/frac_gt_25/frac_gt_50) joined
  with real pre-break summaries, used for the Phase 1 validity test.

## Not pursued (given the Phase 2/3 result)

GRU/S2 pseudo-scoring and blend-level (rather than S1-alone)
calibration were never built, since Phase 2/3's result on the dominant
S1 component makes it unlikely a blend-level version would behave
differently enough to justify the added infrastructure cost -- consistent
with this session's standing practice of not extending a killed branch's
infrastructure "just in case."

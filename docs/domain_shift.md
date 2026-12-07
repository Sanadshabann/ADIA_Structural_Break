# Research Stage 4: Train/Test Distribution Shift and Validation Relevance

**Question**: does the competition TEST domain look different enough from
our train/validation histories that (a) our validation-based model
selection could be misleading, or (b) a retrain on a re-weighted/adapted
objective would help?

**Current research baseline**: ~0.6260 TS-AUC (heterogeneous tree
ensemble, `raw_ar_features/baseline.py::load_current_best()`).

**Data used**: the only genuine competition-test-domain data available in
this project -- `Data/X_test.reduced.parquet` / `Data/y_test.reduced.parquet`
/ `Data/y_test_index.reduced.parquet`, a 100-series labeled sample (ids
10000-10099). Only `period==1` (historical) values were used to build
features -- no online observations, no test labels leaked into any
feature. Severely imbalanced against the 10,000 train series (100:10000),
so every domain-AUC estimate here carries real small-n sampling
uncertainty, flagged explicitly rather than over-interpreted in either
direction.

**Code**: `domain_shift/build_test_features.py` (history-only feature
extraction for the 100 test-reduced series, reusing the exact Stage 3
pipeline), `domain_shift/part_a_adversarial.py` (Part A),
`domain_shift/part_cd_test_likeness.py` (Parts C/D). Artifacts:
`artifacts/test_reduced_phenotype.parquet`,
`artifacts/test_reduced_representations.parquet`,
`artifacts/adversarial_validation.parquet` (domain + all 8
`p_domain1_{rep}_{model}` OOF probability columns, indexed by id across
both train and test-reduced series).

## Part A: adversarial validation -- can history alone tell train from test?

4 representations (A_phenotype 17 feat, B_whitened 20 feat, C_spectral 5
feat, D_combined up to 56 feat) x 2 models (logistic with
`class_weight="balanced"`, XGBoost with `scale_pos_weight`), strict
5-fold StratifiedKFold OOF, domain=0 (10,000 train) vs domain=1 (100
test-reduced), bootstrap 95% CI on every AUC:

| Representation | Logistic AUC (95% CI) | XGBoost AUC (95% CI) |
|---|---|---|
| A_phenotype | 0.5289 [0.4614, 0.5980] | 0.5091 [0.4404, 0.5763] |
| B_whitened | 0.4854 [0.4152, 0.5559] | 0.5011 [0.4322, 0.5688] |
| C_spectral | **0.5428** [0.4908, 0.5996] | 0.5133 [0.4463, 0.5811] |
| D_combined | 0.5203 [0.4487, 0.5897] | 0.5167 [0.4472, 0.5843] |

**All 8 combinations land in AUC 0.485-0.543. Every single bootstrap 95%
CI straddles 0.5**, including the best point estimate
(C_spectral+logistic, 0.5428). Per the stage's own interpretation bands
(<=0.55 = little evidence of shift; 0.55-0.60 = mild; 0.60-0.70 =
meaningful; >0.70 = severe), this is decisively in the "little evidence
of useful shift" band, and the width of the CIs (driven by n=100
test-domain series) means we can't even confidently rule out AUC<0.5.

**Verdict: no detectable history-side domain shift.** Part B (shift
characterization -- what specifically differs) was skipped per its own
explicit conditional (only warranted if domain AUC > 0.57).

## Parts C/D: does validation-model ranking hold up on more test-like series anyway?

Even with a weak/uncertain domain classifier, the stage brief explicitly
treats **ranking stability across test-likeness** as more diagnostic than
the domain AUC point estimate alone -- a single summary statistic can
hide a real, actionable reordering. So Parts C/D were run in full despite
Part A's negative result.

Used the strongest point-estimate domain classifier
(`p_domain1_D_combined_xgboost`) restricted to the 2000 validation
series, split into test-likeness quartiles (`p_testlike` range
[0.002, 0.827], mean 0.168 -- elevated above the true 100/10100 base
rate because both models used class-balancing, which rescales predicted
probabilities away from the literal prior; only the *ordering* is used
here, not the probabilities as literal posteriors).

**Part C -- TS-AUC by test-likeness subset, 3 components:**

| Subset (n) | old_XGB_S1_alone | S2_alone | current_0.6260_ensemble |
|---|---|---|---|
| all_validation (2000) | 0.6211 | 0.5793 | **0.6260** |
| most_testlike_50pct (1000) | **0.6054** | 0.5538 | 0.6013 |
| most_testlike_25pct (500) | **0.6188** | 0.5787 | 0.6184 |
| least_testlike_25pct (500) | 0.6490 | 0.6002 | **0.6585** |

Ranking is **not** literally identical across subsets: the ensemble wins
on `all_validation` and `least_testlike_25pct`, while S1-alone edges
ahead on `most_testlike_50pct` (+0.0041) and `most_testlike_25pct`
(+0.0004, essentially a tie). S2 is always worst, unambiguously, in
every subset -- that part of the ranking is fully stable.

**Part D -- importance-weighted TS-AUC** (clipped stabilized density-ratio
weights, `w = clip(p/(1-p) / mean, 0.25, 4.0)`, mean weight 0.942,
27.4% of series clipped):

| Component | plain TS-AUC | weighted TS-AUC | delta |
|---|---|---|---|
| old_XGB_S1_alone | 0.6211 | 0.6128 | -0.0083 |
| S2_alone | 0.5793 | 0.5670 | -0.0123 |
| current_0.6260_ensemble | 0.6260 | 0.6107 | **-0.0153** |

Under importance weighting the ensemble's lead over S1-alone (+0.0049
plain) inverts to a small deficit (-0.0021 weighted) -- the same
direction as the quartile-subset flip above.

**Is this flip real, or noise?** A 200-iteration series-level subsample
stability check (~63% subsample of the 2000 validation series each time,
no-replacement-duplication -- see code comment in
`part_cd_test_likeness.py` for why this is a subsample check and not a
textbook bootstrap) on the current-best ensemble alone:

- plain TS-AUC across subsamples: mean 0.6255, 95% range **[0.6098, 0.6406]**
- weighted TS-AUC across subsamples: mean 0.6105, 95% range **[0.5914, 0.6314]**

Both S1-alone's plain (0.6211) and weighted (0.6128) TS-AUC values sit
comfortably **inside** the ensemble's own resampling-noise band, roughly
a third of the way from the low end. The observed subset/weighting
deltas (+0.0004 to +0.0041 in Part C, +0.0021 in Part D) are 1-2 orders
of magnitude smaller than the ~0.03-wide natural subsample variability.
Combined with Part A's own finding that the underlying test-likeness
classifier itself is statistically indistinguishable from a coin flip
(all CIs straddle 0.5, n=100), the most defensible read is: **the
ranking wobble is noise riding on top of an already-noisy shift proxy,
not a robust reordering.**

## Decision: CLOSE, no retraining

Per the stage's explicit Part E gate ("only retrain if strong evidence of
BOTH shift AND ranking change is found"): Part A found no reliable
evidence of shift at all (best CI [0.49, 0.60], n=100), so this
precondition is not met regardless of the small ranking wobble seen in
Parts C/D. **No retraining, no re-weighting of the production objective.**

**Caveat worth keeping on watch, not acting on now**: S1-alone
outperforms the current-best ensemble by a small margin specifically on
the subset of validation series that (weakly) resemble the 100-series
test sample, and this is the *one* place all session where the
0.6225->0.6260 ensemble gain didn't clearly hold up. Given the domain
classifier itself carries no statistical confidence, this doesn't
justify any change today -- but if a larger genuine test-domain sample
ever becomes available, it would be worth re-running Parts A/C/D with it
before trusting the ensemble gain unconditionally on the real leaderboard.

**Part F (validation policy)**: continue using the full 2000-series
validation set and the current model-selection criteria as-is. No
subset restriction or importance-reweighting is adopted for future
research-stage decisions -- the weighted/subset numbers above are
reported for transparency, not as the operative metric.

## Summary across Stage 4

| Part | Question | Result |
|---|---|---|
| A | Domain AUC (history-only, train vs. 100 test-reduced) | 0.485-0.543, all CIs straddle 0.5 -- no shift |
| B | Shift characterization | Skipped (Part A never exceeded 0.57 gate) |
| C | Model ranking across test-likeness quartiles | Mostly stable; S1-alone edges ensemble on 2/4 subsets by <=0.004 |
| D | Importance-weighted TS-AUC | Ensemble's weighted lead over S1-alone flips to a small deficit (-0.0021), within the ensemble's own ~0.03 subsample noise band |
| E | Retrain? | No -- shift precondition not met |
| F | Validation policy | Unchanged: full 2000-series validation set |

This closes Stage 4. Sixth research branch this session with a
decisive, documented, numerically-grounded conclusion (after Stage 1
partial-positive, Stages 1.5/2/3/3.1 kills, and now Stage 4's "no action
needed" close).

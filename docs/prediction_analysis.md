# Best/Worst Case Analysis — Three-Way Ensemble (0.5898 TS-AUC)

Code: `scripts/analyze_predictions.py` (regenerates val-set predictions,
computes per-series MAE between predicted score and the true 0/1 step
label), `scripts/plot_best_worst.py` (the figures below). Per the
methodology `modeling_approaches.md` itself calls for: "plot raw series,
true breakpoint, predicted score — exposes pathological models quickly."

**Caveat on the selection metric**: per-series MAE is a diagnostic proxy,
not the actual competition metric (TS-AUC is cross-sectional across series,
not a per-series quantity). As the plots below show, it has its own biases
— worth reading the finding, not just the ranking.

## Finding 1 — "Best" cases are mostly just easy, not well-detected

[`docs/figures/best_break_detection_cases.png`](figures/best_break_detection_cases.png)

All 3 lowest-MAE break series (ids 2267, 9619, 1785) have their break at or
within ~1 step of the *very last* online observation (online step 93/94,
14/15, 13/14). The true label is 0 for nearly the entire window, so keeping
the score low the whole time — which the model does — scores as "great" by
MAE almost by construction, regardless of whether the model detected
anything. This is a real limitation of the MAE proxy: it rewards being
right on an easy, heavily-imbalanced-toward-negative case, not necessarily
detection skill.

## Finding 2 — Worst break cases: immediate, subtle breaks in short windows are essentially undetected

[`docs/figures/worst_break_detection_cases.png`](figures/worst_break_detection_cases.png)

All 3 highest-MAE break series (ids 9177, 8001, 7857) break at **online
step 0** — the break coincides with the very first online observation, so
every single point is a true positive. The online segments are also short
(19–86 points). The model's score stays at 0.02–0.08 throughout — it
essentially never detects these at all. Visually, the online segment (orange)
doesn't look dramatically different in scale from the historical segment
(blue) — these look like **subtle** breaks (a modest shift in variance,
shape, or dependence rather than an obvious mean jump), which combines badly
with two structural handicaps: (a) breaking at t=0 gives window/expanding-
based features (S1) and the BOCPD prior zero "before" online context to
compare against, and (b) short online segments give little time to
accumulate evidence even if the effect were stronger. **This is a genuine,
actionable blind spot**: immediate + subtle + short is close to a worst case
for every method in this project's toolkit (S1's rolling windows need
several points to populate; BOCPD's posterior needs a few updates to move
away from the historical-seeded prior).

## Finding 3 — Worst no-break cases: false-alarm "creep" on long, volatile series

[`docs/figures/worst_no_break_false_alarm_cases.png`](figures/worst_no_break_false_alarm_cases.png)

All 3 highest-MAE no-break series (ids 4780, 8256, 6985) are long (700–800
online points) and visibly heavy-tailed/volatile (large spikes in both
historical and online segments). The predicted score **climbs steadily from
~0 to ~0.5–0.7 over hundreds of steps despite the true label staying at 0
the entire time** — a slow-building false alarm, not a sharp misfire.

Two likely contributors, both worth checking directly next:
1. **BOCPD's hazard prior**: a constant hazard rate implies a rising *prior*
   probability of "already broken" as more online steps pass without strong
   contrary evidence — exactly the kind of monotonic-in-t drift that (per
   the `pipeline_v1.md` metric-bug lesson) TS-AUC is designed to not reward,
   but which still shows up as poor *calibration* even where ranking is fine.
2. **Volatility/heavy-tailedness mimicking a break**: these series' large,
   frequent spikes may look statistically "surprising" relative to the
   historical fit in a way that resembles a real distributional shift to
   window-based/BOCPD features, even though the series' *generating process*
   hasn't actually changed — i.e. the model may be conflating "unusually
   wide/heavy-tailed but stationary" with "distribution has shifted."

## Practical implications for next steps

- The MAE-based lens shows the model is not failing randomly — it fails in
  two identifiable, opposite ways: **under-confident on immediate/subtle/
  short breaks**, and **over-confident (drifting) on long, volatile
  non-breaks**. A single global recalibration won't fix both; they call for
  different fixes.
- For Finding 2: consider a feature/model change specifically aimed at t=0
  or near-t=0 detection — e.g. a direct one-sample test comparing `x_0`
  itself (and the first few points) against the full historical distribution
  with no windowing requirement, since window-based features are structurally
  blind here.
- For Finding 3: consider damping BOCPD's hazard-driven drift for long
  series (e.g. a much larger `hazard_lambda`, or a hazard that decreases
  rather than stays constant once a long run without evidence has
  accumulated) and/or adding a feature that explicitly normalizes "how
  volatile is this point" by the series' *own* historical volatility
  distribution (already partly covered by z-scoring, but evidently not
  enough for the heaviest-tailed series).

## Update: fixes attempted for Findings 2 and 3

**Finding 3 (long-series creep) — root cause confirmed and partially fixed**
(`scripts/analyze_hazard.py`, `scripts/test_time_feature.py`). BOCPD's score
is `1 - P(still original run)`, and under the constant-hazard prior *alone*
(no data at all), that probability decays geometrically with elapsed steps:
at `hazard_lambda=100` (an earlier default), `P(still original)` at t=700 is
already 0.0009 -- i.e. the prior alone predicts "broken" with near-certainty
for any long series regardless of the data, which is exactly the observed
creep. The caches already use `hazard_lambda=1000` (softens this to 0.50 at
t=700), but the downstream XGBoost never sees elapsed time, so it can't tell
hazard-driven drift apart from genuine evidence. Giving it `rel_t` and
`log1p(rel_t)` as explicit features fixes part of this: TS-AUC restricted to
each series' last third of its online window (where the creep concentrates)
improved **0.6077 -> 0.6130**, while overall TS-AUC was unchanged (0.5916 ->
0.5919, expected since that subset is a small fraction of all rows). Kept.

**Finding 2 (near-t=0 blind spot) — mitigated, not solved**
(`s1/features_fastwarm.py`, `scripts/test_fastwarm_full.py`). Lowered
`min_periods` on the scale/distribution/dependence rolling features from
3-8 (dependence needed `5+lag`) down near the theoretical minimum (2-4), so
short online segments get *some* signal almost immediately instead of
staying at exactly zero for the first several steps. Tested at full scale
(10k series, 186 short-(<=100pt)+early-(<=15 step) series in val -- the
first smoke test at 1000 series only had 18 series here and was pure noise):
overall TS-AUC basically unchanged (0.5916 -> 0.5908), and TS-AUC on the
targeted short+early slice improved **0.4614 -> 0.4819** -- a real move in
the right direction, but **still below random (0.5)**. Conclusion: this
regime's blind spot is not primarily a warm-up-latency artifact that faster
features can fix -- a handful of points genuinely doesn't carry enough
statistical power to detect a *subtle* variance/shape/dependence shift, as
opposed to a mean shift (which `loc_z_mean_exp` already catches from t=0).
Given the marginal, incomplete gain and the slight (noise-level) overall
cost, **not adopted** into the pipeline; flagging as a confirmed, likely
intrinsic limitation of this feature family rather than a bug to keep
chasing with more tuning.

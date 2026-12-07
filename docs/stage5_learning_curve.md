# Research Stage 5: is S1 data-limited or objective-misaligned? (2026-09-24)

**Question**: the gap to the ~0.66 leaderboard benchmark is ~0.034. Before
building augmentation / 2025-edition-data pipelines or new objectives,
check whether S1 (the 39-feature XGBoost, 0.6211) is still data-limited,
and whether its uniform-row-weight logistic objective is misaligned with
TS-AUC.

**Code**: `scripts/learning_curve_and_weighting.py` (same features, split,
seed and XGBoost config as `scripts/test_alt_models_full.py`; GPU hist).
Fresh-ramp val preds: `artifacts/stage5_fresh_ramp_val_preds.parquet`.
(Learning-curve and ts_balanced preds were not saved -- that run crashed
before its save step; those numbers come from its log.)

## Learning curve (uniform weights, fixed 2000-series val)

| train series | TS-AUC | gain vs previous |
|---|---|---|
| 1000 | 0.5864 | |
| 2000 | 0.6036 | +0.0172 |
| 4000 | 0.6155 | +0.0119 |
| 8000 | **0.6211** | +0.0056 |

The 8000 row reproduces the historical 0.6211 exactly. Each doubling gives
roughly half the previous gain; extrapolating, a further doubling is worth
~+0.003 and the asymptote for this feature set + model is ~0.627.
**More training series (augmentation, 2025-edition data) cannot close a
0.034 gap for S1** -- at most ~+0.005. Not pursued for S1.

## Row weighting (8000 train series)

| weighting | TS-AUC | delta |
|---|---|---|
| uniform (baseline) | 0.6211 | |
| ts_balanced (per-rel_t class balancing: pos rows ~ n_neg(t), neg rows ~ n_pos(t)) | 0.6168 | -0.0043 |
| fresh_ramp_8 (positives with t-tau<8 ramp 1/8 -> 1) | 0.6195 | -0.0016 |
| fresh_ramp_32 | 0.6204 | -0.0007 |
| fresh_ramp_128 | 0.6211 | 0.0000 |

Both killed. Pointwise pair-count balancing hurts (same direction as the
earlier unweighted `rank:pairwise` failure); down-weighting
near-undetectable fresh post-break rows is neutral-to-harmful.

## Conclusion

S1's ceiling is set by its **features/signal**, not by data volume or the
training objective. Closing the gap requires a genuinely new signal
source. Bug note: the first run crashed because `since_break` is negative
for pre-break rows of break series, giving them negative weights -- fixed
by restricting the ramp to `target == 1`.

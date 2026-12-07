# EDA Findings — ADIA Structural Break Challenge (Real Time Edition)

Analysis date: 2026-09-10. Data used: `Data/X_train.parquet`, `Data/y_train.parquet`,
`Data/y_train_index.parquet`, and the reduced local test set.

## ⚠️ §6's TS-AUC numbers are invalid (2026-09-11 correction)

The ad hoc `ts_auc()` used for §6 grouped predictions by *absolute* time
index instead of each series' own *relative* online step — see
[`pipeline_v1.md`](pipeline_v1.md)'s correction notice for the full
explanation and the fix (`scripts/metrics.py`). This inflated every number in
§6's table, mainly by letting the model use "elapsed time so far" (via
features like `n`) as a shortcut that the real metric — which only ever
compares series at the identical relative step — makes uninformative by
construction. Treat §6 as directionally useful only (relative ranking of
"weak stats < GBM"), not as calibrated TS-AUC values. Corrected full-scale
numbers are being tracked in `pipeline_v1.md`.

## 1. Data schema (reverse-engineered)

`X_train.parquet` is indexed by `(id, time)` with columns `value` (float32) and `period`
(int: `1` = historical segment, `2` = online segment). `time` is a single running index
per series — the online segment continues numbering from where the historical segment
left off (verified: `hist_len = tau - tau_index` exactly, for every series checked).

- **10,000 training series** (`id` 0–9999). Reduced local test set: 100 series (`id`
  10000–10099), no overlap with train.
- `y_train_index.parquet` (one row per series): `tau_index` (0-indexed position of the
  break *within the online segment*, or `-1` if none) and `tau` (the same break position
  in absolute `time` units).
- `y_train.parquet` (one row per `(id, time)` **in the online segment only**): binary
  `target`, which is `0` before `tau` and `1` from `tau` onward — i.e. it's literally the
  cumulative label the metric wants us to predict. Confirmed all-zero for every
  no-break series.

## 2. Series structure

| Quantity | Min | Median | Mean | Max |
|---|---|---|---|---|
| Historical segment length | 1,000 | 2,998 | 3,000 | 5,000 |
| Online segment length | 10 | 502 | 504 | 999 |

Both are close to **uniform** over their documented ranges (see
`figures/distributions.png`, left/middle panels) — no hidden clustering by length.

**Break prevalence:** 4,967 / 10,000 (49.7%) series contain a break — matches the
documented 50/50 design almost exactly, so class balance is a non-issue at the series
level.

**Break position (`tau_index`)** is **not** uniform over the online segment — it's
heavily front-loaded (right panel of `distributions.png`): density decays roughly
exponentially, median position 184, but a long tail out to 984. Practical implication:
early online steps carry more "this could be right after a break" cases, but also more
"break hasn't happened yet" cases for the ~50% with no break — both classes are present
at every step, so per-step AUC stays well-defined almost throughout.

## 3. Normalization (confirms the FAQ)

Per-series z-scoring uses **historical-segment mean/std only**, frozen before the online
stream starts:
- historical `value` per series: mean ≈ 0 (~1e-11), std ≈ 1.0001–1.0005 (verified across
  all 10,000 series, essentially exact).
- This means **any deviation of the online segment from mean 0 / std 1 is itself signal**
  — a naive "does the online window still look standard-normal" test has a real,
  if weak, edge (see §5).

## 4. Break types are diverse and mostly *not* visually obvious

Plotting random break vs. no-break series side by side (`figures/examples.png`), the
break point is **not visible to the naked eye** in most cases — confirming the challenge
doc's claim that breaks span mean/variance/distribution-shape/dependence changes, not
just obvious level shifts. Per-series moment diagnostics on the historical segment show
extreme diversity in generating processes:

- **Skewness**: ranges from −25 to +69 across series (median ≈ 0.02) — most series are
  near-symmetric, but a meaningful tail is strongly skewed.
- **Excess kurtosis**: ranges from −1.6 to +4,784 (median 0.22) — a subset of series are
  extremely fat-tailed (likely real-world financial/sensor data or heavy-tailed
  synthetic generators), most others close to Gaussian.
- **Lag-1 autocorrelation** (historical segment): ranges from −0.99 to +0.998 (median
  0.009) — series range from strongly mean-reverting to strongly persistent (near
  unit-root) to i.i.d. noise.

**Implication:** a one-size-fits-all statistic (e.g. plain mean-shift CUSUM) will not
work uniformly; features/models need to be robust across very different noise regimes,
or condition on estimated series properties (e.g. normalize test statistics by the
series' own historical tail behavior / autocorrelation).

## 5. TS-AUC weighting over time (important for modeling priorities)

The metric weights each online step `t` by `n_pos(t) · n_neg(t)`, summed and normalized.
Computed exactly over the training set (`figures/ts_auc_weight.png`):

| Step range `t` | Share of total TS-AUC weight |
|---|---|
| 0–50 | 3.9% |
| 50–100 | 8.0% |
| 100–200 | 19.6% |
| 200–300 | 19.7% |
| 300–500 | 29.7% |
| 500–1000 | 19.1% |

Weight is **low at t≈0** (almost no positives yet, since breaks are rare in the first few
steps relative to all-still-negative series) and **not concentrated at the very start**
as one might assume — it peaks in the t≈100–500 range, where the mix of already-broken
and not-yet-broken series is most balanced, before decaying as fewer long series remain
"alive." **Practical implication:** don't over-optimize purely for instant (t=0) break
detection at the expense of steady, well-calibrated confidence in the 100–500 step
range — that's where most of the score comes from. Very late steps (>500) still carry
~19% of weight despite only ~5,000/10,000 series surviving that long, so long-horizon
calibration still matters, just less.

## 6. Quick baseline sanity checks (establishes an achievable floor, not a target)

Using only the historical-segment-implied null (mean 0, std 1), computed cheaply and
incrementally per step on the online segment, evaluated via proper TS-AUC on a 80/20
group-split-by-id validation set:

| Approach | TS-AUC (val) |
|---|---|
| \|expanding-window z-score of mean\| (raw, no fitting) | 0.526 |
| \|expanding-window variance z-score\| (raw, no fitting) | 0.574 |
| Logistic regression on 5 expanding-window moment features | 0.599 |
| + rolling-window (last 20/50 pts) mean/var features, logistic regression | 0.579 |
| **Same 7 features, HistGradientBoosting** | **0.688** |

Takeaways:
- **Expanding-window (from t=0) moment statistics carry weak signal alone** (~0.53–0.60).
  This is expected: many breaks are not pure mean/variance shifts (see §4), and an
  expanding window dilutes a late-occurring shift.
- **A nonlinear model over even a handful of cheap features already reaches ~0.69**,
  confirming there's real, learnable signal beyond naive statistical tests, and that
  tree ensembles pick up interactions/thresholds the linear model misses (e.g. the shape
  of the variance-vs-window-length relationship differs pre/post break).
- This ~0.69 is a **floor**, achieved in a few minutes with 7 hand-picked features and no
  hyperparameter tuning, no use of the historical segment's higher moments/ACF, no
  windowed KS-style distributional comparison, and no per-series conditioning. Real
  headroom is expected from richer features (§ plan).

## 7. Practical / engineering constraints to design around

- **True streaming interface**: `infer()` must consume the online segment one point at a
  time via `yield`, cannot re-read it, and must yield a score after every point. Any
  chosen model must maintain **compact incremental state** (running sums, buffers of
  bounded size) rather than recomputing features from scratch each step — required for
  the 15h/week compute budget at 10,000×~500 steps scale, and enforced by the platform.
- **Determinism**: predictions must match within 1e-8 on reruns of 10% of the data — rules
  out unseeded randomness at inference time (fine for our sklearn/GBM/torch baselines as
  long as we fix seeds and avoid nondeterministic GPU ops at inference).
- **Process-level parallelism only**: `INFER_PARALLELISM` forks whole processes per
  shard of series; each process still handles its series' points sequentially. Memory
  budget must account for `n_processes × per-process model RAM`.
- **No free lunch from pretraining large opaque models**: submissions ship code, and
  pretrained-model weights without matching training code are ineligible for rewards —
  any foundation-model approach needs a legitimate, reproducible `train()`.

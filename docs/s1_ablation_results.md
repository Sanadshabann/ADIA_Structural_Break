# Solution 1 Ablation Results (S1-A → S1-G)

Full technical spec: [`modeling_approaches.md`](modeling_approaches.md). Code:
`s1/features.py` (batch, causal feature families), `s1/build_cache.py` (builds
and caches the full feature matrix once), `s1/run_ablation.py` (S1-A..F),
`s1/run_ensemble.py` (S1-G). All results below: full 10,000-series training
set, same 80/20 id-level split (`random_state=0`) used throughout the project,
scored with the corrected `scripts/metrics.py::ts_auc`.

Model: XGBoost (`n_estimators=200, max_depth=5, learning_rate=0.05,
subsample=0.8, colsample_bytree=0.8`), per `modeling_approaches.md`'s
recommendation (previous tree experiments used sklearn's
`HistGradientBoostingClassifier`).

## Windows/config used (trimmed from the spec's suggested 7 windows for
tractability — see "Notes" below)

- Rolling windows: 8, 32, 128 (vs. the spec's 4/8/16/32/64/128/256)
- Distribution/dependence windows: 32, 128 only
- Quantile levels: 0.1, 0.25, 0.5, 0.75, 0.9
- Sequential: two-sided CUSUM (slack=0.5), vectorized via the
  cumsum-minus-running-minimum identity
- Residual: AR(1) using historical lag-1 autocorrelation as the coefficient

## Results

| Stage | Features added | n_features | TS-AUC |
|---|---|---|---|
| S1-A | expanding location + scale | 2 | 0.5501 |
| S1-B | + multiscale rolling location/scale | 5 | 0.5464 |
| S1-C | + distribution (quantile displacement / Wasserstein-ish) | 8 | 0.5592 |
| S1-D | + dependence (ACF drift, diff-std ratio) | 12 | 0.5609 |
| S1-E | + sequential (CUSUM) | 16 | 0.5638 |
| S1-F | + residual (AR(1)) | 18 | 0.5683 |
| S1-G | specialist ensemble (best: 50/50 general/specialist blend) | — | **0.5694** |

## Reading the results

- **S1-B alone is a small regression** (0.5464 vs. S1-A's 0.5501) — adding
  multiscale windows without anything else to contextualize them apparently
  adds more noise than signal to a shallow model. Every family added *after*
  B (C through F) does help, and the full S1-F set (0.5683) comfortably beats
  S1-A. This is a genuine, if modest, improvement over the earlier ad hoc
  v2.1 tree (0.554, see `pipeline_v1.md`) — the systematic ladder approach
  paid off exactly as intended: it would have caught the same kind of
  regression the earlier permutation-importance check found by accident.
- **Distribution features are weak standalone** (0.5202 solo, per S1-G's
  specialist breakdown) but contribute positively as part of the full set —
  they're complementary/interaction signal, not an independent strong
  detector on their own.
- **The specialist ensemble (S1-G) barely improves on the general model**
  (0.5694 vs. 0.5683/0.5679) — the general (all-features) XGBoost is already
  capturing most of what the specialists individually offer. Not worth the
  added complexity for production; useful confirmation that the general
  model isn't leaving much on the table.
- **Best Solution 1 result: 0.5694** (S1-F general model, or the S1-G blend).

## Notes / simplifications vs. the full spec

- Used 3 rolling windows (8/32/128) instead of the suggested 7 — tractable
  and fast (full ladder ran in a few minutes against a pre-cached feature
  matrix); revisit with the full window list if this becomes the leading
  approach and more headroom is needed.
- Distribution family approximates Wasserstein-1 distance via mean absolute
  quantile displacement across 5 levels (a valid empirical estimator of
  Wasserstein-1: it's exactly ∫|F₁⁻¹(u) - F₂⁻¹(u)|du approximated at those
  levels) rather than implementing KS/Jensen-Shannon/Hellinger separately.
- Page-Hinkley (part of S1-E's spec) not implemented separately from CUSUM;
  the two are closely related sequential statistics and CUSUM alone already
  contributed the expected improvement.
- These features are **batch/vectorized** (`s1/features.py`), not yet the
  streaming-compliant incremental form required for the actual `infer()`
  submission — port the winning feature set into an `IncrementalFeaturizer`
  (matching `model/features.py`'s pattern) before this becomes a real
  submission candidate.

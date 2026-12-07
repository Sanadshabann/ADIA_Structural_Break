# Executive Plan — ADIA Structural Break Challenge (Real Time Edition)

Written 2026-09-10. Deadline: **October 1, 2026, 16:00 UTC** → ~3 weeks. Local resources:
1 GPU (RTX 5000 Ada, 16GB VRAM) for experimentation; platform compute budget is capped at
**15h/week**, refreshing every Wednesday — so the cloud is for validated candidates, the
local GPU is for the bulk of iteration.

Grounding for this plan: see [`eda_findings.md`](eda_findings.md). Key facts that shape
it: breaks span mean/variance/distribution/dependence changes and are mostly invisible to
naive statistics (raw moment z-scores only reach ~0.53–0.60 TS-AUC); a 7-feature GBM
already reaches **~0.69** in an afternoon, so there's a strong, learnable signal and real
headroom; TS-AUC weight peaks around online steps 100–500, not at t=0; and the interface
is a strict one-point-at-a-time stream requiring incremental state and determinism.

## Guiding principles

1. **Get a real, submittable, streaming-compliant baseline in week 1**, even a mediocre
   one. Leaderboard feedback and the platform's own scoring are ground truth — don't
   over-invest in local-only iteration before confirming the pipeline is correct end to
   end (interface, determinism, runtime budget).
2. **Optimize for ranking, not calibration.** TS-AUC only cares about relative order of
   scores within each time step. Prefer pairwise/ranking losses over plain
   cross-entropy/MSE where feasible; don't spend effort on probability calibration.
3. **Respect the causality of the stream in local evaluation.** Any feature/model that
   uses information beyond "historical segment + online points seen so far" will look
   great locally and fail (or quietly leak) on the platform. Build the local harness to
   physically enforce this before trusting any number from it.
4. **Cheap, diverse features first; complexity only where it earns its keep.** The
   biggest jump so far (0.60 → 0.69) came from switching the *model* (linear → GBM) on
   the *same* small feature set — feature diversity and model capacity both matter, but
   check cheap wins before reaching for deep learning.

## Week 1 (Sep 10 → Sep 17): Foundation + first submission

- **Local evaluation harness**: exact TS-AUC implementation (per-step weighted AUC as in
  `eda_findings.md` §5), group-split by `id` (80/20, maybe 5-fold), and a *streaming
  simulator* that only exposes points up to the current step — use this to sanity-check
  every model before trusting its local score.
- **Reference `train()`/`infer()` skeleton** matching the platform's required interface
  now, not later — wrap even the crude baseline in it, run it through the official local
  testing tool, and confirm: determinism (rerun ≈ same output to 1e-8), no
  double-read of the online iterator, runtime within budget on the full 10k-series local
  extrapolation.
- **Baseline model**: expand the feature set already prototyped (expanding + rolling
  window mean/var/z-scores) with a handful of cheap additions — rolling skewness/
  kurtosis, lag-1/lag-2 autocorrelation drift, a windowed KS or Cramér–von Mises
  statistic vs. the historical empirical distribution, quantile-crossing counts — feed
  into LightGBM/XGBoost. Target: comfortably beat the 0.69 floor.
- **First cloud submission** by end of week — establishes real leaderboard position and
  confirms nothing is lost in translation (local harness vs. official one).

## Week 2 (Sep 17 → Sep 24): Two priority solutions, run as parallel tracks

Full technical spec: **[`modeling_approaches.md`](modeling_approaches.md)**. Summary:

- **Solution 1 (Priority 1) — statistical feature ensemble**: multiscale
  (windows 4–256 + full prefix) comparisons of the online segment against the
  historical regime — location, scale, distribution-shape (KS/Wasserstein/
  quantile displacement), dependence/ACF drift, sequential CUSUM/Page-Hinkley,
  forecast-residual features — feeding XGBoost/LightGBM. Refactor the current
  `model/features.py` prototype into the doc's **ablation ladder (S1-A…S1-G)**
  rather than continuing to bolt features on ad hoc — the permutation-importance
  check on the current prototype already caught 2 net-negative features
  (`hist_skew`, raw `hist_acf1`) that a proper ablation would have flagged
  systematically. This is the higher-priority, higher-precedent track (won the
  2025 edition in spirit); build it out first/most.
- **Solution 2 (Priority 2) — historical encoder + causal GRU**: a CNN/pooling
  encoder over the historical segment (concatenated with explicit historical
  stats) feeding a causal GRU over incremental online features, with three
  scoring variants to compare empirically (unconstrained / soft-monotonicity
  penalty / hazard-based cumulative probability — **do not assume monotonicity
  is optimal**, a false alarm that can't be retracted may hurt TS-AUC more than
  it helps). Add a within-timestep pairwise ranking loss once a BCE baseline
  works. New code, GPU-resident (16GB VRAM is ample — the dataset is small by
  deep-learning standards; the real constraint is cloud inference latency at
  10k series × ~500 steps, not training compute).
- Both tracks: split by whole `series_id` (never by row), simulate true online
  inference in validation, log every ablation's config/features/params/overall
  TS-AUC/TS-AUC-by-timestep-range/runtime/**out-of-fold predictions** — OOF
  predictions are required before any ensembling in Week 3, not optional
  bookkeeping.
- **Second/third cloud submissions**, timed around the Wednesday quota refresh, to keep
  leaderboard feedback flowing without burning the 15h/week budget on unvalidated ideas.

## Week 3 (Sep 24 → Oct 1): Ensembling, robustness, and lock-in

- **Ensemble Solution 1 + Solution 2** using out-of-fold predictions only
  (`s_t = α·s_t^tree + (1-α)·s_t^GRU`, `α` tuned on OOF TS-AUC) — check the two
  tracks' errors are actually different before assuming the blend helps; try
  simple averaging before stacking, and never stack on in-sample predictions.
- **Robustness pass**: edge cases from the length distributions (10-step online
  segments, 999-step ones), heavy-tailed/pathological series (kurtosis outliers found in
  EDA), confirm the incremental state never leaks future information and memory/CPU
  scale linearly with `INFER_PARALLELISM`.
- **Determinism + runtime audit** against the actual constraints (1e-8 tolerance on a
  10% rerun; total time budget) — treat this as a release gate, not an afterthought.
- **Final submission** with a few days of buffer before Oct 1, 16:00 UTC, in case of
  platform issues.

## Explicitly deprioritized / optional

- **Data augmentation** (`data_agumentation_plan.md`: online-prefix truncation, historical/online boundary shifting, historical cropping, affine/noise/break-magnitude perturbation): deliberately deferred until a best modeling approach is found -- augmenting a still-undetermined architecture/feature-set risks tuning augmentation policy around the wrong thing. Revisit once Solution 1's ablation ladder and Solution 2's remaining variants have a clear winner.
- **2025 edition dataset** as auxiliary data: allowed per the FAQ but designed for a
  different task (break always at a known boundary, one score per series). Possibly
  useful for pretraining a general series encoder later; not worth early time.
- **Foundation models for time series** (Chronos/TimesFM/Moirai-style pretrained
  encoders) as frozen feature extractors: superseded in priority by
  `modeling_approaches.md`'s two solutions, which have clearer precedent and a
  cleaner reproducible-`train()` story. Revisit only if both solutions plateau.
- **Heavy hyperparameter search on the cloud**: keep it local (GPU + CPU) given the
  15h/week cloud cap; only push validated configs to the platform.

## Immediate next actions

1. ~~Build the streaming-faithful local TS-AUC evaluation harness.~~ **Done** —
   see [`pipeline_v1.md`](pipeline_v1.md). Validated determinism (exact match on
   rerun), causal-only feature computation, and runtime (~2.5h projected for the
   full cloud-scale test set, single process — well inside the 15h/week budget).
2. ~~Wrap the current ~0.69 GBM baseline in the required `train()`/`infer()` interface
   and run it through local testing tooling.~~ **Done**, but see item 3 — the 0.692
   number this produced turned out to be invalid.
3. ~~Found and fixed a real bug in the TS-AUC implementation~~ (2026-09-11..14):
   it grouped by *absolute* time instead of each series' *relative* online step,
   letting models exploit "elapsed time so far" as a free ranking shortcut — see
   [`pipeline_v1.md`](pipeline_v1.md)'s correction notice. **Confirmed correct
   numbers, both at full 10,000-series scale**: tree v2.1 (`model/`) **0.554**,
   GRU S2-A (`model_gru/`) **0.559** — both barely above chance, and both
   plateaued (ablations so far, including the tree's ad hoc feature-richness
   pass and 15 epochs of GRU training, aren't finding much beyond what a naive
   model would). Also found and worked around an operational risk: running
   tree + GRU full-scale jobs concurrently starved this machine's ~15GB RAM,
   causing 13.5 hours of silent thrashing on the tree job — see pipeline_v1.md's
   operational-risk note, including why this matters for the actual cloud
   submission too.
4. ~~Complete the full S1 (S1-A…G) and S2 (S2-B…H) ablation ladders.~~
   **Done (2026-09-14)**. Results: [`s1_ablation_results.md`](s1_ablation_results.md),
   [`s2_ablation_results.md`](s2_ablation_results.md),
   [`final_ensemble_results.md`](final_ensemble_results.md). Summary:
   - S1 best: **0.5694** (S1-G specialist ensemble; systematic ladder beat the
     ad hoc v2.1 tree's 0.554, and caught a real regression at S1-B the way
     ad hoc iteration wouldn't have).
   - S2 best: **0.579** (S2-B, CNN historical encoder — confirms H3). Hazard
     scoring (S2-G) confirmed H5 (strict monotonicity hurts, 0.52). Ranking
     loss (S2-H) helped meaningfully over plain BCE on the same architecture
     (0.575 vs S2-A's 0.566 peak) — partial support for H7.
   - **Ensemble (S1 + S2-B): 0.5767**, beating both alone — confirms H8.
     Caveat: used S2-B's final-epoch weights (0.566), not its peak-epoch
     checkpoint (0.579) — no early stopping / best-checkpoint saving was
     implemented, so the ensemble number is likely an underestimate.
   - Also found: concurrent GPU (PyTorch) jobs crash on this WSL2 setup
     (unlike concurrent CPU+GPU, which works fine) — see pipeline_v1.md.
5. ~~Try genuinely different paradigms (not more S1/S2 tweaks): BOCPD,
   GLR-CUSUM, foundation model embeddings.~~ **Done (2026-09-14)** — see
   [`different_approaches_results.md`](different_approaches_results.md).
   **New project best: S1 + BOCPD score = 0.5855 TS-AUC** (up from S1-G's
   0.5694 and the S1+S2-B ensemble's 0.5767). Key finding: BOCPD ranks
   near-random *standalone* (~0.51, cross-sectional baseline noise swamps
   real per-series signal) but adds substantial complementary information
   as an XGBoost feature. GLR-CUSUM (0.541 standalone) added nothing on top
   of S1 (redundant with existing distribution/CUSUM features). Chronos
   frozen-embedding distance showed no signal at all (~0.50) — negative
   result, not pursued further.
6. ~~Three-way ensemble S1+BOCPD+S2-B.~~ **Done (2026-09-14)** —
   `scripts/final_ensemble_v2.py`. **0.5898 TS-AUC** (alpha=0.8 toward
   S1+BOCPD, small remaining contribution from S2-B).
6b. ~~Add Kaggle-forum-suggested features (tail-mass, multi-lag ACF,
   AR(1) residual CUSUM) to S1.~~ **Done (2026-09-14, same day)** — 27
   features (was 20). S1 alone: 0.5755 (+0.0076). Stacks with BOCPD:
   S1+BOCPD = 0.5916 (+0.0061 on top). **New three-way project best:
   0.5951 TS-AUC** (alpha=0.8). Full detail in
   `different_approaches_results.md`.
7. **Next**: (a) understand *why* BOCPD is complementary to guide further
   feature design; (b) add early stopping to the GRU scripts and use S2-B's
   true best checkpoint (currently using final-epoch weights, weaker than
   its 0.579 peak) in the next ensemble pass; (c) revisit
   `data_agumentation_plan.md` now that a leading approach exists; (d) port
   winning research code into the streaming `train()`/`infer()` contract for
   an actual submission.
7. Install `crunch-cli` and validate against the platform's own local testing
   tool once a competition token is available — our harness is a faithful
   reimplementation of the documented contract, not the official grader.

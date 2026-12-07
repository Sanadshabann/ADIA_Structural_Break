# Pipeline v1 — Streaming-Compliant Baseline

Validates the "Immediate next actions" from [`executive_plan.md`](executive_plan.md):
a real `train()`/`infer()` implementation matching the exact contract in
`Challenge_doc.md`, driven through a local harness that enforces causality and
checks the platform's actual constraints (determinism, runtime budget).

## ⚠️ Metric bug found and fixed (2026-09-11)

**Every TS-AUC number below this notice (0.708, 0.692, and the v2/v2.1 numbers
reported in conversation) was computed with a buggy metric and should not be
trusted.** `ts_auc()` grouped predictions by the *absolute* `time` index
(which continues counting from each series' own historical-segment length,
1,000–5,000 and varies per series) instead of the *relative* online step
(0, 1, 2, ... from the start of each series' own monitoring — what the
competition's "at each online time step `t`" actually means). Since
historical length varies so much per series, absolute-time grouping
cross-referenced series that were at completely different real stages of
their online segment, which is not the intended cross-sectional comparison.

Fixed in **`scripts/metrics.py`** (single shared `ts_auc()`, now imported by
both `scripts/local_harness.py` and `scripts/train_gru.py` — the duplication
is exactly how two independent implementations both stayed wrong): recovers
the relative step as `time - time.groupby('id').min()` before grouping.

**Impact**: rerunning the v2.1 tree model's 1,000-series smoke test under the
corrected metric gave **0.550**, far below the previously reported ~0.66–0.71
range — the old numbers were substantially inflated by the bug, not a real
reflection of model quality.

**Confirmed full-scale (10,000-series) corrected numbers (2026-09-14)**:

| Model | TS-AUC | Notes |
|---|---|---|
| Tree v2.1 (`model/`, HistGradientBoostingClassifier, moment/CUSUM/KS/ACF-drift features) | **0.554** | Determinism PASS, 496 pts/s solo, ~2.8h projected full cloud pass |
| GRU S2-A (`model_gru/`, explicit historical stats + multiscale online features, causal GRU, unconstrained sigmoid, plain BCE) | **0.559** | 15 epochs, plateaued after ~epoch 5-6, oscillating 0.53-0.57 |

Both essentially converge to the same ballpark, barely above chance (0.5).
This is the real, current state of the project once the elapsed-time shortcut
the buggy metric rewarded is removed — everything reported before this
correction (0.692, 0.686, 0.708, etc.) should be considered void. Both
sections below (batch prototype and v1 baseline results) are kept for
process history only; treat their numbers as superseded.

## ⚠️ Operational risk found: per-point predict_proba() under memory pressure (2026-09-13/14)

Running the corrected-metric tree full-run (`scripts/local_harness.py`) and
the GRU full-run (`scripts/train_gru.py`) **in parallel** on this machine's
~15GB WSL2 RAM allocation caused the tree job's `infer()` loop to silently
degrade to **13.5 hours of CPU time without completing** a pass that
normally takes ~30-45 minutes -- it was still in the "Running" state (not
hung/deadlocked), just catastrophically slowed by memory-pressure-induced
swapping on every one of the ~1,000,000+ individual `clf.predict_proba()`
calls (one per online point, per the streaming contract).

**This is not just a local dev inconvenience.** The actual cloud platform is
explicitly memory-constrained per process (`Challenge_doc.md`'s parallelism
section: "if you want 6 processes and your model consumes 4GB of RAM, the
runtime must have 4 * 6 = 12GB... Overallocation can actually decrease
performance"). The same failure mode -- a per-point Python-level prediction
call whose overhead balloons non-linearly under memory pressure -- could hit
the real graded run if the cloud environment is tighter on RAM than expected,
silently blowing through the 15h/week compute budget instead of erroring out
cleanly. **Before relying on this pattern for a real submission**: benchmark
`infer()`'s throughput under deliberately constrained memory (e.g. a cgroup
or container memory limit well below this machine's RAM) to check for the
same cliff, and consider whether a lighter-weight prediction path (e.g.
avoiding sklearn's per-call array-reshape overhead, or batching predictions
within a process across the small number of points that are legitimately
available at once) is warranted.

**Practical fix applied**: don't run heavy CPU-bound (tree) and GPU-bound
(GRU) full-scale jobs simultaneously on this machine without headroom --
killed the stuck tree job and reran it alone. See `executive_plan.md` for the
WSL2 memory bump (16GB -> 24GB) queued for the next restart, which should
give more headroom for true parallelism going forward.

**Follow-up (2026-09-14): GPU jobs don't parallelize safely on this setup
either.** Launching a second PyTorch CUDA job (a quick smoke test) while a
full-scale GRU training run was already using the GPU crashed **both**
processes simultaneously (`CUDNN_STATUS_EXECUTION_FAILED_CUBLAS` /
`CUDA error: out of memory`), despite `nvidia-smi` showing ~13GB of the
16GB free at the time -- this WSL2 GPU passthrough setup does not handle
multiple concurrent CUDA contexts robustly. **Practical rule going forward:
run GPU (PyTorch) jobs one at a time; CPU-bound (XGBoost/sklearn) work can
still run alongside a single GPU job** (as done successfully: the S1
ablation ladder ran on CPU while a GRU trained on GPU with no issue).

## Code

- **`model/features.py`** — `IncrementalFeaturizer`: O(1)-update running sums for
  expanding mean/variance z-scores, plus a bounded 50-point ring buffer for
  rolling-window (20/50) mean/variance features. Same 8 features used in the
  earlier batch prototype (`scripts/baseline_features.py`), but computed one point
  at a time with compact state — no recomputation from scratch, per the doc's
  "Computational note."
- **`model/structural_break.py`** — `train()`/`infer()` matching the documented
  signatures exactly:
  - `train(datasets, model_directory_path)`: `datasets` yields
    `(x_historical, x_online, y_online)`; builds one feature row per online
    time step per series, fits `HistGradientBoostingClassifier`, saves via
    `joblib` (same pattern as the doc's own example).
  - `infer(datasets, model_directory_path)`: yields `None` once (readiness),
    then one float score per point consumed from `x_online` — never reads ahead,
    matches the exact `yield`-driven generator contract.
- **`scripts/local_harness.py`** — drives both functions the way the platform
  would (repeated `next()` calls on the `infer()` generator), then:
  1. Splits ids 80/20 (grouped by `id`, matching earlier baseline work).
  2. Runs `train()` on the train split.
  3. Runs `infer()` on the val split via a **genuine single-pass generator** for
     `x_online` (structurally can't be re-read — mirrors "the online segment
     cannot be read twice").
  4. Scores with the exact TS-AUC implementation (per-step weighted AUC).
  5. Reruns `infer()` twice on a 10% subset and checks max abs diff against the
     platform's 1e-8 determinism tolerance.
  6. Times the run and extrapolates to cloud scale (10,000 series × ~500 steps)
     against the 15h/week compute budget.

## Results — 1,000-series smoke test (`python scripts/local_harness.py 1000`)

| Check | Result |
|---|---|
| Validation TS-AUC | **0.708** |
| Determinism (10% rerun, max abs diff) | **0.00e+00** — PASS (tolerance 1e-8) |
| Throughput | 549 points/sec, single process |
| Extrapolated full-scale runtime (10k series × ~500 steps) | **~2.53h**, single process — comfortably inside the 15h/week budget without needing `INFER_PARALLELISM` |

Consistent with the earlier batch-computed estimate (~0.69–0.69, see
`eda_findings.md` §6) — confirms the incremental, causally-correct
reimplementation isn't leaking information or silently diverging from the batch
prototype.

## Full 10,000-series run (`python scripts/local_harness.py`)

| Check | Result |
|---|---|
| Validation TS-AUC | **0.692** |
| Determinism (10% rerun, max abs diff) | **0.00e+00** — PASS |
| Throughput | 576 points/sec, single process (1,017,479 points in 1766.5s) |
| Extrapolated full-scale runtime (10k series × ~500 steps) | **~2.41h**, single process |
| Training time (8,000 series) | 212.3s |

Matches the earlier batch-computed ~0.69 estimate almost exactly (the 1,000-series
smoke test's 0.708 was sample noise from the smaller val set). This is the
confirmed v1 floor: **0.692 TS-AUC**, fully streaming-compliant, deterministic,
and using under 20% of the weekly compute budget for a full test-set pass.

## What this validates / de-risks early (per the plan's "get a real submittable
pipeline in week 1" principle)

- The exact interface contract is implementable and testable locally without
  waiting on `crunch-cli` platform access.
- Determinism is achievable "for free" with a fixed-seed sklearn model — no
  special handling needed at this stage (would need revisiting if/when we move
  to GPU-trained neural nets, where non-deterministic CUDA ops are a real risk).
- Runtime budget has substantial headroom even single-process, which frees
  Week 2 to spend that headroom on richer (more expensive) features or a
  heavier model rather than needing to optimize for speed first.

## Known limitations of v1 (addressed in Week 2 per the executive plan)

- Features ignore `x_historical` entirely beyond the implicit mean-0/std-1
  normalization — no conditioning on the series' own historical regime
  (skew/kurtosis/autocorrelation), despite EDA showing huge diversity there.
- No distributional (KS/CvM) or dependence-structure (ACF drift) features yet —
  likely why the moment-based baseline plateaus around 0.69–0.71.
- Trained with plain binary cross-entropy (via `HistGradientBoostingClassifier`
  defaults), not a ranking-aware objective matched to TS-AUC.

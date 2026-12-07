# Research Stage 7.5: Stabilise and Exploit the Recurrence CNN (2026-09-29)

**Status: partial.** Parts A, E, F, G (on the seed-0 checkpoint) and H are
done. Parts B/C/D/I (regularisation, null-consistency, reference-row
dropout, two-resolution towers) were implemented (`stage7/stage75.py`,
smoke-tested) but **not run**. The queue was stopped after Part A when the
user prioritised Stage 8, which needs the GPU. Running two GPU jobs at once
has crashed this WSL setup before.

Code: `stage7/stage75.py` (training variants + CPU benchmark),
`scripts/stage75_eval.py` (Parts A/E/F/G from saved preds),
`scripts/stage75_gated.py` (Part E fold test). Results are in
`results/stage75.json` and `results/stage75_cpu_bench.json`. Preds are in
`artifacts/stage75/`.

## Part A: seeds (the decisive result)

Same model and data as Stage 7. Seeds 1/2 use the same 10% train-series
holdout for checkpoint selection. All gates are against the 0.6316
ensemble.

| Candidate | Best epoch | Holdout | Standalone | Best a | Blend | Gain | Eff | Eff age 0–16 | Eff 17–128 | Eff 129+ | No-break jumpiness |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seed 0 (Stage 7) | 2 | 0.5904 | 0.5552 | 0.10 | 0.6333 | **+0.0017** | 0.517 | 0.537 | 0.539 | 0.477 | 0.0119 |
| seed 1 | 0 | 0.5769 | 0.5628 | 0.05 | 0.6316 | +0.0000 | 0.501 | 0.486 | 0.522 | 0.473 | 0.0050 |
| seed 2 | 0 | 0.5902 | 0.5666 | 0.05 | 0.6316 | −0.0000 | 0.500 | 0.501 | 0.525 | 0.463 | 0.0053 |
| 3-seed mean | | | 0.5699 | 0.15 | 0.6325 | +0.0010 | 0.511 | 0.526 | 0.538 | 0.468 | 0.0058 |

Seed prediction correlation: seed 0 vs seeds 1/2 = 0.77 / 0.79; seed 1 vs
seed 2 = 0.95. The ensemble's no-break jumpiness is 0.0049.

**Verdict: unstable** (brief rule: "if one seed gives the entire gain,
treat Stage 7 as unstable").
- The whole +0.0017 comes from seed 0. Seeds 1 and 2 are coin-flip
  (efficiency 0.500–0.501).
- Seeds 1 and 2 both select **epoch 0**, where the holdout curve peaks
  before any real training. Checkpoint selection on a noisy early curve is
  essentially arbitrary here, which is the same overfitting/instability
  Stage 7 showed.
- The Stage-7 gain is also negative in 2 of 5 validation folds (Part E).
- Seed averaging helps less than the single good seed (+0.0010) but reduces
  jumpiness to ensemble level (0.0058).
- **S1 + CNN = 0.6331 (Stage 7) therefore rests on one lucky checkpoint.**
  The trustworthy best stays **0.6316**.

The unrun Part B/C variants (weight decay, dropout, smaller width,
null-consistency) are exactly the right remedy for an early-peaking,
overfitting model. They should be run before this branch is closed.

## Part E: relative-time analysis (seed 0, a=0.10)

Pairwise vs 0.6316, with both members of each pair attributed:

| t | 1–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129–256 | 257–512 | 513+ |
|---|---|---|---|---|---|---|---|---|
| net | −0.0061 | −0.0107 | +0.0076 | +0.0066 | +0.0079 | +0.0035 | −0.0010 | +0.0002 |
| eff | 0.420 | 0.450 | 0.532 | 0.530 | 0.544 | 0.532 | 0.487 | 0.503 |

The CNN hurts in the first 16 steps of every series, where its image is
mostly padding. Causal time-gated blends, over 5 series-level folds:

| Scheme | Full-val Δ | Per-fold Δ |
|---|---|---|
| global a=0.10 | +0.0017 | +0.0011 / +0.0041 / −0.0002 / +0.0065 / −0.0011 |
| a=0 for t<16, else 0.10 | +0.0017 | +0.0012 / +0.0042 / −0.0003 / +0.0065 / −0.0010 |
| a=0 for t<16, 0.10 to t<256, then 0.05 | +0.0020 | +0.0025 / +0.0036 / −0.0007 / +0.0070 / −0.0006 |

The first 16 steps carry too little TS-AUC weight to matter. The
two-threshold scheme's +0.0003 is inside fold noise. **Not adopted.**

## Part F: jumpiness (seed 0)

Mean \|p_t − p_{t−1}\|:

| | No-break | Pre-break | Post-break |
|---|---|---|---|
| S1 | 0.0051 | 0.0045 | 0.0070 |
| S2 | 0.0027 | 0.0025 | 0.0034 |
| CNN | 0.0119 | 0.0131 | 0.0117 |
| ensemble 0.6316 | 0.0049 | 0.0043 | 0.0067 |

Blend correction rate by CNN jump size (bins at the 50th/90th/99th
percentiles): efficiency 0.514 / 0.519 / 0.518 / **0.553**. The largest 1%
of jumps are the most corrective, so **the jumps are signal, not noise**.
Jumpiness alone is not a reason to reject.

## Part G: component replacement (seed 0 only; see Part A caveat)

| Stack | TS-AUC |
|---|---|
| S1 | 0.6314 |
| S1 + S2 (0.95) | 0.6316 |
| S1 + CNN (0.90) | 0.6331 |
| S1 + S2 + CNN (0.85 / 0.05) | 0.6333 |

**Not actionable until the CNN's gain is seed-stable.**

## Part H: CPU streaming benchmark (mandatory)

This is a single series, one new point at a time, single thread. The
recurrence update is incremental: history reference states are
precomputed, and each step computes only the newest state's 64 distances
per channel into a ring buffer.

| Component | Median | p95 | p99 |
|---|---|---|---|
| recurrence update | 0.11ms | 0.16ms | 0.20ms |
| CNN forward (eager) | 3.06ms | 3.51ms | 3.92ms |
| CNN forward (TorchScript) | 2.86ms | 3.29ms | 3.77ms |
| **total** | **~2.97ms** | | |

That is about **4.1h for 5M points in one process**, on top of S1. It is
deployable with `INFER_PARALLELISM` 2–4. The CNN forward pass dominates, so
the smaller-width R3 variant (37k params) would be the latency lever.

## Parts B / C / D / I: not run

The implementations are ready: `python -m stage7.stage75 run <tag>` with
`wd=`, `drop=`, `width=`, `lam_null=`, `ref_drop=`, `towers=32+128`. The
null-consistency pairs (Part C) are pseudo-online snapshots built entirely
inside clean history, with the reference bank rebuilt from history before
the pseudo boundary. Their causality was verified in the smoke test.

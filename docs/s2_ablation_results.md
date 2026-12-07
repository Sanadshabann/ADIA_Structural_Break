# Solution 2 Ablation Results (S2-A → S2-H)

Full technical spec: [`modeling_approaches.md`](modeling_approaches.md). Code:
`model_gru/` (features, dataset, model, historical encoder), `scripts/train_gru.py`
(S2-A), `scripts/train_gru_v2.py` (S2-B/C), `scripts/train_gru_variants.py`
(S2-E/F/G/H). All results: full 10,000-series training set, same 80/20
id-level split (`random_state=0`), scored with `scripts/metrics.py::ts_auc`.
15 epochs, Adam lr=1e-3, batch size 64, hidden size 64.

## Results

| Stage | Architecture | Scoring | Loss | Best TS-AUC | Final-epoch TS-AUC |
|---|---|---|---|---|---|
| S2-A | explicit hist stats + GRU (no encoder) | unconstrained | BCE | 0.5663 (epoch 1, noisy) | 0.5589 |
| S2-B | + historical CNN encoder | unconstrained | BCE | **0.5792** (epoch 10) | 0.5659 |
| S2-C | (= S2-B here; CNN + explicit stats were combined from the start, not tested separately) | — | — | — | — |
| S2-F | explicit hist stats + GRU (S2-A arch) | soft-monotonicity (λ=0.1) | BCE + λ·mono penalty | 0.5664 (epoch 1, likely noise; 0.5623 at epoch 12 is a steadier peak) | 0.5580 |
| S2-G | explicit hist stats + GRU (S2-A arch) | hazard cumulative | BCE on accumulated prob | 0.5206 (epoch 14) | 0.5201 |
| S2-H | *(running — unconstrained + ranking loss, S2-A arch)* | unconstrained | BCE + λ·ranking loss | — | — |

## Reading the results so far

- **H3 confirmed (learned historical encoder adds value)**: S2-B's peak
  (0.579) clearly exceeds S2-A's entire range across 15 epochs (0.53-0.57).
  Even S2-B's noisier final-epoch number (0.566) edges out S2-A's final
  (0.559). The CNN encoder over the historical segment is picking up
  information the explicit stats (median/IQR/skew/kurtosis/ACF lags/
  quantiles) don't capture.
- **Both S2-A and S2-B are noisy epoch-to-epoch** (no early stopping was
  used) — the reported "best" epoch is somewhat optimistic vs. what a fixed
  training length would reliably deliver. A real submission candidate should
  add early stopping / checkpoint-on-best-val-TS-AUC rather than always using
  the final epoch.
- S2-B (0.579 peak) is comparable to or slightly better than Solution 1's
  best (S1-G: 0.5694, see `s1_ablation_results.md`) — the two approaches are
  in the same ballpark, which is exactly the situation where an ensemble
  (H8) is worth trying.

## Notes / simplifications vs. the full spec

- S2-C (CNN + explicit stats combined) was not tested as a separate ablation
  from S2-B, because the architecture (`CausalGRUDetectorWithEncoder`) always
  concatenates the learned embedding with explicit stats from the start
  (`c_H = [z_H, s_H]`), per the spec's own "hybrid setup is safer" guidance —
  there was no reason to build and test an encoder-only variant that the spec
  itself advises against.
- S2-D (explicit multiscale online statistics on top of S2-C) was not run as
  a separate step -- the online feature vector already includes the
  `[4, 8, 16, 32, 64]`-window multiscale stats from S2-A onward (see
  `model_gru/features.py`), so S2-A/B/onward already include what S2-D would
  have added.
- S2-E/F/G run on the S2-A architecture (`CausalGRUDetector`, no CNN
  encoder), per the spec's Exp 5 methodology of isolating the scoring-variant
  effect on one fixed architecture. Once a winning variant is known, it's
  worth re-testing on the S2-B architecture (the current leader) as a
  follow-up, since the spec's own experiment order tests monotonicity after
  architecture selection.

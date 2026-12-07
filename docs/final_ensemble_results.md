# Final Ensemble: Solution 1 + Solution 2

Code: `scripts/final_ensemble.py`. Combines Solution 1's best (XGBoost, full
feature set, S1-F) with Solution 2's best-architecture model (S2-B, CNN
historical encoder + GRU, **final-epoch saved weights** — see caveat below)
via a weighted average, alpha swept on the shared validation split.

## Result

| Component | TS-AUC |
|---|---|
| S1 alone (XGBoost, all features) | 0.5679 |
| S2 alone (S2-B, final-epoch weights) | 0.5659 |
| **Ensemble, best (alpha(S1)=0.6)** | **0.5767** |

The ensemble beats both individual models — confirms **H8** (tree and neural
models make different-enough errors that blending helps). Weighted average
was sufficient; no need for stacking at this stage.

## Important caveat: this uses S2-B's *final*-epoch weights, not its *peak*

S2-B's training run (`docs/s2_ablation_results.md`) peaked at **0.579** on
epoch 10, but the training script only saves the *final* (epoch 15) model
state, which scored lower (0.566) on its own. The ensemble above used that
weaker final checkpoint. **This means 0.5767 likely understates what the
ensemble could achieve** — re-running with early stopping / checkpoint-at-
best-val-TS-AUC (flagged as a gap in `s2_ablation_results.md` too) and
re-ensembling with the true best S2-B checkpoint is a natural next step
before treating 0.5767 as a ceiling.

## Overall project standing (all ablations complete)

| Approach | Best TS-AUC |
|---|---|
| Ad hoc tree v1/v2.1 (superseded) | 0.554 |
| S1 systematic ladder (S1-G) | 0.5694 |
| S2-A (no encoder) | 0.5663 (peak, noisy) / 0.5589 (final) |
| S2-B (+ CNN historical encoder) | **0.5792 (peak)** / 0.5659 (final) |
| S2-F (soft-monotonicity) | 0.5664 (peak, noisy) / 0.5580 (final) |
| S2-G (hazard cumulative) | 0.5206 (peak) / 0.5201 (final) — confirms H5 |
| S2-H (ranking loss, S2-A arch) | 0.5749 (peak) / 0.5606 (final) |
| **Ensemble (S1 + S2-B final weights)** | **0.5767** |

**Best single result to date: S2-B's peak epoch, 0.579.** Best *robust* (not
single-epoch-lucky) result: the ensemble at 0.5767, or S1-G's ensemble at
0.5694 which has no single-epoch-luck caveat at all (XGBoost, deterministic
given fixed hyperparameters, no epoch-to-epoch noise).

## Natural next steps (not yet done)

1. Add early stopping / best-checkpoint saving to the GRU training scripts,
   then rerun the S1+S2 ensemble with S2-B's true best checkpoint.
2. Test the winning scoring variant (ranking loss, S2-H) *combined* with the
   winning architecture (S2-B's CNN encoder) — currently they were tested
   separately on different architectures (S2-H on S2-A's simpler
   architecture, per the spec's ablation methodology of isolating one
   variable at a time).
3. Revisit `data_agumentation_plan.md` now that a leading approach exists
   (per the user's explicit sequencing decision to defer augmentation until
   this point).
4. Port the winning feature set/model into the streaming-compliant
   `train()`/`infer()` contract (`model/` package pattern) for an actual
   platform submission — everything in `s1/` and `model_gru/` is currently
   research code (batch feature computation, not yet the incremental
   streaming form required for `infer()`).

# Learned skip connection: choices made, open questions, first results

Written on 14/12 (evening), while you were out. Everything below is a choice I made without asking;
each one is easy to change. Section numbers refer to `neural_networks_methods.ipynb`.

## What was built

**Model** (`scripts/networks/architectures.py`, class `SkipNetwork`):

    a(x) = W z_PPML + b + g(z)

- `z`: standardised features (all the network's inputs); `z_PPML`: the PPML features among them.
- `W, b` (the "linear part") are trained with `g`, unlike the hybrid, where `x'beta_PPML` is a fixed offset.
- Two variants are tuned in the notebook (new Section 6bis):
  - `Network (skip)`: one-part Poisson head; architecture of `g` = the hybrid's selection (Section 4).
  - `Network (two-part skip)`: two-part head, the linear part on both outputs (participation logit and
    positive-flow PPML); architecture and `lambda2` = the two-part hybrid's selection (Section 5.2).
- A third variant exists but is **not tuned**: `Network (wide & deep)`, linear part starting from zero.

**Code changes** (all covered by tests, `python -m pytest tests`, 30 tests):
- `architectures.py`: `SkipNetwork`, registered as `"skip"`; builders now accept extra keyword inputs.
- `variants.py`: `NetworkVariant.linear_start` (`"ppml"`, `"zero"` or `None`), `linear_part()` (PPML
  estimates converted to the network's units), `linear_coefficients()`, `fit_ppml()`, `fit_logit()`;
  new hyperparameter `anchor`; three new entries in `VARIANTS`.
- `training.py`: anchor penalty in `run_epoch`; `train_network(..., linear_feats=...)`; optional
  `lr_linear` (own learning rate for the linear part); `clip_gradients` (MLP and linear part clipped
  separately for skip networks, unchanged otherwise).
- `tuning.py`: the linear features are passed through CV, refits and robustness refits; grids can now be
  given per spec name (`grid_of`), falling back to the design. `models.cv_best` accepts the same.
- `diagnostics.py`: `linear_part_table(fit)`, PPML vs trained coefficients in raw units.
- The 5 existing variants are unchanged: their predictions are still bitwise identical to Lise's
  original code (checked again after these changes).

## Choices to review

1. **Starting point of the linear part = PPML** (re-estimated on each CV fold's training rows, like the
   hybrid's offset), with the MLP's output weights at zero. Training therefore starts exactly at the
   hybrid's starting point (tested: identical predictions at epoch 0). Alternative: start from zero
   (the "wide & deep" variant, implemented but not tuned).
2. **Features of the linear part = the hybrid's PPML features** (`PPML_SPECS`: parsimonious set, with
   the dummies in A + FE), not the full feature set of `g`. This keeps the comparison with the hybrid
   clean and the linear part interpretable as a gravity equation.
3. **Regularisation of the linear part.** It is *not* shrunk towards zero by the weight decay (that
   would shrink the gravity elasticities). Instead it is pulled back to its PPML start by
   `anchor/2 * ||W - W_PPML||^2` added to every mini-batch loss (intercepts not penalised), the same
   scale as Adam's weight decay. `anchor = 0`: free; `anchor -> infinity`: the hybrid. So the CV choice of
   the anchor directly answers "should the PPML part move?". Alternative: plain unpenalised `W` only.
4. **Reduced search**: architecture and weight decay of `g` fixed at the hybrid's selection in each spec;
   only `anchor in {0, 0.01, 1, 100}` and the number of epochs (1..200) are tuned. About 35 min of CV per
   variant on my machine instead of many hours for a full grid; it also isolates the effect of training
   the linear part. I added 100 after a first run where 1 was often selected.
5. **The intercepts**: the linear part's bias starts at the PPML intercept; the MLP's output bias starts
   at 0. The two are redundant but harmless (only their sum matters).
6. **Paired comparison with the hybrid.** `SkipNetwork` builds its MLP first and restores the random
   generator after building the linear layer, so with the same seed `g` has the hybrid's initial weights
   and sees the same mini-batches. The MLP and the linear part are clipped separately: with a single
   clipping, the gradient of the linear part (large with the dummies or a strong anchor) shrank the MLP's
   updates (with anchor 100 in A + FE, the CV deviance went up by 20%). With a frozen linear part
   (`lr_linear = 0`), the skip network reproduces the hybrid (tested); the rounding difference of 1e-6
   (computed linear index vs added offset) still grows to ~1% of the predictions after 20 epochs and
   ~30% after 100: training is chaotic, so single-split comparisons are noisy (Section 8.2 again).
7. **Section 6bis** is inserted before Section 7, so Sections 7 and 8 (comparison with PPML and the earlier
   classes, robustness) include the two skip variants automatically. The Section 6bis results text is
   written from my run and flagged as such.

## What you need to run

The CV tables are saved in your Dropbox (`outputs/meth4_neural_networks/skip_42/`, `tpskip_42/`), so with
`RUN_CV["skip"] = RUN_CV["tpskip"] = False` the notebook only refits the selected networks. Section 8 will
then compute the robustness refits of the two new variants (the other rows are cached): about 10 minutes.
The Section 6bis "Results" cell and the conclusions (Section 8 results, "Conclusion on the four methods")
need updating once you have your numbers.

## First results (my machine, 14/12 evening)

Machine: Linux cloud CPU, same code and data as yours; the hybrids' robustness rows used for the
comparison are from my machine too, so the comparison is consistent.

**CV choices**
| | A | A + FE | B, C |
|---|---|---|---|
| Skip: selected anchor, epochs | 100, 187 | 0.01, 19 | 100, 3 |
| Skip: CV deviance vs hybrid (same `g`) | +3.2% | +1.4% | +4.0% |
| Two-part skip: selected anchor, epochs | 1, 165 | 1, 51 | 1, 13 |

The CV picks the strongest anchor almost everywhere, i.e. it wants the PPML part to stay put. In design A
the large coefficients move by less than 2% (distance -0.635 -> -0.638).

**5 splits, gap with the hybrid of the same family** (points of PPML's deviance; mean (sd) [splits better])
| | A | A + FE | B | C |
|---|---|---|---|---|
| Skip vs hybrid | -2% (9) [2/5] | -10% (21) [2/5] | +1% (4) [4/5] | -10% (18) [2/5] |
| Two-part skip vs two-part hybrid | -2% (10) [2/5] | +1% (11) [3/5] | +1% (3) [3/5] | +3% (7) [3/5] |

Across 5 initialisations on the main split, the one-part skip is much worse in A + FE (-48%, 0/5): the
free linear part on 425 dummies overfits. RMSLE: slightly worse than the hybrids in B and C.

**Conclusion**: training the linear part brings no gain; the CV itself prefers it nearly fixed, and when it
is free (A + FE) it overfits. This supports Lise's design (fixed PPML part). The "Conclusion on the four
methods" does not need to change; at most a sentence saying that a trained PPML part was tried and does
no better.

**Exploratory, not in the notebook**: a slower linear part (`lr_linear = 1e-4` or `1e-3`, anchor 0) was
tried in A and B with the first version of the code (before the clipping fix): CV deviance 311,629 (A)
and 419,653 (B), no better. Code kept (`lr_linear` hyperparameter), not tuned in the notebook.

## Open questions

1. **Keep the skip networks in the report?** My suggestion: one paragraph (as a negative result that
   supports the fixed PPML part), and keep them out of the cross-method comparison to avoid two more
   bars per figure. Today they are in Sections 7 and 8 like every other variant; removing them is two
   dictionary entries (`metrics_nn` in Section 7, `RESULTS` in Section 8).
2. **Anchor grid**: 100 is on the edge for the one-part skip in A and B, C. Larger values would bring the
   model even closer to the hybrid, which would not change the conclusion; I did not extend it.
3. **A + FE with a free linear part**: the CV chose anchor 0.01 by a margin (203k vs 213k for 100) that is
   within the noise of chaotic training, and that model is bad out of sample. Fixing the anchor of the
   dummies' coefficients to a large value (or freezing them) would be the obvious variant if you want
   to pursue this.
4. **Two-part skip with its own architecture search**: it reuses the two-part hybrid's architecture and
   lambda2; I did not search further.
5. **Wide & deep** (linear part from zero) is implemented but not tuned. Given that starting from PPML
   and moving away does not help, I do not expect it to; it would be the textbook "skip connection" though.
6. The notebook's other conclusions (Section 8 results, conclusion on the four methods) do not mention
   the skip networks yet.

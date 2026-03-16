# Exploratory Artifact

This draft reflects the earlier paper-facing proxy-first framing.

- Keep it for historical reference only.
- Do not use it as the active experiment story.
- The active project framing is now usable-regime-first.

# Paper Results Draft

## Paper-Freeze Results Outline

The paper-facing results structure should be organized in this order:

1. Main comparison: `unified_shared_trunk` versus `unified_factorized grl=2.0 staged ramped`.
2. Sharing-regime comparison: early evidence that naive full sharing is weaker and shared-trunk is the strongest non-factorized baseline.
3. `grl_scale` sweep: identification of the minimum adversarial strength that starts to separate `z_c` from `z_a`.
4. TTS conditioning injection ablation: `decoder_input` versus `post_trunk`.
5. Seed-stability analysis: short-budget instability and the need for longer training.
6. Staged-training analysis: evidence that late training can erode separation under plain joint continuation.
7. Ramped late-phase weighting: the final protocol that stabilizes the factorized row used in the main comparison.
8. ASR-maturity extension: a supplementary negative result showing that narrow ASR-focused continuation does not yet make `WER/CER` mature enough for the main claim.

This ordering keeps the paper centered on the information-sharing question rather than on infrastructure or training-scale claims.

## Main Results

Table 1 is the fixed main comparison between the strongest non-factorized baseline and the strongest factorized model. This table should remain centered on the clean-100 short-budget partial-pass setting.

| Model | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.289 ± 0.026` | `3.434 ± 0.042` | `1.000 ± 0.000` | `0.996 ± 0.000` | `3.360 ± 0.152` | `0.672 ± 0.124` | n/a | n/a |
| `unified_factorized grl=2.0 staged ramped` | `3.111 ± 0.039` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.422 ± 0.025` | `0.470 ± 0.028` | `0.047 ± 0.004` |

The main claim should be stated in terms of `ASR CTC`, `TTS Mel L1`, and probe metrics. Under the frozen clean-100 staged-ramped protocol, the factorized model improves both task-side proxy metrics and representation quality relative to the shared-trunk baseline. It reaches lower ASR CTC and lower TTS mel reconstruction loss while making the shared content pathway substantially less speaker-predictive. At the same time, the private acoustic pathway remains slightly more speaker-predictive than `z_c`, producing a stable positive leakage gap across the tested seeds for the ramped late-phase schedule.

The paper should explicitly state that these runs use the full configured `train-clean-100` roots from `/data0/determined/users/andywu/data/raw`, and that the current checkpoint-backed eval/probe path also reads from that same active `train-clean-100` configuration rather than a held-out dev/test split. The regime is still short-budget partial-pass training with subset-limited evaluation and probing. `WER/CER` should therefore be labeled as undertrained short-budget metrics on the configured clean-100 roots. They are reported for completeness, but they are not the basis of the main claim.

## Ablation Narrative

The results sequence is coherent. The initial sharing-regime comparison showed that naive factorization did not help immediately and that shared-trunk was the strongest early baseline. The `grl_scale` sweep then showed that the factorized model only began to separate content from acoustics when adversarial pressure on `z_c` was strong enough. The TTS conditioning ablation established that `decoder_input` is preferable to `post_trunk` because it preserves the intended information boundary. Seed-stability work showed that these gains were not reliable at short budgets. A longer-budget review then revealed that factorized separation peaks mid-training and can erode later. That motivated staged continuation, which improved the late-training representation behavior. Static late-phase reweighting was not enough, but a ramped late-phase schedule finally produced the first clean `2/2` positive leakage-gap result while preserving task-side metrics.

## ASR Eval Maturity

The current WER/CER saturation does not come from a broken scorer, but the two main comparison rows fail differently. The factorized checkpoints are blank-dominant and produce empty greedy hypotheses. The shared-trunk checkpoints are not blank-dominant, but their greedy outputs collapse to single spaces and their beam outputs become repetitive `e`-heavy strings. A small beam-search pass therefore changes the failure mode without making the transcripts useful: WER stays saturated and CER only improves slightly. This means the ASR evaluation stack is functional but still too immature for discrete-error metrics to be the main paper evidence at the current training budget.

A separate larger-data ASR-maturity continuation was also run, but it should not be conflated with the main mechanism result table. That continuation resumed the winning factorized checkpoint, switched training to a larger speaker-capped train configuration spanning `train-clean-100`, `train-clean-360`, and `train-other-500`, and then compared back on the original clean-100 slice. It modestly improved beam CER, but did not fix greedy blank-dominance and it made both `z_c` and `z_a` substantially more speaker-predictive in absolute terms. So it is best treated as a targeted ASR maturity side result, not as the main factorized row for the paper.

A second ASR-maturity side pass kept the clean-100 data scope fixed and instead biased resumed training toward ASR updates with a `3:1` ASR:TTS schedule. That clean-100 extension slightly improved ASR CTC and beam CER, but greedy decode remained blank-dominant, beam WER remained saturated, and the factorization signal weakened enough to flip the leakage gap negative. The paper should therefore keep the clean-100 staged-ramped factorized checkpoint as the main mechanism result, treat both ASR-maturity continuations as supplementary extension results, and state clearly that `WER/CER` are still undertrained short-budget metrics on the configured clean-100 roots rather than mature held-out ASR scores.

## Limitations And Future Work

The current study is still a short-budget partial-pass investigation rather than a convergence-scale result. Even on the frozen clean-100 mechanism setup, the training budget is small relative to the configured corpus roots, and the eval/probe path operates on a limited slice of the active training split rather than on a clean held-out dev/test protocol. That means the paper can make a mechanism claim about information sharing, but not yet a mature scale or benchmark claim.

ASR decode maturity is the clearest remaining weakness. The current evaluation path is functional, but the winning factorized checkpoints remain blank-dominant under greedy CTC decode, and even small beam search only weakly reduces degeneration. `WER/CER` therefore remain undertrained short-budget metrics on the configured clean-100 roots rather than fully interpretable ASR outcomes.

The current recipe also does not yet provide a solved scale-up path. Plain longer joint training can erode the learned information boundary, and the larger-data continuation did not directly improve usable decode quality. Future work should therefore focus on two priorities: first, a better ASR-maturity continuation or eval path that yields informative text outputs without sacrificing the factorized separation, and second, a more stable scale-up recipe that preserves the content/acoustic boundary beyond the current budget regime.

## Tables And Figures To Include

### Tables

1. Table 1: Main comparison table
   - `unified_shared_trunk`
   - `unified_factorized grl=2.0 staged ramped`
   - columns: Train Loss, ASR CTC, WER, CER, TTS Mel L1, `z_c` Probe Acc, `z_a` Probe Acc, Leakage Gap
2. Table 2: Key ablation summary
   - rows: sharing regime winner, best `grl_scale`, best injection setting, staged continuation, ramped weighting
   - columns: setting, ASR CTC, TTS Mel L1, `z_c`, `z_a`, leakage gap
3. Table 3: ASR-maturity supplementary table
   - rows: main clean-100 staged-ramped checkpoint, larger-data continuation, clean-100 ASR-focused extension
   - columns: blank argmax rate, blank probability mass, greedy non-empty rate, beam non-empty rate, greedy WER/CER, beam WER/CER

### Figures

1. Figure 1: Leakage-gap comparison across key settings
   - x-axis: major configurations
   - include: shared-trunk, factorized `grl=1.0`, factorized `grl=2.0`, staged, ramped
2. Figure 2: `z_c` versus `z_a` probe behavior across the crucial ablations
   - paired bars or lines for `z_c` and `z_a`
   - panels: `grl_scale`, `tts_condition_injection`, staged vs joint, ramped vs static
3. Figure 3: `500`-step vs `1000`-step vs staged comparison
   - show ASR CTC, TTS Mel L1, and leakage gap together
   - purpose: make the mid-training regression and staged recovery visually obvious

## Freeze Recommendation

The current draft is strong enough to write the main results section now. Before paper freeze, the most valuable final confirmation is one additional seed for the staged-ramped factorized row. That is the narrowest remaining robustness step and is preferable to opening a new mechanism or training axis.

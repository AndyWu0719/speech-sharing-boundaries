# Usable-Regime Reset Design

Date: 2026-03-11

## 1. New Project Framing

The project is being reset around a stricter requirement: first build a minimally usable unified ASR/TTS platform, then compare latent-sharing strategies inside that usable regime. The main question is no longer whether a factorized mechanism can win early proxy metrics or representation probes under short-budget conditions. The main question is whether different sharing strategies behave differently once the models produce held-out ASR and TTS outputs that are clearly non-empty and non-degenerate. Earlier factorized, staged, and clean-100 results are retained as exploratory evidence only. They can inform which ideas to revisit later, but they are not the source-of-truth objective, they are not the default comparison target, and they do not lock the project into the current factorized staged/ramped row.

## 2. Phase A: Minimum Usable Unified Baseline Plan

### Smallest credible path

The smallest credible path is:

1. calibrate `asr_only` on LibriSpeech until held-out decode is no longer saturated
2. calibrate `tts_only` on LibriTTS until held-out synthesis is clearly non-degenerate
3. push `unified_shared_trunk` to the same usable gate

`unified_shared_trunk` should be the first unified model pushed there. It is the least assumption-heavy unified baseline:

- it tests a real unified model, not just separate baselines
- it avoids extra factorization losses and extra failure modes while the platform is still immature
- it creates the cleanest reference row for Phase B

`unified_factorized` should not be the first target. If the platform cannot produce usable decode/synthesis with `unified_shared_trunk`, then adding `z_c`/`z_a`, GRL tuning, injection sweeps, or staged schedules only obscures the real blocker. `unified_full_share` is optional in Phase A and should only be used as a collapse reference if needed.

### Training data

- ASR train: LibriSpeech `train-clean-100`
- ASR held-out: LibriSpeech `dev-clean`
- TTS train: LibriTTS `train-clean-100`
- TTS held-out for Phase A gate: a speaker-preserving utterance-heldout split carved from LibriTTS `train-clean-100`
- TTS secondary diagnostic: official LibriTTS `dev-clean`

The speaker-preserving TTS holdout is recommended because the current speaker-conditioning path uses split-local speaker IDs. Official `dev-clean` remains useful, but it is not the right primary gate until speaker conditioning is redesigned.

### Decode protocol

ASR decode protocol:

- run greedy CTC decode and beam decode on full held-out `dev-clean`
- report WER, CER, greedy non-empty rate, beam non-empty rate, blank argmax rate, and blank probability mass
- save a fixed sample decode table for manual sanity checks

TTS decode protocol:

- require text-only synthesis without ground-truth `mel_lens`
- synthesize a fixed held-out prompt list
- export generated mels plus audio through the external vocoder hook or a Griffin-Lim fallback
- log finite-output rate, non-silent rate, duration ratio statistics, and collapse diagnostics
- keep paired mel L1 as a diagnostic only

Probe protocol:

- run probes only on held-out ASR inputs after decode gates are met
- keep the held-out probe slice fixed across models
- Phase A probe results are instrumentation checks, not promotion criteria

### Training budget

Use bounded, explicit budgets rather than open-ended scale assumptions:

- `asr_only`: `15000` steps
- `tts_only`: `15000` steps
- `unified_shared_trunk`: `20000` joint steps
- evaluate at `5000`, `10000`, and final checkpoint for the unified run

If none of these rows gets into the usable regime, do not open broader sweeps. Fix the platform, the model family, or the evaluation design first.

### Success criteria for “usable”

ASR usable gate:

- `asr_greedy_non_empty_rate >= 0.80`
- `asr_beam_non_empty_rate >= 0.95`
- `asr_blank_argmax_rate <= 0.95`
- `asr_beam_wer < 0.95`
- `asr_beam_cer < 0.80`

These are minimum gates, not finish-line targets. Their purpose is to reject empty, all-blank, or obviously collapsed decode behavior.

TTS usable gate:

- `tts_finite_output_rate = 1.00`
- `tts_non_silent_rate >= 0.95`
- median generated/reference duration ratio in `[0.6, 1.8]`
- `tts_collapsed_output_rate <= 0.10`
- save at least `16` fixed qualitative audio samples and spectrograms per checkpoint

`tts_mel_l1` should still be logged, but it cannot by itself define “usable.”

Evaluation requirements:

- held-out ASR split required
- held-out TTS split required
- saved decode/synthesis artifacts required
- probe protocol required, but probes are secondary until the usable gate is met

## 3. Phase B: Fair Comparison Plan

Once Phase A succeeds, Phase B compares:

- `unified_shared_trunk`
- `unified_factorized`
- optional `unified_full_share`

### What must be fixed across models

- same training data and held-out splits
- same tokenizer/text frontend
- same optimizer, learning-rate schedule, batch size, and total step budget
- same checkpoint selection rule
- same ASR decode protocol
- same TTS synthesis protocol and vocoder backend
- same prompt lists, artifact dumps, and W&B logging fields
- same probe dataset and probe implementation

### What is allowed to differ

- model structure itself
- whether the model has one shared latent or separate `z_c` / `z_a`
- the exact heads needed to support that structure
- factorization-specific losses if the factorized row requires them

The first fair comparison should be plain and narrow. It should not start with a large recipe stack of staged continuation, ramped weights, or many schedule tricks. Those are follow-up questions, not entry conditions for the main comparison.

### Previous ideas to reintroduce only after Phase A

These remain candidate design choices, not truths:

- `grl_scale`
- injection position
- staged training
- ramped late-phase weighting
- ASR-favoring multitask ratios
- stronger speaker auxiliaries on `z_a`

Recommended order after Phase A:

1. plain structural comparison in the usable regime
2. narrow factorized-internal tuning if factorized is competitive
3. only then broader recipe revisions

## 4. Reuse vs Discard Table

| Keep as-is | Keep but reinterpret / revalidate | Discard from the new mainline |
| --- | --- | --- |
| `Hydra` root groups; runtime launchers on GPUs `2,3`; W&B plumbing; LibriSpeech/LibriTTS dataset loaders; baseline/unified entrypoints; checkpoint-backed ASR eval and probe plumbing | Config tree under `configs/experiment/*`; unified model families; current held-out eval hooks; factorized ideas like `grl_scale`, `decoder_input`, staged/ramped training; stronger-validation artifacts; current docs that still contain useful observations once relabeled as exploratory | Proxy-first framing as the main project story; clean-100 short-budget probe wins as the main comparison target; “factorized staged/ramped” as the default paper row; broad ablation sweeps before a usable baseline; paper-facing docs as active source-of-truth planning artifacts |
| Current dataset policy: LibriSpeech for ASR, LibriTTS for TTS | Existing TTS eval path, because it is teacher-forced reconstruction only; existing TTS speaker-conditioning setup, because split-local speaker IDs make held-out evaluation questionable; current `dev-clean` habit, because TTS needs a speaker-preserving primary holdout before speaker conditioning is redesigned | Using teacher-forced mel reconstruction as sufficient evidence of usable TTS |
| Held-out probe utilities and latent statistics code | Previous results summaries, stronger-validation batches, and experiment logs as failure-mode evidence and hypothesis generators | Treating any previous result sheet as a paper-ready mainline result table |

## 5. First Executable Batch

Keep the first batch small and coherent. Its purpose is only to answer: can the platform enter a usable regime?

### Batch U0

Run 1:

- model: `asr_only`
- train split: LibriSpeech `train-clean-100`
- held-out split: LibriSpeech `dev-clean`
- budget: `15000` steps
- required outputs:
  - greedy and beam WER/CER
  - non-empty rates
  - blank metrics
  - fixed decode samples

Run 2:

- model: `tts_only`
- train split: LibriTTS `train-clean-100` minus a speaker-preserving utterance-heldout subset
- held-out split: that utterance-heldout subset
- budget: `15000` steps
- required outputs:
  - text-only synthesis artifacts
  - non-silent / finite-output rates
  - duration statistics
  - collapse diagnostics
  - paired mel L1 for reference

Run 3:

- model: `unified_shared_trunk`
- train data:
  - LibriSpeech `train-clean-100`
  - LibriTTS `train-clean-100` with the same holdout policy
- held-out data:
  - LibriSpeech `dev-clean`
  - LibriTTS speaker-preserving utterance-heldout subset
- budget: `20000` joint steps
- checkpoints to read out: `5000`, `10000`, `20000`
- required outputs:
  - all ASR decode metrics above
  - all TTS synthesis metrics above
  - held-out probe summary only after decode/synthesis readout

Do not add `unified_factorized`, `unified_full_share`, `grl_scale` sweeps, injection sweeps, or staged/ramped schedules to Batch U0.

## 6. Risks

### Main risks

- the current model family may simply be too weak to reach usable decode behavior even with cleaner evaluation
- TTS may remain blocked until duration/length generation is redesigned
- held-out TTS conditioning may remain invalid until speaker-ID handling is redesigned
- more training scale alone may not solve the above

### What failure in Phase A means

If `asr_only` and `tts_only` cannot each hit the minimum gate, the platform is not ready for unified comparison. If the single-task rows work but `unified_shared_trunk` cannot, that means the unification recipe or model family is not yet viable at this scale. In either case, Phase B should not start.

### What evidence justifies continuing to Phase B

Continue only if:

- `asr_only` is no longer blank/empty on held-out data
- `tts_only` produces clearly non-degenerate held-out synthesis
- `unified_shared_trunk` reaches the same minimum usable gate
- the held-out decode and synthesis protocol is stable enough that failures are interpretable

## 7. Files, Docs, And Configs To Update

### Active docs to update now

- `README.md`
- `PLAN.md`
- `docs/research_plan.md`
- `docs/technical_design.md`
- `docs/implementation_runbook.md`
- `docs/ablation_matrix.md`

### Existing docs to relabel as exploratory

- `docs/results_summary.md`
- `docs/paper_results_draft.md`
- `docs/experiment_tracking.md`
- `docs/plans/2026-03-11-stronger-validation-design.md`

### Configs to update or add next

- update `configs/config.yaml` project metadata so the repo is not named around factorization
- add a Phase A ASR calibration experiment leaf
- add a Phase A TTS calibration experiment leaf
- add a Phase A unified shared-trunk experiment leaf
- add a speaker-preserving LibriTTS holdout data leaf
- move current `unified_ablation`, `unified_staged`, `unified_asr_extension`, and `unified_stronger_*` leaves under an exploratory namespace or relabel them accordingly

### Training/eval components that need redesign

- `src/tasks/tts_task.py`
- `src/tasks/unified_task.py`
- `src/models/baselines/tts_mel.py`
- `src/models/unified/shared_trunk.py`
- `src/models/unified/full_share.py`
- `src/models/unified/factorized_share.py`
- TTS evaluation support under `src/evaluation/`

## 8. Repo Sufficiency Recommendation

The existing repo is sufficient as a scaffold. It is not yet sufficient as a usable-regime unified comparison platform.

Keep the following as-is:

- Hydra/config/runtime structure
- W&B logging surface
- loaders and collators, unless specific bugs are found
- ASR decode/probe plumbing

Redesign the following before Phase A execution:

- TTS inference without ground-truth `mel_lens`
- held-out TTS speaker-conditioning semantics
- TTS artifact-oriented evaluation
- Phase A-specific experiment leaves and launch scripts

## 9. Repository Cleanup Plan

### Active surface

Keep the active surface small:

- `README.md`
- `PLAN.md`
- `docs/research_plan.md`
- `docs/technical_design.md`
- `docs/implementation_runbook.md`
- `docs/ablation_matrix.md`
- `docs/plans/2026-03-11-usable-regime-reset-design.md`

### Exploratory surface

Archive or relabel the proxy-first materials:

- move old result and paper-facing docs into an exploratory section or directory
- remove direct links to them from the active README/runbook
- relabel exploratory launchers and experiment leaves so they are not mistaken for the mainline

### Config and script cleanup

- keep active Phase A / Phase B configs in the top-level experiment namespace
- move prior ablation and stronger-validation configs under an `exploratory` namespace
- rename or move batch scripts like `run_ablation_suite.sh`, `run_stronger_validation_batch.sh`, and `run_phase2b_recipe_revision_batch.sh` so they are clearly exploratory

### Documentation cleanup

- keep prior work readable, but add a short banner to every exploratory document
- make the reset design the first linked plan from `README.md`
- stop using paper-facing drafts as active planning documents

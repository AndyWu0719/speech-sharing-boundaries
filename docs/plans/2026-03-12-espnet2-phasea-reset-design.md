# ESPnet2-Style Phase A Reset Design

Date: 2026-03-12

## 1. Decision And Recommendation

Three plausible reset paths exist.

Option A, recommended: keep the current repo scaffold, but reset the active mainline around an ESPnet2-style recipe discipline. That means task baselines first, explicit train and held-out splits, recipe-named Hydra leaves, checkpoint-backed evaluation, objective metrics, and qualitative artifacts saved by default. `SpeechT5` remains only an architecture reference for later unified design choices. This is the best option because it preserves the usable parts of the repo, avoids a full framework migration, and directly attacks the actual blocker shown by the current outputs: the platform does not yet have a credible usable-regime recipe.

Option B: migrate all training immediately onto ESPnet2 itself. That would buy stronger recipe priors, but it would also reset the codebase, Hydra surface, and experimental continuity. Given the existing scaffold, this is too disruptive for the current phase.

Option C: continue the current repo with only minor budget increases. This is not credible. The current baseline models are extremely small: roughly `126k` parameters for `asr_ctc`, `284k` for `tts_mel`, and `210k` for `unified_shared_trunk`. The Phase A outputs confirm that TTS validity heuristics can pass while ASR remains unusable, and unified ASR remains much worse. The problem is not only evaluation framing. It is also recipe maturity and model capacity.

The reset should therefore keep the codebase, discard the proxy-first mainline, and rebuild the active recipe surface around a minimally usable ESPnet2-style baseline strategy.

## 2. Phase A Objective And Success Rule

Phase A has one job: establish a minimally usable comparison platform before reopening latent-sharing ablations.

The target models are exactly:

1. `asr_only`
2. `tts_only`
3. `unified_shared_trunk`

`unified_factorized` and `unified_full_share` are removed from the Phase A mainline. They become explicit Phase B candidates only after `unified_shared_trunk` satisfies both held-out task gates.

The central rule is strict: no final comparison is valid until the compared rows are at least minimally usable. Proxy-only wins do not count. Probe-only wins do not count. Teacher-forced reconstruction wins do not count. The promotion rule is held-out decode and synthesis quality.

The current repo results justify this reset. `tts_only` already passes a light validity check at `15000` steps, but `asr_only` still sits around `0.951` beam WER and `0.542` beam CER on LibriSpeech `dev-clean`, while `unified_shared_trunk` remains effectively unusable on ASR at `10000` steps with beam WER `1.0` and blank argmax near `1.0`. That is enough evidence to stop mechanism-first work. The bottleneck is now clear: usable-regime recipe quality, especially for ASR and unified ASR.

Phase A therefore needs a recipe reset, not another ablation pass. Once the three Phase A rows are stable and usable on held-out evaluation, Phase B can reopen fair structural comparisons.

## 3. Exact Phase A Data Protocol

The Phase A data policy should mirror ESPnet2 recipe discipline by making train and evaluation surfaces explicit and non-negotiable.

ASR:

- train split: LibriSpeech `train-clean-100`
- held-out split: LibriSpeech `dev-clean`
- diagnostics: optional train-slice spot checks only for debugging, never as the main gate

TTS:

- train split: LibriTTS `train-clean-100`
- primary held-out split: a speaker-preserving utterance-heldout subset derived from LibriTTS `train-clean-100`
- secondary diagnostic split: LibriTTS `dev-clean`

Unified:

- ASR train/eval exactly follow the ASR protocol above
- TTS train/eval exactly follow the TTS protocol above
- the unified recipe must not silently substitute easier or train-slice evaluation surfaces

The speaker-preserving holdout remains the correct Phase A gate because the current TTS conditioning path is still speaker-ID based. Official LibriTTS `dev-clean` stays useful as a secondary diagnostic, but it should not be the primary promotion rule until speaker conditioning is redesigned more fundamentally.

Every Phase A run should have one explicit recipe bundle:

- train config leaf
- eval config leaf
- fixed artifact directory layout
- fixed checkpoint naming
- fixed held-out qualitative panel

This is the point of the reset: make the evaluation surface as disciplined as the training surface, so later model comparisons mean something.

## 4. Exact Minimum Usable Gates

The usable gates should be tightened to the values you specified and made the default reporting contract.

ASR minimum usable gate:

- greedy non-empty hypothesis rate `>= 0.95`
- beam non-empty hypothesis rate `>= 0.99`
- blank argmax rate `<= 0.80`
- beam WER `<= 0.50`
- beam CER `<= 0.25`
- saved decode samples required

TTS minimum usable gate:

- finite-output rate `= 1.00`
- non-silent rate `>= 0.98`
- collapsed-output rate `<= 0.05`
- median duration ratio in `[0.80, 1.25]`
- text-only synthesis required without ground-truth mel lengths
- saved wav plus spectrogram artifact panel required

Supporting, not gating, diagnostics should be added when available:

- ASR-on-TTS CER
- speaker cosine similarity
- MCD
- F0 statistics

Unified shared-trunk Phase A success requires satisfying both the ASR gate and the TTS gate on held-out evaluation. Probe results may still be logged, but they must not be treated as primary evidence until the decode and synthesis behavior is already usable.

This is intentionally ESPnet2-like in spirit: recipe-driven evaluation first, qualitative artifacts preserved by default, and held-out metrics as the promotion rule. The project should stop treating probe improvements as permission to move forward when the outputs are still clearly degenerate.

## 5. Budget And Capacity Reset

The old budgets are not credible anymore. The current active numbers, `15000` to `20000` steps on sub-megaparameter models, are too small for the new gates.

Official ESPnet2 reference points show the gap clearly. The LibriSpeech ASR Conformer recipe reports a `116.15M` parameter model trained for `50` epochs on `train_960`; the LibriTTS FastSpeech2 recipe uses `250000` updates, and the LibriTTS VITS recipe uses `1000000` iterations on `train-clean-460`. Phase A does not need to match those scales, but it does need to be plausibly downstream of them rather than two orders of magnitude smaller in both model size and optimization horizon.

Recommended practical minimum on GPUs `2,3` with `24GB` VRAM each:

- `asr_only`: `80000` optimizer steps
- `tts_only`: `100000` optimizer steps
- `unified_shared_trunk`: `120000` joint steps

Recommended checkpoint readouts:

- `asr_only`: every `10000` steps after step `20000`
- `tts_only`: every `10000` steps after step `20000`
- `unified_shared_trunk`: every `10000` steps after step `20000`, with formal held-out readouts at `40000`, `80000`, and `120000`

Capacity recommendation:

- current models are not sufficient
- replace them with the smallest stronger baseline that is still practical: roughly `10M` to `25M` parameters per single-task row and a unified row in the same general band
- concretely, move from `1x96` GRU-style stacks to small Conformer or Transformer-style encoders/decoders, or at minimum multi-layer bidirectional recurrent stacks with substantially larger hidden size and explicit prenets/postnets

Without that shift, the new gates are unlikely to be reachable.

## 6. First Executable Batch And Bottlenecks

The first executable batch should be `U0-reset`, and it should be narrow.

Run 1: `asr_only`

- data: `train-clean-100` -> `dev-clean`
- model: new Phase A ASR baseline
- budget: `80000` steps
- stop early only if the held-out ASR gate is reached decisively

Run 2: `tts_only`

- data: LibriTTS `train-clean-100` -> speaker-preserving utterance holdout
- model: new Phase A TTS baseline
- budget: `100000` steps
- text-only synthesis must be exercised during readouts

Run 3: `unified_shared_trunk`

- same data scope and held-out policy
- same recipe discipline
- budget: `120000` joint steps
- formal readouts at `40000`, `80000`, `120000`

GPU policy:

- keep GPUs `2,3` as the default training pair
- use `bf16`, gradient accumulation, and dynamic bucketing to raise utilization safely
- for independent eval jobs, run single-GPU held-out readouts after checkpoint save so training does not starve

Expected bottlenecks:

- training compute for the stronger baselines
- data loading and feature extraction if bucketing and worker counts stay at the current toy defaults
- TTS artifact generation during eval

The current `batch_size: 2`, `num_workers: 0` defaults are debug defaults, not recipe defaults. They need to be promoted into real Phase A recipe settings.

## 7. Exact Files And Cleanup Classification

Files and configs that must change for the new mainline:

- `README.md`
- `PLAN.md`
- `docs/research_plan.md`
- `docs/technical_design.md`
- `docs/implementation_runbook.md`
- `docs/ablation_matrix.md`
- `configs/config.yaml`
- `configs/trainer/default.yaml`
- `configs/runtime/gpu23.yaml`
- `configs/data/librispeech_phasea_clean100_devclean.yaml`
- `configs/data/libritts_phasea_clean100_holdout.yaml`
- `configs/data/unified_phasea_clean100_holdout.yaml`
- add new recipe leaves under `configs/experiment/phasea_*.yaml`
- `configs/model/asr_ctc.yaml`
- `configs/model/tts_mel.yaml`
- `configs/model/unified_shared_trunk.yaml`
- `src/models/baselines/asr_ctc.py`
- `src/models/baselines/tts_mel.py`
- `src/models/unified/shared_trunk.py`
- `src/tasks/asr_task.py`
- `src/tasks/tts_task.py`
- `src/tasks/unified_task.py`
- `src/evaluation/asr_metrics.py`
- `src/evaluation/tts_metrics.py`
- `src/evaluate.py`
- `scripts/launch_train.sh`
- `scripts/launch_eval.sh`
- `scripts/_launch_module.sh`
- replace exploratory launchers with Phase A recipe launchers
- update contract and smoke tests under `tests/contract`, `tests/baselines`, and `tests/unified`

Cleanup classification:

- keep active: `src/`, `configs/`, `tests/`, `scripts/launch_train.sh`, `scripts/launch_eval.sh`, `scripts/_launch_module.sh`, `outputs/phasea_u0_20260311` as the most relevant evidence of why the reset is needed
- archive or relabel as exploratory: `docs/results_summary.md`, `docs/paper_results_draft.md`, `docs/experiment_tracking.md`, `docs/plans/2026-03-11-stronger-validation-design.md`, `outputs/ablation_batch*`, `outputs/asr_continuation_large_20260311`, `outputs/asr_extension_clean100_20260311`, `outputs/phase2_stronger_validation_20260311`, `outputs/phase2b_recipe_revision_20260311`
- safe to remove after archive confirmation: `outputs/unified_ablation`, stale launcher logs under exploratory output roots, any obsolete recipe launchers that point back to factorized-first Phase 2 and Phase 2B workflows

Deferred to Phase B explicitly:

- `unified_factorized`
- `unified_full_share`
- `grl_scale`
- injection position
- staged and ramped factorized protocols

They are not deleted intellectually. They are removed from the active mainline until the usable baseline exists.

# Implementation Runbook

## Environment

Use conda:

```bash
conda env create -f environment.yml
conda activate unified-asr-tts
```

Project experiments are expected to run in the dedicated conda env `unified-asr-tts` unless intentionally overridden. The Phase A orchestrator now defaults `CONDA_ENV_NAME=unified-asr-tts`.

Hard requirements:

- use conda env `unified-asr-tts` for official runs unless a debug override is explicit
- use Hydra composition for all train / evaluate / probe entrypoints
- use GPUs `2,3` by default for official runs
- keep W&B enabled by default; use `logging.mode=disabled` only for debug or recovery reruns
- preserve staged unified checkpoints at `40k`, `80k`, and `120k`; do not rely on `latest.pt` alone for exploratory continuations

Required TTS evaluation dependencies in that env:

- `scikit-image` for `tts_mel_ssim`
- `pesq` for `tts_waveform_pesq`
- `pystoi` for `tts_stoi` and `tts_estoi`
- `torchaudio` prototype pipelines for the frozen `HIFIGAN_VOCODER_V3_LJSPEECH` bundle used by the repaired TTS eval path
- `transformers` for the external SpeechT5 control baseline, `microsoft/speecht5_hifigan`, and the `microsoft/wavlm-base-plus-sv` speaker-embedding backend

The first repaired-TTS eval that uses `tts_waveform_backend=hifigan_v3_ljspeech` will populate the torchaudio checkpoint cache if that vocoder bundle is not already present.

The first external SpeechT5 control eval, U3 run, or A1-TTS run will populate the Hugging Face cache for:

- `microsoft/speecht5_tts`
- `microsoft/speecht5_hifigan`
- `microsoft/wavlm-base-plus-sv`

The A1 ASR warm-start row uses the official SpeechT5 ASR asset:

- `microsoft/speecht5_asr`

## Active Source Of Truth

- [README.md](../README.md)
- [docs/research_plan.md](research_plan.md)
- [docs/technical_design.md](technical_design.md)
- [docs/ablation_matrix.md](ablation_matrix.md)
- [docs/project_naming.md](project_naming.md)

Historical stage summaries retained as evidence:

- [docs/legacy/phasea_u0_stage_summary.md](legacy/phasea_u0_stage_summary.md)
- [docs/legacy/phasea_u0_tts_failure_analysis.md](legacy/phasea_u0_tts_failure_analysis.md)

## Active Phase A Leaves

- ASR anchor:
  - `data=librispeech_phasea_clean100_devclean`
  - `model=asr_ctc`
  - `trainer=phasea_asr`
  - `experiment=phasea_asr_baseline`
- ASR pretrained-compatible anchor prep:
  - `data=librispeech_phasea_clean100_devclean`
  - `model=asr_speecht5_warmstart_a1`
  - `trainer=phasea_asr_warmstart`
  - `experiment=phasea_asr_warmstart_a1`
- TTS anchor:
  - `data=libritts_phasea_clean100_holdout`
  - `model=tts_mel`
  - `trainer=phasea_tts`
  - `experiment=phasea_tts_baseline`
- TTS control:
  - `data=libritts_phasea_clean100_holdout_repair_u3`
  - `model=tts_speecht5_external_control`
  - `experiment=phasea_tts_speecht5_control_eval`
- TTS active baseline:
  - `data=libritts_phasea_clean100_holdout_repair_u4a`
  - `model=tts_speecht5_warmstart_a1`
  - `trainer=phasea_tts_warmstart`
  - `experiment=phasea_tts_warmstart_a1`
- Unified U0:
  - `data=unified_phasea_clean100_holdout`
  - `model=unified_shared_trunk`
  - `trainer=phasea_unified`
  - `experiment=phasea_unified_shared_trunk`

ASR-only and TTS-only remain required anchor baselines. `asr_ctc` remains the small/fast ASR regression guard. `asr_speecht5_warmstart_a1` is the new pretrained-compatible ASR anchor-prep row. Unified U0 is now a deferred resume target rather than the current launch priority. U2 and U3 remain available as historical TTS repair evidence, but A1-TTS is now the active TTS mainline. The old U4a names remain supported only as deprecated compatibility aliases for historical evidence.

## ASR Warm-Start A1

The next ASR-side architecture step keeps `asr_ctc` intact and adds a pretrained-compatible warm-start row:

- train prep: `task=asr_only`, `data=librispeech_phasea_clean100_devclean`, `model=asr_speecht5_warmstart_a1`, `trainer=phasea_asr_warmstart`, `experiment=phasea_asr_warmstart_a1`
- eval prep: `task=asr_only`, `data=librispeech_phasea_clean100_devclean`, `model=asr_speecht5_warmstart_a1`, `experiment=phasea_asr_warmstart_a1_eval`

A1 contract:

- initialize from `microsoft/speecht5_asr`
- use `SpeechT5Processor` semantics for raw waveform inputs and text targets
- honor `model.pretrained_model_name_or_path`, `model.processor_name_or_path`, `model.local_files_only`, and `model.cache_dir`
- stay checkpoint-backed on the current ASR eval surface; this batch does not add checkpointless ASR eval
- keep freeze-first control through:
  - `model.freeze_backbone`
  - `model.trainable_modules`
  - `model.future_unfreeze_modules`
- current A1 default limited-finetune slice is `model.speecht5.decoder`; later partial unfreeze starts with `model.speecht5.encoder`
- ASR now preserves additive staged readout checkpoints at configured `experiment.readout_steps` as `<checkpoint_stem>_step<step>.pt` when `experiment.checkpoint_path` is set

Interpretation rule:

- `asr_ctc` is still the small/fast regression guard
- A1 is the pretrained-compatible ASR anchor for later unified reuse, not a replacement for every existing ASR debug path

## Historical U1 TTS Repair Track

The next milestone is TTS repair, not canonical Phase B comparison. The repair surface is a separate `tts_only` row:

- train: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair`, `model=tts_speecht5_repair`, `trainer=phasea_tts`, `experiment=phasea_tts_repair_u1`
- eval: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair`, `model=tts_speecht5_repair`, `experiment=phasea_tts_repair_eval`

The U1 repair target stays in the practical small-model range, roughly `100M` to `180M` parameters. It uses a SpeechT5-inspired transformer text-to-mel path with stronger speaker conditioning, decoder-side acoustic modeling, and postnet refinement. ASR is a regression guard only in this milestone, not a co-primary optimization target.

The repair data leaves now carry an explicit frame budget via `data.max_mel_frames`, aligned with `model.max_speech_positions`. By default they deterministically filter overlength samples rather than letting training fail deep inside the decoder. If someone overrides the model frame budget without updating the data budget, `TTSTask` now fails immediately with a clear config error before the model forward.

Promotion gates for the first repaired `tts_only` baseline:

- `tts_asr_wer <= 0.6`
- `tts_asr_cer <= 0.6`
- improved `tts_stoi`, `tts_estoi`, and `tts_waveform_pesq` relative to the current `tts_mel` baseline

## Historical U2 TTS Repair Track

U1 stays intact as the stable-training reference row. U2 is the next `tts_only` repair row focused on free-running generation control rather than scale:

- train: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair`, `model=tts_speecht5_repair_u2`, `trainer=phasea_tts_repair`, `experiment=phasea_tts_repair_u2`
- eval: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair`, `model=tts_speecht5_repair_u2`, `experiment=phasea_tts_repair_u2_eval`

U2 keeps the practical `100M` to `180M` model-size target and changes generation semantics explicitly:

- free-running decode is controlled by a stop-token head plus a reduction factor, not by the old pooled length predictor
- default `reduction_factor=2`
- decode stops on predicted stop probability with the usual frame-budget safety cap from `model.max_speech_positions`
- `reference_mode=none` remains the default milestone setting to avoid target leakage
- the next-round U2 rerun should use the dedicated `phasea_tts_repair` trainer surface, not the older fixed-LR `phasea_tts` defaults

`phasea_tts_repair` adds the minimum next-round training controls for U2:

- deterministic reshuffle per epoch via `trainer.data_seed`
- `trainer.lr_scheduler=linear_warmup_cosine_decay`
- `trainer.warmup_steps`
- `trainer.min_learning_rate`

## External SpeechT5 Control And Historical U3 Evidence

The TTS repair evidence ladder added two SpeechT5-aligned surfaces without touching unified:

- frozen external control eval:
  - `task=tts_only`
  - `data=libritts_phasea_clean100_holdout_repair_u3`
  - `model=tts_speecht5_external_control`
  - `experiment=phasea_tts_speecht5_control_eval`
  - it is eval-only and runs through `python -m src.evaluate` without `experiment.checkpoint_path`
  - if `experiment.artifact_root` is omitted for checkpointless eval, the runtime now falls back to `outputs/<experiment>_<model>_artifacts`
  - teacher-forced labels are padded to the SpeechT5 reduction-factor boundary before loss computation so odd-length eval items match the HF loss contract
- historical small-model U3:
  - train: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair_u3`, `model=tts_speecht5_faithful_u3`, `trainer=phasea_tts_repair`, `experiment=phasea_tts_repair_u3`
  - eval: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair_u3`, `model=tts_speecht5_faithful_u3`, `experiment=phasea_tts_repair_u3_eval`

U3 keeps the practical `100M` to `180M` band but reduces the highest-value SpeechT5 drift from U2:

- default serious speaker conditioning is continuous, from same-speaker reference audio
- the U3 data leaves use `reference_mode=same_speaker_audio`
- holdout eval uses `reference_splits=[train-clean-100]` so the reference utterance stays same-speaker but different-utterance, without target leakage
- same-speaker reference eligibility is enforced at LibriTTS dataset-scan time; phase-A holdout can filter a few low-count speakers out of the U3 train set when no different same-speaker reference remains
- guided attention loss is enabled
- U3 train consumes the native SpeechT5 model-provided loss path; it does not add the repo-local mel/length/stop bundle on top
- U3 train uses the same SpeechT5-aligned spectrogram-label preparation as the external control path, so odd-length targets are padded to the reduction-factor boundary before native loss computation
- U3 free-running eval now translates the frame cap into SpeechT5 generate-time length controls before calling HF generate, so the old 20k checkpoint positional-overrun crash class does not survive to post-hoc truncation
- the spectrogram/vocoder contract switches to `speecht5_tts` plus `speecht5_hifigan`

Interpretation rule preserved from this milestone:

- if the frozen external SpeechT5 control is intelligible on this eval stack while our row still fails free-running intelligibility, reduce architectural drift before inventing more custom TTS variants
- the external SpeechT5 control remains eval-only and does not participate in training

## A1-TTS Warm-Start Mainline

The active version after the scratch-style U3 recipe is a pretrained-compatible warm-start row rather than another from-scratch variant:

- train: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair_u4a`, `model=tts_speecht5_warmstart_a1`, `trainer=phasea_tts_warmstart`, `experiment=phasea_tts_warmstart_a1`
- eval: `task=tts_only`, `data=libritts_phasea_clean100_holdout_repair_u4a`, `model=tts_speecht5_warmstart_a1`, `experiment=phasea_tts_warmstart_a1_eval`

The current LibriTTS warm-start data leaves retain the historical `_u4a` suffix for evidence continuity. Model and experiment names are the canonical active A1-TTS names.

A1-TTS design contract:

- initialize from `microsoft/speecht5_tts`
- use official `SpeechT5Processor` tokenizer / processor semantics on raw LibriTTS text rather than the repo grapheme tokenizer as the primary model frontend
- keep the current Phase A holdout/eval stack and the current TTS task/evaluate entrypoints
- keep the initial speaker-conditioning path simple for A1-TTS: trainable speaker-id embedding lookup, not same-speaker reference audio
- `data.speaker_id_mode=stable_corpus_id` is now a real LibriTTS dataset contract for the warm-start row; it is not a placeholder knob
- use `freeze_backbone=true` plus explicit `model.trainable_modules` for the first limited-finetune stage
- reserve `model.future_unfreeze_modules` as the clean surface for later partial unfreeze; do not treat it as active in the first dry-run batch
- allow checkpointless eval through the standard `python -m src.evaluate` entrypoint because the row can be instantiated directly from pretrained cache
- TTS eval precedence is now explicit: if `experiment.checkpoint_path` is set, that checkpoint is loaded and evaluated; checkpointless eval is used only when no checkpoint path is provided
- if `experiment.artifact_root` is omitted for checkpointless A1-TTS eval, artifacts default to `outputs/<experiment>_<model>_artifacts`
- the `speecht5_tts` mel backend now honors the same offline/cache contract as warm-start model loading through `data.speecht5_processor_name_or_path`, `data.speecht5_local_files_only`, and `data.speecht5_cache_dir`
- deprecated aliases remain loadable:
  - `tts_speecht5_warmstart_u4a`
  - `phasea_tts_warmstart_u4a`
  - `phasea_tts_warmstart_u4a_eval`

Acceleration-prep contract for A1-TTS:

- dataset reuse across epochs: `data.reuse_dataset_instance_across_epochs`
- DataLoader tuning: `data.pin_memory`, `data.persistent_workers`, `data.prefetch_factor`
- future cache surfaces, scaffolded but not yet semantically active:
  - `data.mel_cache_dir`
  - `data.speaker_embedding_cache_dir`
- eval observability hooks:
  - `experiment.eval_progress_every_n_batches`
  - `experiment.eval_summary_path`

Current low-risk runtime status for A1-TTS:

- dataset reuse across epochs is real inside a `TTSTask` instance; it reuses the scanned `LibriTTSDataset` object without changing dataset contents
- DataLoader worker-only tuning stays semantics-preserving:
  - `persistent_workers` and `prefetch_factor` are only applied when `data.num_workers > 0`
  - non-positive `data.prefetch_factor` now fails early with a clear error instead of leaking into runtime
- the SpeechT5 offline/cache contract is aligned across model and data paths:
  - `model.local_files_only` / `model.cache_dir`
  - `data.speecht5_local_files_only` / `data.speecht5_cache_dir`
- `experiment.eval_summary_path` now writes a running local summary during eval and overwrites it with the final completed summary at the end
- `experiment.eval_progress_every_n_batches` now emits flushed start / progress / finish lines so long evals are observable in log files instead of looking stalled
- `experiment.tts_eval_profile=fast|full` now controls post-generation TTS summary cost explicitly:
  - `fast` keeps staged checkpoint decision metrics and marks summaries/logs as fast-profile runs
  - `full` preserves the canonical full metric bundle for final reporting
- full-profile TTS eval now reuses rendered reference waveforms within a single eval run instead of recomputing the same reference side twice for teacher-forced and free-running summaries
- TTS eval running summaries now persist the current substage and elapsed timing during the heavy post-generation summary phase

Current mainline interpretation:

- external control remains the eval-stack validation anchor
- U2 and U3 remain evidence about the failure modes of the scratch repair ladder
- A1-TTS is the validated active TTS baseline
- the next phase should reuse the A1-TTS chassis for pretrained-compatible unified experiments after ASR-only reconfirm if needed

## U_full Full-Share Baseline

`unified_speecht5_u_full` remains the SpeechT5-style full-share unified row. It now has two explicit initialization surfaces:

- fallback comparison surface:
  - `model=unified_speecht5_u_full`
  - `experiment=phasea_unified_speecht5_u_full`
  - `shared_backbone_init_strategy=task_checkpoint_fallback`
- canonical official-base-converted surface:
  - `model=unified_speecht5_u_full_official_base`
  - `experiment=phasea_unified_speecht5_u_full_official_base`
  - `experiment=phasea_unified_speecht5_u_full_official_base_eval`
  - `shared_backbone_init_strategy=official_base_converted`

The canonical converted official-base artifact path is repo-local and reproducible:

- `artifacts/speecht5_official_base/ajyy--SpeechT5__speecht5_base__hf_shared_backbone`

Populate it with:

```bash
/data0/determined/users/andywu/config/.conda/envs/unified-asr-tts/bin/python \
  scripts/convert_speecht5_official_base.py \
  --local-files-only
```

Interpretation rule:

- the official-base-converted row is now the intended mainline full-share baseline
- the old fallback surface stays available only as an explicitly labeled comparison baseline
- this is converted shared-backbone initialization, not a full fairseq-runtime reproduction of the original SpeechT5 training stack

Later conditioned single-task variants remain optional:

- keep the same warm-start SpeechT5 backbone
- add same-speaker reference conditioning only through a small compatible adapter/projection path after A1-TTS is healthy
- do not redesign the whole backbone

## Legacy Phase A U0 Launcher Reference

```bash
ASR_TRAIN_ROOT=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
ASR_EVAL_ROOT=/data0/determined/users/andywu/data/raw/LibriSpeech/dev \
TTS_ROOT=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
scripts/launch_phasea_u0_orchestrator.sh
```

`PHASEA_U0_MODE=serial` remains the historical U0 workflow. It launches the anchor baselines concurrently, waits for both anchor stages and their evals to finish cleanly, then launches unified:

- `asr_only` on GPU 2 to `80000` steps, then held-out eval
- `tts_only` on GPU 3 to `100000` steps, then held-out eval
- `unified_shared_trunk` with readouts at `40000`, `80000`, `120000`

Optional gate mode keeps the same concurrent-anchor shape, but bounds the anchor stages before handing off to unified:

```bash
PHASEA_U0_MODE=gate \
ASR_GATE_STEPS=20000 \
TTS_GATE_STEPS=30000 \
PHASEA_U0_GATE_SKIP_ANCHOR_EVAL=1 \
ASR_TRAIN_ROOT=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
ASR_EVAL_ROOT=/data0/determined/users/andywu/data/raw/LibriSpeech/dev \
TTS_ROOT=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
scripts/launch_phasea_u0_orchestrator.sh
```

Launcher interface:

- `PHASEA_U0_MODE=serial|gate`
- `ASR_GATE_STEPS`
- `TTS_GATE_STEPS`
- `PHASEA_U0_GATE_SKIP_ANCHOR_EVAL`

Gate mode still launches ASR on GPU 2 and TTS on GPU 3 concurrently. It uses bounded `trainer.max_steps` overrides for the anchor stages, then starts `unified_shared_trunk` only after both anchor stages finish. If `PHASEA_U0_GATE_SKIP_ANCHOR_EVAL=0`, the bounded anchor evals still run before unified.

If an isolated worktree needs an explicit holdout manifest path, set `TTS_HOLDOUT_MANIFEST=/abs/path/to/libritts_train_clean_100_phasea_holdout.tsv`; the launcher forwards it to both the TTS-only and unified Phase A leaves.

`scripts/run_phasea_u0_reset.sh` remains the broader reset/ablation batch launcher. Treat both launchers as legacy U0 orchestration helpers while repaired `tts_only` is the active gating milestone.

## Evaluation Notes

`src.evaluate` and `src.probe` now treat W&B as best-effort at the end of the run. If local metrics, summaries, and artifacts are already materialized, a late W&B online init/update/finish failure should warn and fall back rather than marking the whole eval/probe run as failed.

TTS evaluation keeps the existing mel-space and usability checks, and now separates the readout into:

- mel-space reconstruction: `tts_mel_l1`, `tts_mel_ssim`
- waveform/usability: `tts_finite_output_rate`, `tts_non_silent_rate`, `tts_duration_ratio_median`, `tts_collapsed_output_rate`
- intelligibility: `tts_asr_backend`, `tts_asr_wer`, `tts_asr_cer`
- objective waveform metrics: `tts_waveform_pesq`, `tts_stoi`, `tts_estoi`, `tts_mcd`

For repaired TTS rows, the eval summary also exposes explicit teacher-forced vs free-running diagnostics:

- `teacher_forced_tts_mel_l1`
- `teacher_forced_tts_asr_wer`, `teacher_forced_tts_asr_cer`
- `free_running_tts_asr_wer`, `free_running_tts_asr_cer`
- teacher-forced and free-running waveform/mel metrics with the same `teacher_forced_...` and `free_running_...` prefixes

The default intelligibility backend is the fixed torchaudio bundle `torchaudio_wav2vec2_asr_base_960h`. In local smoke tests, a debug backend override is used to avoid external model downloads; that is a test-only shortcut, not the default research backend.

Signal domains:

- `tts_mel_l1` and `tts_mel_ssim` are computed on teacher-forced or generated log-mel targets
- `tts_asr_wer` and `tts_asr_cer` are computed on ASR transcripts from synthesized evaluation audio
- `tts_waveform_pesq`, `tts_stoi`, `tts_estoi`, and `tts_mcd` are computed on the selected synthesized waveform backend; `tts_mcd` uses DTW-aligned MFCC sequences on those waveforms

When using the explicit repaired-TTS diagnostics, treat the unprefixed `tts_*` intelligibility and waveform metrics as the free-running aliases for backward compatibility, and use the prefixed metrics for generation-gap analysis.

Waveform backend policy:

- the legacy/default eval surface still uses `experiment.tts_waveform_backend=griffin_lim`
- the repaired TTS eval surfaces use `experiment=phasea_tts_repair_eval` or `experiment=phasea_tts_repair_u2_eval`, both of which set `tts_waveform_backend=hifigan_v3_ljspeech`
- repaired TTS waveform metrics are computed on frozen-vocoder waveforms from that HiFi-GAN bundle
- the external SpeechT5 control and U3 eval surfaces use `tts_waveform_backend=speecht5_hifigan`
- Griffin-Lim remains available as a fallback/debug path

Human MOS remains the gold-standard human evaluation and is not automated here. Even with the frozen vocoder path, objective waveform metrics are still proxies, not direct human-perceptual replacements.

Unified evaluation now has two explicit surfaces:

- full eval: `experiment=phasea_eval` keeps the default combined ASR+TTS readout, ASR beam metrics, and artifact generation
- fast comparison eval: `experiment=phasea_eval_fast_tts` is for faster 40k/80k/120k checkpoint trend comparison and keeps only the TTS-side path with bounded expensive metrics and no artifact writes by default
- canonical U1 parity eval: `experiment=phasea_unified_speecht5_u1_factorized_eval` now defaults its TTS waveform backend to `speecht5_hifigan` and emits anchor-comparable `teacher_forced_*` / `free_running_*` TTS summary fields while keeping the legacy unprefixed unified `tts_*` fields mapped to the free-running path

Fast comparison overrides:

- `experiment.eval_modalities=all|tts|asr`
- `experiment.compute_asr_beam_metrics=true|false`
- `experiment.tts_metric_examples=<int>`
- `experiment.tts_save_artifacts=true|false`

Fast comparison mode uses the deterministic beginning of the eval stream for any `tts_metric_examples` cap. Use it for checkpoint-to-checkpoint trend comparison, not as a replacement for the final full eval.

## TTS Readout Checkpoints

For TTS train runs, `experiment.readout_steps` now means real preserved stage checkpoints, not just config intent. If `experiment.checkpoint_path=/path/to/run.pt` and `readout_steps=[20000, 40000]`, the runtime keeps:

- final checkpoint: `/path/to/run.pt`
- readout checkpoints: `/path/to/run_step20000.pt`, `/path/to/run_step40000.pt`

The same preserved-snapshot rule now applies to ASR and unified runs as well: when `experiment.checkpoint_path` is set, configured `experiment.readout_steps` write additive `<checkpoint_stem>_step<step>.pt` checkpoints without changing the final checkpoint path.

This is the intended surface for early U2 diagnosis on future reruns and for staged unified evidence collection; it does not require waiting for the final checkpoint before evaluating trend shifts.

Current interpretation rule:

- Phase A/U0 ASR evidence is usable
- Phase A/U0 TTS evidence is still below the intelligibility bar
- do not start the canonical Phase B mechanism table until the TTS baseline is repaired

## Canonical Phase B Surface

The canonical comparison family is implemented in code and Hydra config:

- `task=unified_full_share`, `data=unified_librispeech_libritts`, `model=unified_full_share_300m`, `experiment=unified_canonical_ablation`
- `task=unified_shared_trunk`, `data=unified_librispeech_libritts`, `model=unified_shared_trunk_300m`, `experiment=unified_canonical_ablation`
- `task=unified_factorized_content_only`, `data=unified_librispeech_libritts`, `model=unified_factorized_content_only_300m`, `experiment=unified_canonical_ablation`

`unified_factorized_content_only` is the canonical hypothesis row. Legacy `unified_factorized` remains available only for compatibility, reproducibility, and exploratory reference; it is not the canonical hypothesis row.

Use these source-of-truth references when working on the canonical family:

- `docs/plans/2026-03-15-300m-canonical-sharing-design.md`
- `docs/plans/2026-03-15-300m-canonical-sharing-implementation-plan.md`

Runtime/preflight contract and CLI train smoke coverage now exist for all three canonical launch pairs above. They are comparison surfaces, not replacements for the Phase A default launcher.

## Smoke Verification

```bash
scripts/smoke_test.sh
```

## W&B Modes

- default: `logging.mode=online`
- offline fallback: `logging.mode=offline`
- debug: `logging.mode=disabled`

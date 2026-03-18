# Technical Design

## Active Platform Design

The repository keeps the existing Hydra and entrypoint scaffold, but the active mainline is now baseline-first, recipe-first, and usable-regime-first.

Hydra groups remain:

- `task`
- `data`
- `model`
- `trainer`
- `logging`
- `runtime`
- `experiment`

## Active Phase A Design Choices

- stronger default baseline model sizes in the `10M` to `25M` class
- explicit Phase A trainer leaves for ASR, TTS, and unified U0
- explicit Phase A experiment leaves with fixed readout steps
- ASR support for separate train and eval roots
- checkpoint resume support for `asr_only`, `tts_only`, and `unified_shared_trunk`
- held-out artifact saving by default

## Unified Mainline Contract

- `asr_only` and `tts_only` are anchor rows for recipe validation and runtime-protected baseline surfaces
- `asr_ctc` remains the small/fast ASR regression guard
- `asr_speecht5_warmstart_a1` is the pretrained-compatible ASR anchor-prep row for the next unified phase
- external SpeechT5 control is the current TTS comparison anchor for validating the eval stack
- the active TTS engineering baseline is the warm-start row `tts_speecht5_warmstart_a1`
- U2 and U3 remain in the repository as evidence-bearing TTS repair rows, not the active mainline
- legacy `unified_shared_trunk` is retained as the U0 resume target, but it is not the current launch priority
- the mainline sharing claim is not evaluated until the pretrained-compatible TTS baseline is usable enough to resume unified work
- after unified U0 is usable, the comparison surface is the canonical three-row family: `unified_full_share`, `unified_shared_trunk`, and `unified_factorized_content_only`

## Surface Split

- Phase A active engineering surface:
  - `task=asr_only`, `model=asr_ctc` as small/fast regression guard
  - `task=asr_only`, `model=asr_speecht5_warmstart_a1` as pretrained-compatible anchor prep
  - `task=tts_only`, `model=tts_mel`
  - `task=tts_only`, `model=tts_speecht5_external_control` for eval-only control
  - `task=tts_only`, `model=tts_speecht5_warmstart_a1` for active warm-start training and staged eval
  - preserved TTS evidence rows:
    - `task=tts_only`, `model=tts_speecht5_repair_u2`
    - `task=tts_only`, `model=tts_speecht5_faithful_u3`
  - legacy `task=unified_shared_trunk`, `model=unified_shared_trunk` as frozen U0 reference
  - legacy `task=unified_factorized`, `model=unified_factorized` for compatibility and exploratory reference
- Phase B canonical comparison family:
  - `task=unified_full_share`, `model=unified_full_share_300m`
  - `task=unified_shared_trunk`, `model=unified_shared_trunk_300m`
  - `task=unified_factorized_content_only`, `model=unified_factorized_content_only_300m`
- all three canonical task/model pairs are now protected by runtime/preflight contract tests and CLI train smoke coverage
- `unified_factorized_content_only` is the canonical hypothesis row
- legacy `unified_factorized` is not the canonical hypothesis row and remains outside the main mechanism table

## Phase B Canonical Family

- the first controlled mechanism study uses one SpeechT5-like continuous encoder-decoder family rather than multiple unrelated published architectures
- the family target is roughly `300M` parameters excluding the frozen vocoder
- the three mechanism rows are:
  - `task=unified_full_share`, `model=unified_full_share_300m`
  - `task=unified_shared_trunk`, `model=unified_shared_trunk_300m`
  - `task=unified_factorized_content_only`, `model=unified_factorized_content_only_300m`
- `unified_factorized_content_only` means:
  - shared `z_c` for content
  - private `z_a` for acoustics
  - shared blocks operate only on `z_c`
  - `z_a` is injected only on the TTS acoustic path
- the older exploratory `unified_factorized` row is not the same experimental unit because it bundles GRL and auxiliary disentanglement losses into the structure and remains a compatibility surface only

## Phase B Ablation Contract

- keep `data`, `trainer`, `runtime`, logging, and readout cadence fixed across all unified rows
- keep multitask sampling policy fixed across all unified rows
- match `hidden_dim`, `encoder_layers`, `num_speakers`, and speaker-conditioning width as closely as architecture permits
- match total parameter count and activated private capacity as closely as architecture permits
- vary only the sharing boundary and the minimum structure-specific arguments required by that boundary
- do not mix in `grl_scale`, injection-position, or staged-training sweeps during the first sharing-structure comparison
- if capacity is not matched, the run counts as recipe exploration rather than evidence about the sharing boundary

## Runtime

- launcher: `torchrun`
- default visible GPUs: `2,3`
- single-GPU fallback remains available
- all official train / evaluate / probe runs should use conda env `unified-asr-tts` unless explicitly overridden
- Hydra config composition is mandatory for train / evaluate / probe entrypoints
- staged unified runs must preserve `40k`, `80k`, and `120k` checkpoints if later checkpoint comparison is required

## ASR Warm-Start Direction

- keep `asr_ctc` intact for fast regression checks
- add `asr_speecht5_warmstart_a1` as the new pretrained-compatible ASR anchor-prep row
- initialize from the official Hugging Face checkpoint `microsoft/speecht5_asr`
- use `SpeechT5Processor` semantics for audio feature extraction and text labels
- keep the row inside the existing `task=asr_only` train/evaluate entrypoints
- use a conservative freeze-first control surface before any broader ASR sweep

## Evaluation

- `src.evaluate` is the held-out readout path for ASR and TTS
- `phasea_eval` is the common held-out eval leaf
- `phasea_eval_fast_tts` exists only for checkpoint trend comparison; it is not a replacement for the full eval surface
- probes remain available, but they are not the promotion gate in Phase A
- the first promotion gate is a usable unified checkpoint family, not probe separation
- the legacy/default TTS eval surface still supports Griffin-Lim waveform artifacts for diagnostics
- the repaired TTS eval surface adds an explicit frozen-vocoder path and still does not replace human listening tests
- TTS eval stage 1 acceleration is now part of the active A1-TTS surface: `tts_eval_profile=fast` for staged checkpoint monitoring and `tts_eval_profile=full` for canonical full reporting

## Archive Boundary

Factorized and stronger-validation code paths remain in the repo for later reproducibility, but they are no longer the main comparison surface for the current research question. The legacy small unified leaves remain available for compatibility and exploratory reference. Capacity-matched sharing claims should be made against the canonical `300M` family, not against the older toy-scale rows.

## Current Phase Decision

The current blocker is not ASR. The current blocker is TTS free-running intelligibility. That means:

- do not make sharing-boundary claims from the present Phase A/U0 TTS results
- do not promote to canonical Phase B comparison yet
- do not resume unified launch as the main engineering priority yet
- treat the pretrained-compatible A1-TTS row as the active gating milestone
- preserve U2 and U3 as failure-mode evidence, but do not continue the scratch-style U3 recipe as the mainline answer
- if needed, reconfirm ASR-only before resuming unified experiments on the pretrained-compatible chassis

## U1 TTS Repair Baseline

- the first repair milestone is a separate `tts_only` row: `model=tts_speecht5_repair`
- keep the current `tts_mel` baseline intact for regression comparison; do not mutate it in place
- the repaired row targets roughly `100M` to `180M` parameters
- reuse the canonical transformer building blocks where practical:
  - transformer text encoder
  - decoder-side acoustic model
  - stronger speaker conditioning via the SpeechT5-style speaker/reference encoder
  - postnet acoustic refinement
- the repaired eval path uses an explicit frozen vocoder backend via `experiment=phasea_tts_repair_eval`
- ASR remains a regression guard for the repaired TTS row, not a co-primary optimization target

Promotion gates for the first repaired `tts_only` run:

- `tts_asr_wer <= 0.6`
- `tts_asr_cer <= 0.6`
- improved `tts_stoi`, `tts_estoi`, and `tts_waveform_pesq` relative to `tts_mel`

## U2 TTS Repair Baseline

- preserve U1 as the stable-training comparison row; do not mutate it in place
- the second repair milestone is a separate `tts_only` row: `model=tts_speecht5_repair_u2`
- keep the same practical `100M` to `180M` target band unless new evidence justifies a larger model
- fix the primary diagnosed mismatch by changing generation control, not by changing ASR or jumping to unified
- use a stop-token head plus configurable reduction factor for free-running decode
- keep any length-related signal secondary; it must not be the main inference controller
- eval must report teacher-forced vs free-running intelligibility separately so generation-gap diagnosis is explicit

## Official SpeechT5 Gap List Vs U2

Highest-value gaps identified against the official public SpeechT5 TTS stack:

- speaker conditioning:
  - official SpeechT5 TTS expects normalized continuous speaker embeddings injected through the decoder prenet
  - U2 still uses speaker-id lookup as the primary path
- alignment stabilization:
  - official SpeechT5 TTS enables guided multi-head attention loss
  - U2 has no comparable alignment loss
- positional behavior:
  - official SpeechT5 uses scaled positional encoding and encoder relative-position support
  - U2 uses simpler learned absolute position embeddings
- decoder/vocoder contract:
  - official public inference uses the SpeechT5 spectrogram frontend plus `microsoft/speecht5_hifigan`
  - U2 still runs on the repo’s repaired 22.05 kHz HiFi-GAN-LJSpeech waveform path
- likely causal training-recipe drift:
  - no default serious continuous speaker-embedding path
  - no official guided-attention stabilization
  - different spectrogram/vocoder contract from public SpeechT5

## External SpeechT5 Control, Historical U2/U3 Evidence, And A1-TTS Mainline

- add a frozen external control row:
  - `task=tts_only`
  - `data=libritts_phasea_clean100_holdout_repair_u3`
  - `model=tts_speecht5_external_control`
  - `experiment=phasea_tts_speecht5_control_eval`
- the control row uses public assets:
  - `microsoft/speecht5_tts`
  - `microsoft/speecht5_hifigan`
  - `microsoft/wavlm-base-plus-sv`

U3 is the last scratch-style small-model repair row in the evidence chain, not the active mainline:

- `model=tts_speecht5_faithful_u3`
- default size stays practical at about `116M` parameters
- keep the improved `phasea_tts_repair` trainer and readout surface
- train through the native SpeechT5 loss path so guided attention and the model's own decoder loss are part of the actual objective
- move closer to SpeechT5 where it is most likely causal:
  - SpeechT5 TTS backbone instead of another custom decoder stack
  - continuous speaker embeddings from same-speaker reference audio
  - guided attention loss enabled
  - SpeechT5 spectrogram frontend and SpeechT5 HiFi-GAN waveform backend

Remaining intentional U3 drift:

- keep the repo’s grapheme text frontend rather than switching the whole project to the external SpeechT5 tokenizer
- keep the row small and trainable rather than copying the full public checkpoint size
- keep the external SpeechT5 control eval-only; it is a comparison surface, not a trainable row

Current interpretation:

- external control has already shown non-floor free-running intelligibility on this eval stack
- U2 still fails free-running intelligibility and shows severe over-generation
- U3 preserves useful evidence about the failure mode, but the next implementation direction is the pretrained-compatible A1-TTS warm-start rather than another scratch continuation

## A1-TTS Warm-Start Direction

- canonical single-task warm-start SpeechT5 baseline:
  - initialize from `microsoft/speecht5_tts`
  - use official `SpeechT5Processor` text semantics
  - keep the current LibriTTS Phase A holdout/eval stack
  - keep the current Hydra / `TTSTask` / `src.evaluate` surfaces
  - use freeze-first fine-tuning with explicit `freeze_backbone`, `trainable_modules`, and later `future_unfreeze_modules`
- deprecated historical alias:
  - `tts_speecht5_warmstart_u4a` remains supported only for backward-compatible checkpoint and report interpretation
- future conditioned single-task variants should remain in the `A*` family rather than extending the old `U4*` label

Current A1-TTS status:

- A1-TTS is now the active TTS baseline and the current mainline for downstream unified reuse
- the next research phase should build on the A1-TTS chassis rather than the scratch U3 path

Acceleration should be planned from day one for A1-TTS:

- dataset reuse across epochs
- DataLoader tuning
- target mel cache contract
- speaker embedding cache contract
- eval progress logging and persisted summary path

The detailed proposal and first implementation slice live in:

- [docs/plans/2026-03-18-u4-pretrained-speecht5-design.md](plans/2026-03-18-u4-pretrained-speecht5-design.md)

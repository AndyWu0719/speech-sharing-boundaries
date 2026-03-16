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
- legacy `unified_shared_trunk` is the current U0 engineering baseline because it is the simplest active unified row with both ASR and TTS paths wired
- the mainline claim is not evaluated until one unified row is usable on both tasks
- after U0 is usable, the comparison surface is the canonical three-row family: `unified_full_share`, `unified_shared_trunk`, and `unified_factorized_content_only`

## Surface Split

- Phase A active engineering surface:
  - `task=asr_only`, `model=asr_ctc`
  - `task=tts_only`, `model=tts_mel`
  - legacy `task=unified_shared_trunk`, `model=unified_shared_trunk`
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

## Evaluation

- `src.evaluate` is the held-out readout path for ASR and TTS
- `phasea_eval` is the common held-out eval leaf
- `phasea_eval_fast_tts` exists only for checkpoint trend comparison; it is not a replacement for the full eval surface
- probes remain available, but they are not the promotion gate in Phase A
- the first promotion gate is a usable unified checkpoint family, not probe separation
- the legacy/default TTS eval surface still supports Griffin-Lim waveform artifacts for diagnostics
- the repaired TTS eval surface adds an explicit frozen-vocoder path and still does not replace human listening tests

## Archive Boundary

Factorized and stronger-validation code paths remain in the repo for later reproducibility, but they are no longer the main comparison surface for the current research question. The legacy small unified leaves remain available for compatibility and exploratory reference. Capacity-matched sharing claims should be made against the canonical `300M` family, not against the older toy-scale rows.

## Current Phase Decision

The current blocker is not ASR. The current blocker is TTS intelligibility. That means:

- do not make sharing-boundary claims from the present Phase A/U0 TTS results
- do not promote to canonical Phase B comparison yet
- treat TTS repair as the next gating milestone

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

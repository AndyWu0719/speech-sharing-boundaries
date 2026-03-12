# Research Plan

## Objective

Phase A establishes a minimally usable ASR/TTS comparison platform. Phase B compares latent-sharing strategies only after the compared rows are usable on held-out evaluation.

## Phase A Scope

- ASR: LibriSpeech `train-clean-100` -> `dev-clean`
- TTS: LibriTTS `train-clean-100` -> speaker-preserving utterance holdout
- Unified: shared-trunk only
- Runtime: GPUs `2,3`
- Logging: W&B by default

## Active Phase A Gates

### ASR

- greedy non-empty hypothesis rate `>= 0.95`
- beam non-empty hypothesis rate `>= 0.99`
- blank argmax rate `<= 0.80`
- beam WER `<= 0.50`
- beam CER `<= 0.25`
- saved decode samples required

### TTS

- finite-output rate `= 1.00`
- non-silent rate `>= 0.98`
- collapsed-output rate `<= 0.05`
- duration ratio median in `[0.80, 1.25]`
- text-only synthesis required
- saved wav plus spectrogram panel required

## Phase A Models

- `asr_only`
- `tts_only`
- `unified_shared_trunk`

## Deferred To Phase B

- `unified_factorized`
- `unified_full_share`
- `grl_scale`
- injection position
- staged/ramped factorized training

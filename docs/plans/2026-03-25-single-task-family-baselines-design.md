# Single-Task Family Baselines Design

## Goal

Replace the invalid "unified container with one modality disabled" controls with true single-task baselines that:

- stay in the SpeechT5 official-base family,
- preserve each unified variant's active route structure,
- remove the unused opposite-task branch,
- keep data, caching, logging, and evaluation aligned with the unified baselines.

## Why The Old Controls Failed

The previous matched controls reused `UnifiedTask` or reused a unified family container while simply restricting modalities. That made the controls awkward in two ways:

1. The model still carried dead branch state that was irrelevant to the single-task objective.
2. The optimization recipe was not a real single-task recipe; it was a unified recipe with one side turned off.

This was especially damaging for ASR-only, where the controls produced high-WER template-like outputs and did not behave like a valid single-task SpeechT5 baseline.

## Chosen Design

Use **dedicated single-task family anchors** for each unified variant:

- `full_shared_asr_family_baseline`
- `factorized_asr_family_baseline`
- `full_shared_tts_family_baseline`
- `factorized_tts_family_baseline`

These are not intended to be compared against each other as the main scientific question. The main comparison is:

- `full_shared_baseline` unified vs `full_shared_*_family_baseline`
- `factorized_baseline` unified vs `factorized_*_family_baseline`

This isolates the effect of unified training within each architecture family.

## Architecture Rules

### ASR family baselines

Each ASR family baseline instantiates only the ASR route:

- Speech encoder prenet
- encoder backbone
- decoder backbone
- text decoder prenet
- text decoder postnet

There is no TTS route container, no speaker-conditioning stack, and no dead TTS parameters.

`full_shared_asr_family_baseline` uses the same active ASR route that the full-shared unified row uses:

- official ASR processor/model family
- official-base converted encoder + decoder
- official-base converted ASR route modules

`factorized_asr_family_baseline` preserves the factorized decoder structure used by the unified factorized row:

- encoder shared-style trunk
- decoder layers `0-2` as the prefix block
- decoder layers `3-5` as the ASR suffix block

In single-task ASR this is no longer "shared" with another task, but it preserves the exact active route structure of the factorized unified variant.

### TTS family baselines

Each TTS family baseline instantiates only the TTS route:

- text encoder prenet
- encoder backbone
- decoder backbone
- speech decoder prenet
- speech decoder postnet
- continuous speaker conditioning

There is no ASR route container and no dead ASR parameters.

`full_shared_tts_family_baseline` keeps the active full-shared TTS route structure.

`factorized_tts_family_baseline` keeps the factorized decoder split on the TTS route.

## Matching Contract

The following stay fixed across unified and dedicated single-task family baselines:

- SpeechT5 official-base family
- same converted official-base artifacts
- same LibriSpeech / LibriTTS clean-only splits
- same `dev-clean` primary eval
- same speaker embedding cache
- same mel cache
- same dataset index cache
- same W&B / local logging expectations
- same checkpoint cadence and readout steps

The thing that changes is:

- unified joint optimization vs dedicated single-task optimization
- and, between unified families, the decoder sharing boundary

## Evaluation Contract

### ASR

- train: LibriSpeech `train-clean-100 + train-clean-360`
- eval: LibriSpeech `dev-clean`
- metrics:
  - `asr_seq2seq_loss`
  - `asr_wer`
  - `asr_cer`
  - `asr_beam_wer`
  - `asr_beam_cer`
  - `asr_non_empty_rate`

### TTS

- train: LibriTTS `train-clean-100 + train-clean-360`
- eval: LibriTTS `dev-clean`
- metrics:
  - `teacher_forced_tts_asr_wer`
  - `teacher_forced_tts_asr_cer`
  - `free_running_tts_asr_wer`
  - `free_running_tts_asr_cer`
  - `tts_duration_ratio_median`
  - `tts_mel_l1`
  - `tts_mel_ssim`

## Reporting Interpretation

The main single-task reporting should not ask:

- is `full_shared` single-task better than `factorized` single-task?

The main question is:

- how much does unified training change ASR or TTS relative to the corresponding dedicated family anchor?

That yields two deltas:

- `Delta_full_shared = unified_full_shared - single_task_full_shared_family_anchor`
- `Delta_factorized = unified_factorized - single_task_factorized_family_anchor`

This is the comparison that supports the paper's central claim about information-sharing boundaries.

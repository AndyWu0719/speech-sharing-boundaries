# Research Plan

## Objective

This repository studies unified ASR/TTS under a sharing-boundary hypothesis:

- linguistic and content information should be shared
- acoustic and speaker-dependent information should remain private or be injected only where needed

The current project state is no longer exploratory bootstrap. The first full-share baseline has already been validated end to end. The next phase is a matched factorized comparison built on the same data, logging, checkpoint, and evaluation surface.

## Current Baseline Status

### Completed full-share milestone

The current unified baseline is:

- `task=full_shared_baseline`
- `model=full_shared_baseline`

It has already completed the clean-only 100k training and dev-clean staged evaluation protocol.

Current full-share conclusions:

- full-share is viable on this SpeechT5-style chassis
- ASR is stable and strong across the full run
- teacher-forced TTS is stable and strong
- free-running TTS succeeds in the mid-to-late training window
- the best balanced checkpoint is `step70000`
- the best ASR checkpoint is `step100000`

Canonical references:

- code freeze: `fb3304f`
- eval-complete line: `54400f4`
- summary report:
  [docs/reports/2026-03-23-u3-full-share-clean100k-devclean-summary.md](reports/2026-03-23-u3-full-share-clean100k-devclean-summary.md)

### Current retained baselines

Single-task retained surfaces:

- ASR anchor:
  - `task=asr_only`
  - `model=asr_speecht5_warmstart_a1`
- TTS warm-start anchor:
  - `task=tts_only`
  - `model=tts_speecht5_warmstart_a1`
- TTS external control:
  - `task=tts_only`
  - `model=tts_speecht5_external_control`

Unified retained surface:

- full-share:
  - `task=full_shared_baseline`
  - `model=full_shared_baseline`

## Current Research Question

The next question is no longer “can full-share work at all?” That has been answered.

The next question is:

- compared under a matched recipe, does factorized sharing preserve or improve ASR and TTS relative to the full-share baseline?
- does sharing hurt the single-task routes when they are trained on the same architecture family?

That means the next phase must compare:

1. matched single-task controls
2. full-share unified
3. factorized unified

under the same data and evaluation surface.

## Required Comparison Protocol

### Data

Train on pure clean splits only:

- ASR train: LibriSpeech `train-clean-100 + train-clean-360`
- TTS train: LibriTTS `train-clean-100 + train-clean-360`

Primary evaluation:

- ASR eval: LibriSpeech `dev-clean`
- TTS eval: LibriTTS `dev-clean`

Secondary diagnosis:

- `speaker-preserving holdout`

### Runtime

Default official workflow:

- GPUs `2,3`
- Hydra composition only
- W&B online by default

### Logging and checkpoints

For major unified runs:

- local progress logs required
- W&B config and metrics required
- periodic readout checkpoints required
- final checkpoint required

### Evaluation contract

For unified checkpoints, report both ASR and TTS from the same checkpoint family:

- ASR:
  - seq2seq loss
  - greedy and beam WER/CER
  - non-empty decode rates
- TTS:
  - teacher-forced intelligibility
  - free-running intelligibility
  - mel L1
  - mel SSIM
  - duration ratio
  - collapsed-output rate

## Next Phase: Matched Factorized Study

The next implementation phase is a matched factorized counterpart to `full_shared_baseline`, not a new unrelated architecture.

Non-negotiable matching constraints:

- same SpeechT5 family
- same official-base initialization family
- same clean-only train splits
- same dev-clean evaluation surface
- same W&B and local logging behavior
- same cache and prep acceleration surface
- same checkpoint/readout policy

Only the sharing boundary should change.

## Matched Single-Task Controls

The current single-task anchors remain useful historical references, but the next comparison should add matched controls aligned to the unified family.

Required next controls:

- matched ASR-only on the current full-share/factorized family
- matched TTS-only on the current full-share/factorized family

These controls are needed to answer:

- whether unified sharing hurts the same architecture when trained jointly
- whether factorization reduces that harm

## Exit Criteria For This Phase

This full-share phase is considered complete when:

- the code baseline is frozen
- the staged eval is complete
- the best full-share checkpoints are identified
- the next factorized phase has a clean matched protocol

Those conditions are now satisfied.

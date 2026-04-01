# Project Naming

## Current Naming Policy

Use short names that reflect role, not every historical branch.

### Single-task rows

- ASR anchor:
  - `asr_speecht5_warmstart_a1`
- TTS anchor:
  - `tts_speecht5_warmstart_a1`
- TTS control:
  - `tts_speecht5_external_control`

### Unified row

- canonical full-share baseline:
  - `full_shared_baseline`

`U3` is now only a historical family label attached to older checkpoints and notes.

## Reserved Next-Phase Naming

The next factorized family should be named as a matched successor, not as a legacy carry-over.

Recommended rule:

- keep `full_shared_baseline` for the frozen full-share baseline
- reserve `U4` for the matched factorized family

That keeps the next stage readable:

- `full_shared_baseline` = full-share baseline
- `U4` = factorized counterpart

## Naming Principles

- do not invent new names for historical failures just to preserve every branch
- do not keep deprecated aliases alive once the active code path no longer needs them
- prefer names that match the current experiment role:
  - anchor
  - control
  - full-share baseline
  - factorized baseline

## Artifact Naming

Reporting should reference:

- the code freeze commit
- the eval-complete line when it differs
- the chosen reporting checkpoint

Current full-share artifacts should therefore be described as:

- full-share code freeze: `fb3304f`
- full-share eval-complete line: `54400f4`
- balanced reporting checkpoint: `step70000`
- ASR-best checkpoint: `step100000`

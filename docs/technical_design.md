# Technical Design

## Active Platform Design

The repository keeps the existing Hydra and entrypoint scaffold, but the active mainline is now recipe-first and usable-regime-first.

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
- explicit Phase A trainer leaves for ASR, TTS, and unified shared-trunk
- explicit Phase A experiment leaves with fixed readout steps
- ASR support for separate train and eval roots
- checkpoint resume support for `asr_only`, `tts_only`, and `unified_shared_trunk`
- held-out artifact saving by default

## Runtime

- launcher: `torchrun`
- default visible GPUs: `2,3`
- single-GPU fallback remains available
- conda-based Python `3.11` environment is the recommended setup path

## Evaluation

- `src.evaluate` is the held-out readout path for ASR and TTS
- `phasea_eval` is the common held-out eval leaf
- probes remain available, but they are not the promotion gate in Phase A

## Archive Boundary

Factorized and stronger-validation code paths remain in the repo for later reproducibility, but they are no longer part of the active launch surface or active docs.

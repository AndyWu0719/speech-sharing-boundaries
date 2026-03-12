# Unified ASR/TTS Phase A Platform

This repository is now organized around one mainline objective: establish a minimally usable ASR/TTS comparison platform first, then compare latent-sharing strategies only inside that usable regime.

The active source of truth is [docs/plans/2026-03-12-espnet2-phasea-reset-design.md](/data0/determined/users/andywu/workplace/docs/plans/2026-03-12-espnet2-phasea-reset-design.md).

## Active Mainline

- Phase A models: `asr_only`, `tts_only`, `unified_shared_trunk`
- ASR train/eval: LibriSpeech `train-clean-100` -> `dev-clean`
- TTS train/eval: LibriTTS `train-clean-100` -> speaker-preserving utterance holdout
- Default runtime: GPUs `2,3`
- Config system: Hydra
- Tracking: W&B by default

## Quickstart

Use conda for environment setup:

```bash
conda env create -f environment.yml
conda activate unified-asr-tts
scripts/smoke_test.sh
```

For a single-GPU debug fallback:

```bash
python -m src.train runtime=single_gpu trainer.max_steps=0
```

## Main Entrypoints

```bash
scripts/launch_train.sh task=asr_only
scripts/launch_eval.sh task=tts_only experiment=phasea_eval
scripts/run_phasea_u0_reset.sh
```

`scripts/run_phasea_u0_reset.sh` is the active batch launcher for the first Phase A execution round.

## Repository Layout

```text
configs/              Hydra groups for active and exploratory recipes
docs/                 active mainline docs plus exploratory archives
outputs/              active and archived experiment outputs
scripts/              active launchers
scripts/exploratory/  archived exploratory launchers
src/                  models, tasks, data, metrics, entrypoints
tests/                contract, smoke, evaluation, and unified coverage
```

## Exploratory History

Older proxy-first, factorized-first, and stronger-validation material was moved under explicit exploratory locations:

- [docs/exploratory/README.md](/data0/determined/users/andywu/workplace/docs/exploratory/README.md)
- [scripts/exploratory/](/data0/determined/users/andywu/workplace/scripts/exploratory)
- [outputs/exploratory/README.md](/data0/determined/users/andywu/workplace/outputs/exploratory/README.md)

# Unified ASR/TTS Phase A Platform

This repository is now organized around one mainline objective: establish a usable ASR+TTS unified baseline first, then compare latent-sharing strategies only inside that usable regime.

The active source of truth is [docs/research_plan.md](/data0/determined/users/andywu/workplace/docs/research_plan.md) together with [docs/technical_design.md](/data0/determined/users/andywu/workplace/docs/technical_design.md).

## Active Mainline

- Phase A0 anchor rows: `asr_only`, `tts_only`
- Phase A1 unified U0 row: `unified_shared_trunk`
- Phase B comparison rows after U0 success: `unified_full_share`, `unified_shared_trunk`, `unified_factorized_content_only`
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

Project launchers assume `unified-asr-tts` by default unless `CONDA_ENV_NAME` is explicitly overridden.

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

`scripts/run_phasea_u0_reset.sh` is the active batch launcher for the anchor rows plus the first unified U0 execution round. Structural ablation launchers stay deferred until U0 is already usable on both tasks.

## Repository Layout

```text
configs/              Hydra groups for active and legacy recipes
docs/                 active mainline docs plus legacy archives
outputs/              active and archived experiment outputs
scripts/              active launchers
scripts/legacy/       archived legacy launchers
src/                  models, tasks, data, metrics, entrypoints
tests/                contract, smoke, evaluation, and unified coverage
```

## Legacy History

Older proxy-first, factorized-first, and stronger-validation material was moved under explicit legacy locations:

- [docs/legacy/README.md](/data0/determined/users/andywu/workplace/docs/legacy/README.md)
- [scripts/legacy/](/data0/determined/users/andywu/workplace/scripts/legacy)
- [outputs/legacy/README.md](/data0/determined/users/andywu/workplace/outputs/legacy/README.md)

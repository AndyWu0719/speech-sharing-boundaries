# Unified ASR/TTS Research Platform

This repository studies unified ASR/TTS under a factorized information-sharing hypothesis: shared linguistic/content information versus private or conditionally injected acoustic information.

## Current Mainline

- Active unified baseline: `full_shared_baseline`
- Active single-task controls:
  - `asr_speecht5_warmstart_a1`
  - `tts_speecht5_warmstart_a1`
  - `tts_speecht5_external_control`
- Primary completed full-share result:
  - clean-only training on LibriSpeech/LibriTTS
  - `dev-clean` primary evaluation
  - balanced checkpoint around `step70000`
- Next planned mainline:
  - matched `factorized_baseline`

## Source-Of-Truth Docs

- [research_plan.md](docs/research_plan.md)
- [technical_design.md](docs/technical_design.md)
- [implementation_runbook.md](docs/implementation_runbook.md)
- [ablation_matrix.md](docs/ablation_matrix.md)
- [project_naming.md](docs/project_naming.md)
- [Full-Share Clean100k Summary](docs/reports/2026-03-23-u3-full-share-clean100k-devclean-summary.md)

## Defaults

- Config system: Hydra
- Tracking: W&B by default
- Default runtime: GPUs `2,3`
- ASR data: LibriSpeech
- TTS data: LibriTTS

## Quickstart

Use conda for environment setup:

```bash
conda env create -f environment.yml
conda activate unified-asr-tts
pytest tests/contract/test_entrypoints.py -q
```

Single-GPU dry-run:

```bash
python -m src.train task=full_shared_baseline model=full_shared_baseline runtime=single_gpu trainer.max_steps=0 logging.mode=disabled
```

## Main Entrypoints

```bash
scripts/launch_train.sh task=full_shared_baseline model=full_shared_baseline
scripts/launch_eval.sh task=full_shared_baseline model=full_shared_baseline experiment=phasea_full_shared_baseline_clean100k_eval
scripts/run_probes.sh task=full_shared_baseline model=full_shared_baseline
```

## Repository Layout

```text
configs/   Hydra groups for active baselines and experiments
docs/      research plan, design, runbook, and reports
scripts/   active launchers and data-prep helpers
src/       models, tasks, data, metrics, entrypoints
tests/     contract, baseline, evaluation, and unified coverage
```

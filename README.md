# Unified ASR/TTS Research Platform

This repository studies unified ASR/TTS under a factorized information-sharing hypothesis: shared linguistic/content information versus private or conditionally injected acoustic information.

Current checkpoint:

- ASR anchor is viable enough to keep moving
- external SpeechT5 control validates the current TTS eval stack and shows non-floor free-running intelligibility
- the active engineering milestone is the repaired `tts_only` U3 row
- unified U0 and canonical Phase B comparison remain deferred until repaired `tts_only` clears a usable intelligibility gate

Active source-of-truth docs:

- [research_plan.md](docs/research_plan.md)
- [technical_design.md](docs/technical_design.md)
- [implementation_runbook.md](docs/implementation_runbook.md)
- [ablation_matrix.md](docs/ablation_matrix.md)

Stage summaries retained as historical evidence, not primary source-of-truth:

- [phasea_u0_stage_summary.md](docs/legacy/phasea_u0_stage_summary.md)
- [phasea_u0_tts_failure_analysis.md](docs/legacy/phasea_u0_tts_failure_analysis.md)

## Active Mainline

- Active rows today:
  - `asr_only`
  - `tts_only` anchor `tts_mel`
  - eval-only external control `tts_speecht5_external_control`
  - trainable repaired row `tts_speecht5_faithful_u3`
- Deferred rows:
  - legacy `unified_shared_trunk` U0 resume
  - canonical `300M` Phase B comparison family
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

Hard requirements:

- use conda env `unified-asr-tts` unless you have an explicit reason to override it
- use Hydra config composition for train / evaluate / probe
- use GPUs `2,3` by default for official runs
- use W&B by default; use `logging.mode=disabled` only for debug or recovery evals
- preserve staged checkpoints for any row that is being compared checkpoint-to-checkpoint

For a single-GPU debug fallback:

```bash
python -m src.train runtime=single_gpu trainer.max_steps=0
```

## Main Entrypoints

```bash
scripts/launch_train.sh task=asr_only
scripts/launch_train.sh task=tts_only
scripts/launch_eval.sh task=tts_only experiment=phasea_tts_repair_u3_eval
```

The old `launch_phasea_u0_orchestrator.sh` and `run_phasea_u0_reset.sh` surfaces are retained as historical U0 orchestration helpers. They are no longer the active mainline while the project is gated on repaired `tts_only`.

## Repository Layout

```text
configs/              Hydra groups for active and legacy recipes
docs/                 active mainline docs plus legacy archives
outputs/              local experiment outputs when present
scripts/              active launchers
scripts/legacy/       archived legacy launchers
src/                  models, tasks, data, metrics, entrypoints
tests/                contract, smoke, evaluation, and unified coverage
```

## Legacy History

Older proxy-first, factorized-first, and stronger-validation material was moved under explicit legacy locations:

- [docs/legacy/README.md](docs/legacy/README.md)
- [scripts/legacy/](scripts/legacy)

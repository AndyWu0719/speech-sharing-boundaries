# Unified ASR/TTS Research Platform

This repository studies unified ASR/TTS under a factorized information-sharing hypothesis: shared linguistic/content information versus private or conditionally injected acoustic information.

Current checkpoint:

- ASR anchor is viable enough to keep moving
- `asr_ctc` remains the small/fast ASR regression guard
- `asr_speecht5_warmstart_a1` is scaffolded as the pretrained-compatible ASR anchor for the next unified phase
- external SpeechT5 control validates the current TTS eval stack and shows non-floor free-running intelligibility
- U2 learned teacher-forced reconstruction but still failed free-running with severe over-generation
- U3 scratch SpeechT5-faithful repair is preserved as no-go evidence, not the active mainline
- the active TTS baseline is the warm-start `tts_only` A1-TTS row `tts_speecht5_warmstart_a1`
- TTS eval acceleration stage 1 is implemented for fast staged checkpoint reads while preserving canonical full eval
- unified U0 and canonical Phase B comparison remain deferred until the pretrained-compatible A1-TTS chassis is reused on the unified side

Active source-of-truth docs:

- [research_plan.md](docs/research_plan.md)
- [technical_design.md](docs/technical_design.md)
- [implementation_runbook.md](docs/implementation_runbook.md)
- [ablation_matrix.md](docs/ablation_matrix.md)
- [project_naming.md](docs/project_naming.md)
- [2026-03-18 Phase Summary](docs/reports/2026-03-18-phase-a-tts-mainline-summary.md)

Stage summaries retained as historical evidence, not primary source-of-truth:

- [phasea_u0_stage_summary.md](docs/legacy/phasea_u0_stage_summary.md)
- [phasea_u0_tts_failure_analysis.md](docs/legacy/phasea_u0_tts_failure_analysis.md)

## Active Mainline

- Active rows today:
  - `asr_only` regression guard `asr_ctc`
  - `asr_only` pretrained-compatible anchor prep `asr_speecht5_warmstart_a1`
  - `tts_only` anchor `tts_mel`
  - eval-only external control `tts_speecht5_external_control`
  - warm-start TTS baseline `tts_speecht5_warmstart_a1`
- Preserved TTS evidence rows:
  - `tts_speecht5_repair_u2`
  - `tts_speecht5_faithful_u3`
- Deprecated legacy alias retained for historical TTS evidence:
  - `tts_speecht5_warmstart_u4a` -> `tts_speecht5_warmstart_a1`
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
scripts/launch_eval.sh task=tts_only experiment=phasea_tts_warmstart_a1_eval
```

The old `launch_phasea_u0_orchestrator.sh` and `run_phasea_u0_reset.sh` surfaces are retained as historical U0 orchestration helpers. They are no longer the active mainline while the project is gated on a pretrained-compatible TTS baseline and its follow-on unified reuse.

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

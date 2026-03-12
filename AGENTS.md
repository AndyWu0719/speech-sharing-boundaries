# AGENTS.md

## Project mission
This repository studies unified ASR/TTS under a factorized information-sharing hypothesis:
shared content space, private or conditionally injected acoustic space.

## Core research question
What should be shared in unified speech models for ASR and TTS?

## Research framing
The main novelty is NOT continuous representation alone.
The main novelty is NOT flow matching alone.
The project centers on the information-sharing boundary:
shared linguistic/content information vs task-specific acoustic information.

## Non-goals
- Do not turn this into a generic speech foundation model project.
- Do not expand scope to full-duplex dialogue, VC, or all audio tasks in the first pass.
- Do not optimize for maximum scale before the small-model claim is validated.

## Dataset policy
Use task-appropriate datasets in the first phase:
- ASR: LibriSpeech
- TTS: LibriTTS

Rationale:
- LibriSpeech is the default ASR corpus for this project.
- LibriTTS is the default TTS corpus for this project.
- Do not force all tasks onto LibriTTS in the first phase.
- After the first working system is validated, add controlled experiments on overlapping subsets / cleaner shared data settings if needed.

## Compute policy
- Default training and evaluation should use GPU 2 and GPU 3 only.
- Assume a 2-GPU default workflow unless explicitly overridden.
- Do not assume access to all visible GPUs.
- Surface GPU selection through Hydra config and launcher scripts.
- Keep single-GPU fallback paths available for debugging.

## Required baselines
- ASR-only
- TTS-only
- unified full-share continuous
- unified shared-trunk
- unified factorized-share
- optional GPA-style small discrete baseline
- optional UniVoice-style small one-space continuous baseline

## Architecture policy
- shared content latent z_c
- task-specific acoustic latent z_a
- shared trunk should primarily operate on z_c
- z_a should be injected only where needed for TTS or conditioning

## Configuration policy
- Use Hydra as the project-wide configuration system.
- Do not introduce a parallel argparse-only or ad-hoc config system.
- All training, evaluation, probing, and ablation entrypoints must support Hydra config composition and command-line overrides.
- Keep configs modular and compositional.

## Experiment tracking policy
- Use Weights & Biases (W&B) for experiment tracking by default.
- Log config, metrics, checkpoints, and run metadata to W&B.
- Keep W&B optional through config flags for offline/debug runs, but default project workflows should support W&B cleanly.

## Development policy
- Prefer minimal working implementations.
- Prioritize experiment validity over infrastructure complexity.
- Update docs whenever code changes.
- Keep diffs scoped.
- Add sanity checks for every new milestone.

## Deliverables
- docs/research_plan.md
- docs/technical_design.md
- docs/implementation_runbook.md
- docs/ablation_matrix.md
- runnable Hydra-based training scripts
- evaluation and probe scripts
- W&B-enabled experiment logging
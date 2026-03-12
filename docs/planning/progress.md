# Historical Bootstrap Artifact

This progress log records the earlier bootstrap phase only.

- Keep it for history.
- Do not treat it as the active progress file.
- The active reset progress now lives in the project-root `progress.md`.

# Progress

## 2026-03-10

- Initialized git repository and created feature branch `bootstrap-phase0-round1`.
- Created Phase 0 directory skeleton for docs, configs, src, tests, and scripts.
- Added contract-first tests for configs, batch types, tokenizer behavior, metrics, probes, and dry-run entrypoints.
- Captured the initial failing test run before implementation.
- Implemented the Round 1 scaffold, research docs, Hydra config tree, entrypoints, metrics, probe utilities, and launcher scripts.
- Verified `pytest tests/contract tests/evaluation tests/probes -q` passes with `18 passed`.
- Verified `scripts/smoke_test.sh` passes and executes dry-run train/evaluate/probe entrypoints successfully.
- Added Round 2 Subagent 3 baseline tests for LibriSpeech/LibriTTS loading, ASR/TTS forward shapes, and 2-step smoke training.
- Implemented minimal ASR-only and TTS-only baseline models, datasets, collators, task wrappers, and baseline leaf configs.

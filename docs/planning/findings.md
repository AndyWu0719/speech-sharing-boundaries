# Historical Bootstrap Artifact

This findings log records the earlier bootstrap phase only.

- Keep it for history.
- Do not treat it as the active findings file.
- The active reset findings now live in the project-root `findings.md`.

# Findings

## 2026-03-10

- The workspace started as a greenfield directory with only `PLAN.md` and `AGENTS.md`.
- Host Python is `3.13.5`, but the repository contract targets Python `3.11`.
- Local environment already exposes `hydra`, `omegaconf`, `pytest`, `torch`, and `wandb`.
- The initial red test run failed during import because the scaffold modules did not yet exist.
- Hydra group files must rely on default group packaging; forcing `_group_` packaged them under the wrong top-level key.
- The mel reconstruction metric must count valid scalar mel values, not only valid frames, when applying sequence masks.
- For this round, task configs remain task-only and baseline training composes explicitly with `data=librispeech model=asr_ctc` or `data=libritts model=tts_mel` rather than hiding cross-group defaults inside the task leaf.

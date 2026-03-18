# Current Project Plan

## Stage Status

This file is a short project snapshot. The detailed source-of-truth remains the main docs under `docs/`.

The project has completed the first full Phase A / U0 cycle and is now in the pretrained-compatible TTS-baseline stage.

Current checkpoint:

- ASR anchor is usable enough to keep moving
- external SpeechT5 control validates the current TTS eval stack
- U2 failure mode is understood as teacher-forced learning with free-running over-generation
- U3 scratch repaired `tts_only` is preserved as no-go evidence, not the active launch path
- A1-TTS warm-start `tts_only` is the active TTS baseline
- TTS eval acceleration stage 1 is ready for staged checkpoint monitoring
- canonical `300M` unified comparison remains implemented but deferred

## Source Of Truth

- [README.md](README.md)
- [docs/research_plan.md](docs/research_plan.md)
- [docs/technical_design.md](docs/technical_design.md)
- [docs/implementation_runbook.md](docs/implementation_runbook.md)
- [docs/ablation_matrix.md](docs/ablation_matrix.md)
- [docs/project_naming.md](docs/project_naming.md)
- [docs/reports/2026-03-18-phase-a-tts-mainline-summary.md](docs/reports/2026-03-18-phase-a-tts-mainline-summary.md)
- [docs/legacy/phasea_u0_stage_summary.md](docs/legacy/phasea_u0_stage_summary.md)
- [docs/legacy/phasea_u0_tts_failure_analysis.md](docs/legacy/phasea_u0_tts_failure_analysis.md)

## Active Work

1. Preserve the Phase A/U0 evidence and keep the workspace/source-of-truth clean.
2. Treat external control, U2, and U3 as preserved evidence, not as the active mainline.
3. Use A1-TTS as the active TTS baseline and keep staged/full eval evidence clean and comparable.
4. Reconfirm ASR-only if needed, then resume unified sharing-boundary work on a pretrained-compatible chassis rather than the scratch U3 line.

## Archive Policy

- legacy historical material stays under `docs/legacy/` and `scripts/legacy/`
- evidence-bearing worktrees and outputs are kept unless a later phase summary explicitly supersedes them

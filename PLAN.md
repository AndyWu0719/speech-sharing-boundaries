# Current Project Plan

## Stage Status

The project has completed the first full Phase A / U0 cycle and is now in the repaired-TTS recovery stage.

Current checkpoint:

- ASR anchor is usable enough to keep moving
- external SpeechT5 control validates the current TTS eval stack
- U2 failure mode is understood as free-running over-generation
- U3 repaired `tts_only` is the active launch path
- canonical `300M` unified comparison remains implemented but deferred

## Source Of Truth

- [README.md](README.md)
- [docs/research_plan.md](docs/research_plan.md)
- [docs/technical_design.md](docs/technical_design.md)
- [docs/implementation_runbook.md](docs/implementation_runbook.md)
- [docs/ablation_matrix.md](docs/ablation_matrix.md)
- [docs/legacy/phasea_u0_stage_summary.md](docs/legacy/phasea_u0_stage_summary.md)
- [docs/legacy/phasea_u0_tts_failure_analysis.md](docs/legacy/phasea_u0_tts_failure_analysis.md)

## Active Work

1. Preserve the Phase A/U0 evidence and keep the workspace/source-of-truth clean.
2. Repair the TTS path through the current U3 row:
   - SpeechT5-faithful small model
   - continuous same-speaker conditioning
   - guided attention
   - explicit external control comparison
3. Evaluate U3 staged checkpoints against:
   - external SpeechT5 control
   - U2 repaired rows
4. Resume unified work only after repaired `tts_only` is intelligible enough to support a fair mechanism study.

## Archive Policy

- legacy historical material stays under `docs/legacy/` and `scripts/legacy/`
- current experiment evidence must not be deleted during cleanup

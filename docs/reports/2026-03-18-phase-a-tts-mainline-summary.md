# 2026-03-18 Phase A TTS Mainline Summary

## Summary

Phase A is no longer gated on the scratch-style U3 line. The active TTS baseline is now canonically the warm-start A1-TTS row `tts_speecht5_warmstart_a1`. Historical evidence still uses the deprecated U4a label `tts_speecht5_warmstart_u4a`, but future work should build on the A1-TTS pretrained-compatible chassis rather than continue scratch TTS repair.

## Key Results

### External SpeechT5 Control

- `tts_speecht5_external_control` works on the repository eval stack.
- It validates that the current TTS evaluation surface can register non-floor free-running intelligibility.
- Its role remains eval-only control, not a trainable baseline.

### U2

- U2 showed materially better teacher-forced behavior than the older GRU/interpolate stack.
- Its decisive failure mode was free-running over-generation.
- Conclusion: generation control improved, but the row did not become a usable mainline baseline.

### U3

- U3 moved closer to SpeechT5 on architecture and training semantics.
- The row required multiple contract fixes:
  - SpeechT5 reduction-factor label alignment
  - same-speaker reference eligibility filtering at dataset scan time
  - generate-time positional-cap enforcement
- Even after those fixes, the scratch recipe remained a no-go.
- Conclusion: preserve U3 as failure-mode evidence, but do not continue scratch TTS repair as the mainline.

### A1-TTS (Legacy U4a Label)

- A1-TTS warm-starts from `microsoft/speecht5_tts`.
- It uses official `SpeechT5Processor` text semantics and a freeze-first fine-tune schedule.
- The A1-TTS TTS-only pilot is now validated and strong enough to serve as the active baseline.
- The active next step is not another scratch TTS row; it is reuse of the A1-TTS chassis for later unified work.

### Eval Acceleration Stage 1

- Stage-1 TTS eval acceleration is implemented and ready.
- `experiment.tts_eval_profile=fast` supports staged checkpoint monitoring.
- `experiment.tts_eval_profile=full` remains the canonical full metric surface for final reporting.
- Running summary persistence and substage logging remove the old ambiguity where post-artifact metric finalization looked like a hang.

## Cleanup Decisions

### Kept

- all milestone worktrees under `.worktrees/` that correspond to frozen evidence or validated launch surfaces
- external-control, U2, U3, and A1-TTS/U4a evidence directories in their original worktrees
- legacy U0 summaries under `docs/legacy/`
- U2 and U3 configs/code/docs as historical evidence, not active launch targets

### Archived Or Relabeled

- source-of-truth docs now relabel U2 and U3 as historical evidence rather than the active mainline
- root `PLAN.md` is reduced to a short snapshot and index rather than a stale competing plan

### Deleted

- only local scratch artifact output created inside the implementation worktree during checkpointless A1-TTS eval smoke validation, because the real evidence chain lives in the dedicated pilot and staged-eval worktrees

## Active Surface After Cleanup

- active TTS baseline:
  - `task=tts_only`
  - `model=tts_speecht5_warmstart_a1`
  - `trainer=phasea_tts_warmstart`
  - `experiment=phasea_tts_warmstart_a1`
- active TTS staged eval:
  - `experiment=phasea_tts_warmstart_a1_eval`
  - `experiment.tts_eval_profile=fast` for staged reads
  - `experiment.tts_eval_profile=full` for canonical final reporting
- active TTS eval-stack comparison anchor:
  - `model=tts_speecht5_external_control`

## Next Phase

- keep A1-TTS as the active TTS anchor
- reconfirm ASR-only if needed
- resume unified sharing-boundary experiments on a pretrained-compatible chassis derived from A1-TTS, not from U3

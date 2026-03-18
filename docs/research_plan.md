# Research Plan

## Objective

Phase A establishes usable single-task anchors and a pretrained-compatible TTS baseline before unified comparison resumes. Phase B compares sharing structures only after one unified row clears held-out ASR and TTS readouts in the same recipe family. The canonical Phase B family already exists in code and config, but it is intentionally deferred until the active `tts_only` baseline is credible enough to support a fair unified study on a pretrained-compatible chassis.

Current checkpoint summary:

- ASR anchor passed the first viable platform gate
- `asr_ctc` remains the small/fast ASR regression guard
- `asr_speecht5_warmstart_a1` is now scaffolded as the pretrained-compatible ASR anchor for the next unified phase
- legacy `unified_shared_trunk` is viable on ASR
- external SpeechT5 control validates the TTS eval stack and shows non-floor free-running intelligibility
- U2 showed teacher-forced learning but failed free-running with severe over-generation
- U3 scratch SpeechT5-faithful repair is a no-go and is preserved as historical evidence
- U4a warm-start `tts_only` is now the active TTS baseline
- canonical Phase B comparison is therefore deferred until the U4a-style pretrained-compatible chassis is reused on the unified side

See also:

- [phasea_u0_stage_summary.md](legacy/phasea_u0_stage_summary.md)
- [phasea_u0_tts_failure_analysis.md](legacy/phasea_u0_tts_failure_analysis.md)

## Active Sequence

### Phase A0: Task Anchors

- ASR anchor: LibriSpeech `train-clean-100` -> `dev-clean`
- TTS anchor: LibriTTS `train-clean-100` -> speaker-preserving utterance holdout
- Role: validate data, trainer, checkpoint, and eval paths for each task independently

### Phase A0.25: Pretrained-Compatible ASR Anchor

- regression guard row: `task=asr_only`, `model=asr_ctc`
- pretrained-compatible anchor-prep row: `task=asr_only`, `model=asr_speecht5_warmstart_a1`
- role:
  - keep `asr_ctc` as the small/fast guardrail
  - prepare an official SpeechT5-family ASR anchor so the next unified phase does not inherit a backbone-family mismatch against U4a

### Phase A0.5: TTS Repair Evidence And Pretrained Baseline

- external control row: `task=tts_only`, `model=tts_speecht5_external_control`
- active TTS baseline row: `task=tts_only`, `model=tts_speecht5_warmstart_u4a`
- preserved evidence rows:
  - `task=tts_only`, `model=tts_speecht5_repair_u2`
  - `task=tts_only`, `model=tts_speecht5_faithful_u3`
- role:
  - validate that the eval stack can measure real free-running intelligibility
  - establish a usable pretrained-compatible TTS baseline before resuming unified work
- current read:
  - external control succeeds on the eval stack
  - U2 still fails free-running intelligibility through severe over-generation
  - U3 is a scratch no-go, not the current mainline
  - U4a is the validated active TTS baseline
  - TTS eval acceleration stage 1 is ready for staged checkpoint monitoring

### Phase A1: Unified Resume On A Pretrained-Compatible Chassis

- Unified baseline row: legacy `unified_shared_trunk`
- Goal: reconfirm ASR-only if needed, then resume unified only after the U4a-style TTS baseline is stable enough to support a fair sharing-boundary study
- Runtime: GPUs `2,3`
- Logging: W&B by default

### Phase B: Sharing-Boundary Ablation

- Canonical task/model pairs:
  - `task=unified_full_share`, `model=unified_full_share_300m`
  - `task=unified_shared_trunk`, `model=unified_shared_trunk_300m`
  - `task=unified_factorized_content_only`, `model=unified_factorized_content_only_300m`
- Canonical hypothesis row: `unified_factorized_content_only`
- Legacy exploratory row retained for compatibility only: `unified_factorized`
- Requirement: same data leaves, same trainer schedule, same readout steps, same runtime policy, and closely matched capacity
- Goal: test whether selective content sharing is better than weaker or stronger sharing under the same recipe
- Canonical family: SpeechT5-like continuous encoder-decoder at roughly `300M` parameters, excluding the frozen vocoder

## Active Phase A Gates

### ASR

- greedy non-empty hypothesis rate `>= 0.95`
- beam non-empty hypothesis rate `>= 0.99`
- blank argmax rate `<= 0.80`
- beam WER `<= 0.50`
- beam CER `<= 0.25`
- saved decode samples required

### TTS

- finite-output rate `= 1.00`
- non-silent rate `>= 0.98`
- collapsed-output rate `<= 0.05`
- duration ratio median in `[0.80, 1.25]`
- text-only synthesis required
- saved wav plus spectrogram panel required

### Unified Promotion Gate

- one unified checkpoint family must satisfy the held-out ASR and TTS gates above
- ablations do not begin until one unified row is already usable on both tasks
- ASR-only and TTS-only rows are anchors, not evidence for the unified sharing claim

## Active Phase A Engineering Surface

- `asr_only`
- active pretrained-compatible ASR prep `asr_speecht5_warmstart_a1`
- `tts_only` anchor `tts_mel`
- eval-only external SpeechT5 control
- active warm-start U4a `tts_only`
- preserved evidence rows U2 and U3
- legacy `unified_shared_trunk` retained as a frozen U0 engineering reference, not the current launch target

## Implemented Canonical Comparison Surface

- `unified_full_share` with `unified_full_share_300m`
- `unified_shared_trunk` with `unified_shared_trunk_300m`
- `unified_factorized_content_only` with `unified_factorized_content_only_300m`
- `unified_factorized_content_only` is the current canonical hypothesis row
- legacy small unified rows remain for compatibility, reproducibility, and exploratory reference
- the main mechanism table for the current research question is the canonical family, not the old toy-scale family
- but that table remains blocked until the U4a-style pretrained-compatible TTS baseline is ready to be reused on the unified side

## Deferred Until After The Canonical Three-Row Comparison

- `private_tts_tail_control`
- `grl_scale`
- injection position
- acoustic latent size
- staged/ramped factorized training
- external GPA-style comparison

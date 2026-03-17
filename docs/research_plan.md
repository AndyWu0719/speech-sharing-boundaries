# Research Plan

## Objective

Phase A establishes usable single-task anchors and a repaired TTS path before unified comparison resumes. Phase B compares sharing structures only after one unified row clears held-out ASR and TTS readouts in the same recipe family. The canonical Phase B family already exists in code and config, but it is intentionally deferred until the repaired `tts_only` path is credible enough to support a fair unified study.

Current checkpoint summary:

- ASR anchor passed the first viable platform gate
- legacy `unified_shared_trunk` is viable on ASR
- TTS baseline and unified TTS remain unintelligible under the current objective bundle
- canonical Phase B comparison is therefore deferred until the TTS path is repaired

See also:

- [phasea_u0_stage_summary.md](legacy/phasea_u0_stage_summary.md)
- [phasea_u0_tts_failure_analysis.md](legacy/phasea_u0_tts_failure_analysis.md)

## Active Sequence

### Phase A0: Task Anchors

- ASR anchor: LibriSpeech `train-clean-100` -> `dev-clean`
- TTS anchor: LibriTTS `train-clean-100` -> speaker-preserving utterance holdout
- Role: validate data, trainer, checkpoint, and eval paths for each task independently

### Phase A0.5: TTS Repair And Control

- external control row: `task=tts_only`, `model=tts_speecht5_external_control`
- trainable repair row: `task=tts_only`, `model=tts_speecht5_faithful_u3`
- role:
  - validate that the eval stack can measure real free-running intelligibility
  - repair the TTS path before resuming unified work
- current read:
  - external control succeeds on the eval stack
  - U2 still fails free-running intelligibility
  - U3 is the active repair milestone

### Phase A1: Unified U0 Resume

- Unified baseline row: legacy `unified_shared_trunk`
- Goal: resume unified only after repaired `tts_only` is no longer failing in the same way as U2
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
- `tts_only` anchor `tts_mel`
- eval-only external SpeechT5 control
- trainable repaired U3 `tts_only`
- legacy `unified_shared_trunk` retained as a frozen U0 engineering reference, not the current launch target

## Implemented Canonical Comparison Surface

- `unified_full_share` with `unified_full_share_300m`
- `unified_shared_trunk` with `unified_shared_trunk_300m`
- `unified_factorized_content_only` with `unified_factorized_content_only_300m`
- `unified_factorized_content_only` is the current canonical hypothesis row
- legacy small unified rows remain for compatibility, reproducibility, and exploratory reference
- the main mechanism table for the current research question is the canonical family, not the old toy-scale family
- but that table remains blocked until repaired `tts_only` is demonstrably usable

## Deferred Until After The Canonical Three-Row Comparison

- `private_tts_tail_control`
- `grl_scale`
- injection position
- acoustic latent size
- staged/ramped factorized training
- external GPA-style comparison

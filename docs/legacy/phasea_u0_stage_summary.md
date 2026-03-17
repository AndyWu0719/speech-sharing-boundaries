# Phase A U0 Stage Summary

## Snapshot

This document summarizes the first full Phase A / U0 cycle after the repository reset onto LibriSpeech + LibriTTS anchors and the legacy `unified_shared_trunk` engineering baseline.

Scope covered here:

- official anchor runs
- official `unified_shared_trunk` staged run at `40k / 80k / 120k`
- exploratory `unified_shared_trunk` continuation to `120k`
- fast TTS comparison reruns from the frozen eval handoff snapshots

Important evaluation caveat:

- the fast TTS comparison surface uses a deterministic bounded subset rather than the full held-out eval stream
- it is appropriate for checkpoint trend comparison, not as a replacement for the full held-out eval surface

Current decision:

- ASR is viable enough to keep the platform moving.
- TTS is still not intelligible enough to justify Phase B mechanism claims.
- Canonical `300M` Phase B comparison is therefore deferred until the TTS baseline is repaired.

## What Completed

Engineering milestones completed in this stage:

- Hydra-based train / evaluate / probe surface for anchors and unified rows
- official Phase A orchestrator with staged unified checkpoints at `40k`, `80k`, and `120k`
- canonical `300M` comparison family implemented and smoke-protected in code
- W&B eval/probe hardening so late logging failures do not invalidate local outputs
- expanded TTS eval bundle:
  - `tts_mel_l1`
  - `tts_mel_ssim`
  - `tts_asr_wer`
  - `tts_asr_cer`
  - `tts_waveform_pesq`
  - `tts_stoi`
  - `tts_estoi`
  - `tts_mcd`
- fast TTS-only unified comparison eval for staged checkpoint comparison

## Official Anchor Results

### ASR Anchor

Official checkpoint:

- `asr_only_step80000.pt`

Held-out ASR readout:

- beam WER: `0.4093`
- beam CER: `0.1403`
- greedy WER: `0.4157`
- greedy CER: `0.1424`
- blank argmax rate: `0.7907`
- decode samples saved

Interpretation:

- the ASR anchor is usable enough to support further unified work
- the current Phase A stack is not blocked on ASR

### TTS Anchor

Official checkpoint:

- `tts_only_step100000.pt`

Legacy full eval:

- `tts_mel_l1 = 3.0855`
- finite output rate `= 1.0`
- non-silent rate `= 1.0`
- collapsed output rate `= 0.0`

Fast TTS comparison eval:

- `tts_mel_l1 = 3.1732`
- `tts_mel_ssim = 0.1249`
- `tts_asr_wer = 0.9982`
- `tts_asr_cer = 0.9971`
- `tts_waveform_pesq = 1.1203`
- `tts_stoi = 0.4268`
- `tts_estoi = 0.0039`

Interpretation:

- the anchor does not collapse numerically
- but it does not produce intelligible synthesized speech under the current objective bundle
- the TTS problem is therefore upstream of any unified-sharing comparison

## Unified Shared-Trunk Results

### Official Unified ASR

Official `120k` readout:

- ASR beam WER: `0.4187`
- ASR beam CER: `0.1450`
- ASR greedy WER: `0.4238`
- ASR greedy CER: `0.1473`

Interpretation:

- the unified row remains viable on ASR
- ASR is not the reason Phase B is currently blocked

### Official Unified TTS

Fast TTS comparison readouts:

| Step | Mel L1 | Mel SSIM | TTS-ASR WER | TTS-ASR CER | PESQ | STOI | ESTOI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `40k` | `3.1306` | `0.1163` | `1.0000` | `1.0000` | `1.1511` | `0.4419` | `0.0181` |
| `80k` | `3.0869` | `0.1262` | `1.0000` | `0.9985` | `1.3186` | `0.4341` | `0.0269` |
| `120k` | `3.0874` | `0.1254` | `1.0000` | `0.9965` | `1.0841` | `0.4324` | `0.0224` |

Interpretation:

- TTS stays numerically stable but not intelligible
- more unified steps do not rescue TTS intelligibility in the current recipe
- the TTS bottleneck is therefore not explained by "the run just needs a bit more training"

### Exploratory Unified

Exploratory `120k` fast TTS comparison readout:

- `tts_mel_l1 = 3.0811`
- `tts_mel_ssim = 0.1261`
- `tts_asr_wer = 1.0000`
- `tts_asr_cer = 0.9960`
- `tts_waveform_pesq = 1.1634`
- `tts_stoi = 0.4406`
- `tts_estoi = 0.0258`

Important caveat:

- exploratory `40k` and `80k` checkpoints were overwritten because the exploratory continuation only preserved `unified_shared_trunk_latest.pt`
- old artifact directories still exist, but they do not contain the new metric bundle
- those two early exploratory rows are therefore historical diagnostics only, not rerunnable comparison points

## Stage Decision

This stage answers the main Phase A question clearly enough:

- the legacy `unified_shared_trunk` platform is trainable
- ASR is viable both as an anchor and inside the unified row
- TTS is currently the blocking path
- TTS failure is not unique to unified sharing because `tts_only` is also unintelligible

Therefore:

- do not use the current TTS results to argue for or against `full_share` vs `shared_trunk` vs `factorized_content_only`
- do not start the canonical `300M` mechanism table yet
- treat TTS repair as the next promotion gate

## Immediate Next Steps

1. Preserve the current Phase A outputs as evidence; do not overwrite the official readout checkpoints.
2. Keep staged unified checkpoint copies for every future exploratory continuation; do not rely on `latest.pt` alone.
3. Repair the TTS path before reopening mechanism comparison:
   - better TTS architecture
   - better waveform generation path than Griffin-Lim-only evaluation
   - clearer multi-speaker conditioning strategy
4. Once `tts_only` becomes intelligible under the current objective bundle, rerun the same unified TTS comparison and only then decide whether Phase B can start.

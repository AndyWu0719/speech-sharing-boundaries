# 2026-03-21 U3 Free-Running Success Gap Audit

## Goal

Identify the smallest remaining gap between the current fully aligned `U3` row and a SpeechT5-style full-share setup that can succeed in free-running TTS, then encode that gap into explicit config and training surfaces.

## Evidence Collected

### What already works

- `U3 full-aligned` learns ASR strongly by `step2000`.
- `teacher-forced TTS` is healthy by `step500` and remains healthy through `step2000`.
- cached external speaker embeddings are wired and exercised in the real runtime.

### What still fails

- `free-running TTS` remains at or near the floor through `step2000`.
- earlier route diagnostics showed:
  - `teacher_forced_reconstruction` works
  - `free_running_oracle_duration` still fails
  - `free_running_predicted_duration` also fails

This means the remaining failure is not just stop-token or duration drift.

## Success-condition differences vs a working SpeechT5 TTS path

### 1. The unified row still uses the wrong fine-tuning recipe

The current full-aligned `U3` recipe starts with:

- `freeze_backbone=false`
- `training_modalities=joint`
- alternating ASR/TTS updates from `step0`

That is not how the successful local SpeechT5 TTS baseline is stabilized. The working TTS baseline starts with:

- `freeze_backbone=true`
- a narrow TTS-only trainable surface
- later expansion of the trainable set

### 2. Removing discrete speaker projection changed the correct adaptation surface

The old warm-start TTS baseline could adapt speaker conditioning via:

- `speaker_embedding`
- `speaker_embedding_projection`
- `speech_decoder_postnet`

But `U3` intentionally removed the discrete speaker lookup/projection path in favor of continuous external embeddings. That means the first trainable adaptation point has moved.

For HF SpeechT5, speaker embeddings enter through the speech decoder prenet:

- `tts_model.speecht5.decoder.prenet`
- especially its `speaker_embeds_layer`

Therefore, a U3 TTS-only calibration phase that still trains only `speech_decoder_postnet` is underpowered and misaligned with the new conditioning path.

## Root-cause hypothesis

The current full-share failure is primarily a recipe mismatch:

- the model is already aligned enough to learn content and teacher-forced synthesis
- but it is not given a SpeechT5-style TTS calibration phase that adapts the speech decoder prenet to the external speaker-embedding surface before joint full-share optimization

## Minimal change to test next

Introduce an explicit U3 TTS calibration surface with:

- `training_modalities=tts`
- `freeze_backbone=true`
- trainable modules:
  - `tts_model.speecht5.decoder.prenet`
  - `tts_model.speech_decoder_postnet`
- a dedicated trainer matching the successful TTS warm-start family more closely

After that calibration checkpoint exists, resume into the existing joint full-alignment row.

## Why this is the smallest meaningful fix

- It does not change the full-share architecture.
- It does not revert continuous external speaker conditioning.
- It changes only the missing success condition most strongly suggested by the evidence:
  a proper TTS route calibration stage before joint training.

## Calibration result and next gap

The first-stage calibration was worth keeping, but it was not sufficient for free-running success.

Observed trajectory on the calibration checkpoints:

- `step250`
  - `teacher_forced_tts_asr_wer = 0.5686`
  - `free_running_tts_asr_wer = 1.0`
  - `tts_duration_ratio_median = 2.0290`
- `step500`
  - `teacher_forced_tts_asr_wer = 0.3922`
  - `free_running_tts_asr_wer = 1.0`
  - `tts_duration_ratio_median = 1.8210`
- `step1000`
  - `teacher_forced_tts_asr_wer = 0.4020`
  - `free_running_tts_asr_wer = 1.0`
  - `tts_duration_ratio_median = 1.5594`
- `step2000`
  - `teacher_forced_tts_asr_wer = 0.3137`
  - `free_running_tts_asr_wer = 1.0`
  - `tts_duration_ratio_median = 1.4844`

Interpretation:

- the calibration stage clearly improves the TTS route
- teacher-forced quality improves materially
- free-running duration drift is greatly reduced
- but free-running intelligibility is still at the floor

This narrows the next gap further:

- stage 1 calibration fixed conditioning adaptation and coarse length behavior
- the remaining gap now looks like missing decoder-side continuation, not missing conditioning alone

## Minimal next change

Introduce a second U3 TTS-only continuation stage with:

- `freeze_backbone=true`
- trainable modules:
  - `shared_wrapped_decoder`
  - `tts_model.speecht5.decoder.prenet`
  - `tts_model.speech_decoder_postnet`
- future unfreeze modules:
  - `shared_wrapped_encoder`
  - `tts_model.speecht5.encoder.prenet`
- a lower continuation learning rate closer to the successful TTS warm-start baseline

This keeps the encoder frozen while letting the autoregressive decoder stack adapt to the calibrated continuous speaker-conditioning surface.

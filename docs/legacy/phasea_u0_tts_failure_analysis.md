# Phase A U0 TTS Failure Analysis

## Bottom Line

Current evidence does **not** support the claim that unified sharing is the root cause of the TTS failure.

What the current results show instead:

- `tts_only` is already unintelligible under the new TTS objective bundle
- `unified_shared_trunk` is not materially worse than `tts_only` on TTS intelligibility
- ASR is trainable and keeps improving
- TTS remains stable but unintelligible across `40k / 80k / 120k`

So the blocking issue is the **current TTS stack itself**, not the current sharing boundary.

## What The Numbers Mean

The decisive signals are:

- `tts_asr_wer` and `tts_asr_cer` are almost `1.0`
- `tts_stoi` is around `0.43`
- `tts_estoi` is near `0.0`
- `tts_waveform_pesq` is around `1.1`

One caution:

- the current `tts_mcd` implementation is useful as an internal consistency signal, but its absolute scale is not yet trustworthy enough for direct literature comparison because it is being computed on Griffin-Lim reconstructed waveforms with the current repo-specific MFCC/DTW path

These are failure-range numbers for intelligibility.

At the same time:

- `tts_finite_output_rate = 1.0`
- `tts_non_silent_rate = 1.0`
- `tts_collapsed_output_rate = 0.0`
- `tts_mel_l1` is stable around `3.04 - 3.17`

So the model is not numerically collapsed. It is producing stable outputs that are still not good enough to be understood.

## Ranked Root Causes

### 1. The current TTS architecture is too weak

The active Phase A TTS stack is a very small GRU-based model:

- text encoder: GRU
- duration prediction from pooled text states
- frame expansion by linear interpolation
- direct linear projection to mel
- simple additive speaker/reference conditioning

See:

- `src/models/baselines/tts_mel.py`
- `src/models/unified/shared_trunk.py`

What it does **not** have:

- a Transformer decoder
- decoder prenet / postnet
- stop-token or EOS-style speech stopping mechanism
- attention alignment machinery
- explicit acoustic refinement stack
- neural vocoder in the evaluation path

This is a useful engineering baseline, but it is not a strong modern multi-speaker TTS architecture.

### 2. The waveform path is weak by design

All current waveform-side metrics are computed on Griffin-Lim reconstructions from predicted log-mels.

That means:

- the "electronic noise" you heard is partly expected
- PESQ / STOI / ESTOI are penalized by both the mel prediction quality **and** the weak waveform inversion path

This does **not** fully excuse the failure, because `tts_asr_wer/cerr` are also bad. But it does mean the waveform path is amplifying the problem.

### 3. Multi-speaker conditioning is simplistic

Current conditioning is mostly:

- learned speaker ID embedding
- mean reference mel projection
- mean reference audio projection

This is far weaker than the speaker-conditioning recipe used in stronger modern TTS systems. It likely limits how well speaker identity and acoustics are separated from text content.

### 4. More steps alone are unlikely to solve it

Unified TTS from `40k -> 80k -> 120k` barely changes in the metrics that matter:

- `tts_asr_wer` remains effectively `1.0`
- `tts_stoi` stays around `0.43`
- `tts_estoi` stays very low

So training longer may help slightly, but it is unlikely to convert the current stack into an intelligible TTS system by itself.

### 5. Data scale is probably a secondary factor, not the main one

Current Phase A TTS uses `LibriTTS train-clean-100`, which is a moderate but not large multi-speaker subset.

That matters. But the stronger signal is this:

- even the single-task TTS anchor does not become intelligible

If the main problem were only unified sharing, `tts_only` should have looked much better than the unified row. It does not.

## Why SpeechT5 Is A Useful Comparison

The project's canonical Phase B family is intentionally SpeechT5-like, but the current Phase A U0 stack is **not** yet that family.

Official SpeechT5 TTS references show a much stronger setup:

- shared encoder-decoder with modality-specific pre/post-nets  
  Source: SpeechT5 model card and paper  
  https://huggingface.co/microsoft/speecht5_tts  
  https://arxiv.org/abs/2110.07205
- LibriTTS fine-tuning for TTS  
  Source: SpeechT5 TTS model card  
  https://huggingface.co/microsoft/speecht5_tts
- x-vector style speaker embeddings and HiFi-GAN waveform generation in inference examples  
  Source: SpeechT5 TTS model card  
  https://huggingface.co/microsoft/speecht5_tts/blob/main/README.md
- model config around:
  - hidden size `768`
  - encoder layers `12`
  - decoder layers `6`
  - attention heads `12`
  - speaker embedding dim `512`
  - decoder prenet and postnet
  - guided attention loss
  - reduction factor `2`  
  Source: official config  
  https://huggingface.co/microsoft/speecht5_tts/blob/main/config.json

Compared with that, the current Phase A TTS baseline is much weaker in every TTS-critical dimension:

- much simpler sequence modeling
- much simpler acoustic decoder
- much weaker speaker conditioning
- no neural vocoder
- no speech decoder postnet/prenet
- no large-scale pretraining

## What This Means For The Canonical Backbone Question

The current TTS failure should **not** be interpreted as evidence against a SpeechT5-like backbone.

The opposite is more defensible:

- current results suggest the present GRU/interpolate TTS stack is too weak
- a stronger SpeechT5-like encoder-decoder with a real speech decoder and frozen vocoder is the right next controlled family to test

So the current failure is more consistent with:

- **architecture insufficiency**
- **weak waveform generation path**
- **weak speaker/acoustic conditioning**

than with:

- an inherent limit of shared content modeling itself

## Recommended Fix Order

1. Replace the current TTS baseline path with a more credible SpeechT5-like or similarly strong TTS decoder path.
2. Use a frozen neural vocoder for evaluation instead of relying on Griffin-Lim as the only waveform path.
3. Upgrade speaker conditioning toward x-vector or similarly stronger speaker embeddings.
4. Keep the current objective TTS bundle and rerun:
   - `tts_only`
   - `unified_shared_trunk`
5. Only after `tts_only` becomes intelligible should Phase B mechanism comparison reopen.

## Decision

Current blocker classification:

- **primary blocker:** architecture / waveform path / conditioning
- **secondary blocker:** data scale and recipe strength
- **not yet supported as primary blocker:** sharing-boundary choice

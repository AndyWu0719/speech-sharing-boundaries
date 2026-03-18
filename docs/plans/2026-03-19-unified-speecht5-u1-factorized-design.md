# 2026-03-19 Unified SpeechT5 U1 Factorized Design

## Why unified single-task routes must align with anchors

The next unified phase needs comparisons that isolate the sharing boundary, not confounds from unrelated backbone or preprocessing drift. The repository now has validated single-task anchors:

- A1-TTS: `tts_speecht5_warmstart_a1`
- A1-ASR: `asr_speecht5_warmstart_a1`

If the unified model uses a different tokenizer, different pretrained family, or different route-level loss/generation semantics, then any joint-vs-single-task conclusion becomes ambiguous. The unified single-task routes do not need to numerically equal the anchors after joint training, but they do need to be structurally comparable enough that later differences can be attributed to sharing choices rather than recipe mismatch.

## Anchor-parity constraints

### ASR side

The unified ASR route must stay aligned with A1-ASR:

- official SpeechT5 speech-to-text checkpoint family
- official `SpeechT5Processor` waveform and text-target semantics
- native seq2seq loss
- native `generate()` decode path
- raw-text availability through the existing ASR collator / task flow

### TTS side

The unified TTS route must stay aligned with A1-TTS:

- official SpeechT5 text-to-speech checkpoint family
- official `SpeechT5Processor` text semantics
- native SpeechT5 TTS loss and generate path
- same speaker-embedding conditioning strategy as the anchor-compatible warm-start row
- same LibriTTS holdout/eval data contract as the active TTS anchor

## U1 family choice

The first canonical unified family row should be factorized rather than full-share because the project hypothesis is about a shared content boundary with task-private acoustic/output handling. The first minimal canonical row is:

- `task=unified_speecht5_u1_factorized`
- `model=unified_speecht5_u1_factorized`

Reserved follow-ons:

- `unified_speecht5_u1_full_share`
- `unified_speecht5_u1_shared_trunk`

Those should stay out of this batch unless the same scaffolding makes them nearly free.

## What is shared vs private in U1

The lowest-risk way to preserve anchor parity is to keep both pretrained route models intact and introduce sharing only at the encoder-output boundary.

Shared:

- one small residual `shared_content_trunk`
- applied to the encoder outputs of both SpeechT5 routes

Private ASR path:

- SpeechT5 ASR decoder and seq2seq output path
- ASR route loss and generation

Private TTS path:

- SpeechT5 TTS decoder / postnet path
- speaker embedding table and projection
- TTS route loss and generation

This yields a real shared content block while keeping each route’s processor, decoder, and task semantics anchor-compatible.

## Training / eval mode surfaces

Unified execution needs explicit mode control:

- `experiment.training_modalities=joint|asr|tts`
- `experiment.eval_modalities=all|asr|tts`

Required behavior:

- `joint`: normal multitask schedule
- `asr`: only the ASR route trains, no TTS loader/schedule requirement
- `tts`: only the TTS route trains, no ASR loader/schedule requirement

## Out of scope for this batch

- long unified training
- unified recipe sweeps
- U1 full-share / shared-trunk implementations
- generic platform rewrite
- large eval-acceleration work for unified

## First bounded parity validation

This batch should prove:

- the canonical U1 config composes
- the unified row instantiates from offline cached SpeechT5 checkpoints
- `training_modalities=asr` and `training_modalities=tts` each run clean bounded dry-runs
- tiny one-step smokes succeed for the ASR-only and TTS-only routes
- the route losses are native SpeechT5 route losses, not legacy unified CTC/mel surrogates

If those pass, U1 is ready for bounded parity pilot prep before any real unified training.

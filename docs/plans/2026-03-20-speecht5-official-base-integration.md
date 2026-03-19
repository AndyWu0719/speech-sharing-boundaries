# 2026-03-20 SpeechT5 Official-Base Integration

## Why this batch exists

`unified_speecht5_u_full` is a valid SpeechT5-style full-share baseline, but the current `task_checkpoint_fallback` initialization is quality-invalid for the paper baseline. The next step is not more fallback training. The next step is to make the official SpeechT5 base checkpoint usable as the shared backbone initialization source.

## What the official checkpoint actually is

The official source exposed by the Microsoft SpeechT5 repository is:

- repo id: `ajyy/SpeechT5`
- file: `speecht5_base.pt`

This file is not a Transformers-ready Hugging Face model package. It is a raw training checkpoint with top-level keys:

- `args`
- `cfg`
- `model`
- `criterion`
- `optimizer_history`
- `task_state`
- `extra_state`
- `last_optimizer_state`

Inside `model`, the key layout is original-checkpoint style, not Transformers style. The relevant prefixes are:

- shared/backbone-style:
  - `encoder.*`
  - `decoder.*`
- modality-specific:
  - `speech_encoder_prenet.*`
  - `text_encoder_prenet.*`
  - `speech_decoder_prenet.*`
  - `speech_decoder_postnet.*`
  - `text_decoder_prenet.*`
  - `text_decoder_postnet.*`

## Exact mismatch vs the local Transformers runtime

The current runtime can load `microsoft/speecht5_asr` and `microsoft/speecht5_tts`, but it cannot directly load `ajyy/SpeechT5` because:

- there is no `pytorch_model.bin` / `model.safetensors`
- the environment has no `fairseq`
- the installed `transformers` package has no SpeechT5 original-checkpoint conversion helper

At the shared-backbone boundary, 351 raw checkpoint keys map cleanly into the local HF `wrapped_encoder` / `wrapped_decoder` modules:

- encoder: 195 mapped keys
- decoder: 156 mapped keys

Residual raw checkpoint keys do not have direct targets in the local HF module surface:

- encoder-only extras:
  - `encoder.proj.*`
  - `encoder.layers.*.norm_k.*`
- decoder-only extras:
  - `decoder.pos_emb.pe_k.weight`
  - `decoder.layers.*.norm_k.*`
- non-backbone modality-specific edges:
  - `speech_encoder_prenet.*`
  - `text_encoder_prenet.*`
  - `speech_decoder_prenet.*`
  - `speech_decoder_postnet.*`
  - `text_decoder_prenet.*`
  - `text_decoder_postnet.*`

So the correct integration is not “direct raw `from_pretrained()`”. The correct integration is an explicit key-translation bridge.

## Chosen integration path

This batch introduces an explicit conversion path:

1. Resolve or download `ajyy/SpeechT5:speecht5_base.pt`
2. Convert the raw checkpoint into a local HF-aligned shared-backbone artifact
3. Initialize `unified_speecht5_u_full` from that converted artifact when explicitly requested

Artifact format:

- `shared_wrapped_encoder.pt`
- `shared_wrapped_decoder.pt`
- `metadata.json`

Canonical repo-local artifact path:

- `artifacts/speecht5_official_base/ajyy--SpeechT5__speecht5_base__hf_shared_backbone`

The converted artifact is **HF-key aligned for the shared backbone only**. It is not a full standalone Hugging Face `from_pretrained()` model directory.

## What initializes from the official base

Official-base initialized in `U_full`:

- shared encoder core: `encoder.wrapped_encoder`
- shared decoder core: `decoder.wrapped_decoder`

Still task-private in `U_full`:

- ASR speech prenet
- ASR text decoder prenet/postnet
- TTS text prenet
- TTS speech decoder prenet/postnet
- TTS speaker embedding / projection

## Residual difference vs a perfect official SpeechT5 reproduction

This is still not a byte-identical reproduction of the original SpeechT5 runtime because the local Transformers module surface does not expose direct slots for:

- `encoder.proj.*`
- `decoder.pos_emb.pe_k.weight`
- `*.norm_k.*`

Those weights are recorded as unmapped in the converted artifact metadata. The resulting baseline is therefore:

- official-base initialized at the shared backbone boundary
- not a full raw-checkpoint replay of the original Microsoft/fairseq runtime

## Why this is still the right next baseline

For the paper framing, the critical improvement is that the full-share unified row now initializes its genuinely shared encoder/decoder core from the official SpeechT5 base source, instead of borrowing the shared backbone from task checkpoints. That gives a much cleaner unified baseline before comparing factorized sharing against full sharing.

Canonical config choice for this repository:

- keep `model=unified_speecht5_u_full` as the explicit fallback comparison surface
- use `model=unified_speecht5_u_full_official_base` as the canonical mainline full-share baseline surface

## First bounded validation target

The first bounded validation should prove:

- the converter runs on `speecht5_base.pt`
- the converted artifact loads into `unified_speecht5_u_full`
- `shared_encoder_is_shared` and `shared_decoder_is_shared` remain true
- ASR-route and TTS-route dry-runs both compose and initialize under the official-base path

# 2026-03-20 Unified SpeechT5 U3 Full-Share Design

## Why the current official-base `U_full` is still hybrid

The current `unified_speecht5_u_full` official-base row only initializes the shared `wrapped_encoder` and `wrapped_decoder` from the converted official SpeechT5 base checkpoint. The route edge modules still come from task-finetuned checkpoints:

- ASR route edge modules from `microsoft/speecht5_asr`
- TTS route edge modules from `microsoft/speecht5_tts`

That makes the row operationally valid but initialization-hybrid. It is not yet a faithful SpeechT5-style full-share baseline, because the task-private prenet/postnet modules are not coming from the same official base source as the shared backbone.

## What “faithful full-share” means in this repo

`unified_speecht5_u3_full_share` keeps one shared SpeechT5 encoder stack and one shared SpeechT5 decoder stack inside a single unified model, but it also initializes every alignable official-base module from the converted `speecht5_base.pt` artifact:

- shared encoder core
- shared decoder core
- ASR speech encoder prenet
- ASR text decoder prenet
- ASR text decoder postnet
- TTS text encoder prenet
- TTS speech decoder prenet
- TTS speech decoder postnet

The row still uses task-appropriate processors and native task loss / generate semantics, but it no longer leaves those edge modules task-checkpoint initialized when an official-base equivalent exists.

## Alignable official-base modules

The converted official base artifact now materializes the following HF-aligned components:

- `shared_wrapped_encoder`
- `shared_wrapped_decoder`
- `speech_encoder_prenet`
- `text_encoder_prenet`
- `text_decoder_prenet`
- `text_decoder_postnet`
- `speech_decoder_prenet`
- `speech_decoder_postnet`

The new row uses all of them.

## Residual non-official modules

The faithful row still keeps a small residual non-official path where the current runtime has no directly usable official-base equivalent:

- `tts_speaker_embedding`
- `tts_speaker_embedding_projection`

These remain newly initialized because the repo uses an explicit speaker-id lookup/projection surface for conditioning. The official base provides the TTS decoder-side speaker mixing layer, and that layer is now initialized from official base through `speech_decoder_prenet.speaker_embeds_layer`.

## Why `U3` is a fairer full-share baseline

`U3` is fairer than the current hybrid `U_full` because initialization provenance is clearer:

- alignable shared modules: official base
- alignable task-private modules: official base
- residual repo-specific modules only: newly initialized

This keeps the full-share baseline closer to the official SpeechT5 recipe before factorized-sharing comparisons.

## Residual differences vs perfect official fairseq runtime reproduction

This row is still not a byte-identical fairseq runtime replay.

Residual differences:

- conversion occurs into local HF-aligned module state dicts
- a small set of raw official keys remains unmapped (`norm_k`, `encoder.proj`, positional helper buffers)
- the repo still uses HF task wrappers as route containers
- the explicit speaker-id lookup/projection remains repo-specific

## First bounded validation target

The first bounded validation should prove:

1. the canonical converted official-base artifact now contains all alignable modules needed by the faithful row
2. `UnifiedTask(...).build_model()` for `unified_speecht5_u3_full_share` overwrites alignable ASR/TTS route modules from that artifact
3. ASR-route and TTS-route dry-runs complete through the standard train entrypoint
4. at least one tiny route train-step smoke completes without falling back to hybrid task-checkpoint edge initialization

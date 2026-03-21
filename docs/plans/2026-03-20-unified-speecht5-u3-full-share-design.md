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

## Why the first faithful U3 still failed in free-running TTS

The first U3 implementation was more faithful than hybrid `U_full` on backbone and route-edge initialization, but it still retained one important repo-specific TTS interface: discrete `speaker_id -> embedding -> projection` conditioning.

That diverged from the SpeechT5-style TTS control path used elsewhere in the repo and from the intended reference-audio conditioning story:

- teacher-forced TTS improved
- ASR improved strongly
- free-running TTS remained floor-level
- oracle-duration free-running remained floor-level too

That pattern suggests the failure was not just duration prediction drift. The conditioning interface itself was still mismatched from the more SpeechT5-faithful reference-audio path.

## Updated faithful U3 conditioning decision

`U3` now uses SpeechT5-style continuous speaker conditioning for the unified TTS route:

- the unified TTS path consumes `ref_audio` / `ref_audio_lens`
- speaker embeddings are computed through the existing continuous speaker embedding backend surface
- the default backend is `wavlm_base_plus_sv`
- the old discrete `tts_speaker_embedding` and `tts_speaker_embedding_projection` path is removed from U3

To support this cleanly, the canonical U3-aligned unified data leaf now uses:

- `tts.reference_mode=same_speaker_audio`
- `tts.reference_splits=[train-clean-100]`

This keeps U3 closer to the existing faithful SpeechT5 TTS control path already validated elsewhere in the repo.

## Residual non-official modules

The faithful row no longer keeps a repo-specific discrete speaker-id lookup/projection module in the live U3 model.

Residual non-official/runtime differences now mainly come from:

- continuous speaker embeddings being produced by the repo backend (`wavlm_base_plus_sv`) rather than a byte-identical fairseq-side SpeechT5 speaker pipeline
- HF wrapper/container differences around route execution
- a small set of raw official keys that remain intentionally unmapped (`norm_k`, `encoder.proj`, positional helper buffers)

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
- the continuous speaker embedding backend is reused from the repo faithful TTS stack rather than reproduced from official fairseq runtime internals

## First bounded validation target

The first bounded validation should prove:

1. the canonical converted official-base artifact now contains all alignable modules needed by the faithful row
2. `UnifiedTask(...).build_model()` for `unified_speecht5_u3_full_share` overwrites alignable ASR/TTS route modules from that artifact
3. the U3 unified TTS route now requires `ref_audio` and uses continuous speaker conditioning rather than `speaker_id` lookup
4. ASR-route and TTS-route dry-runs complete through the standard train entrypoint
5. at least one tiny route train-step smoke completes without falling back to hybrid task-checkpoint edge initialization

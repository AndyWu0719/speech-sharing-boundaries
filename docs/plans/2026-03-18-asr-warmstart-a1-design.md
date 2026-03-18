# 2026-03-18 ASR Warm-Start A1 Design

## Context

The repository now has a strong pretrained-compatible TTS anchor in U4a, but its ASR anchor is still the small `asr_ctc` baseline. That is acceptable for fast regression checks and debugging, but it is not the right anchor family for the next unified phase.

For the next phase, the project needs:

- a trainable ASR anchor in the same public SpeechT5 family as U4a
- implemented inside the current Hydra / task / evaluate framework
- conservative enough to validate with a bounded pilot before any longer ASR or unified work

## Why `asr_ctc` Is Not Enough

`asr_ctc` should stay in the repository because it is:

- small
- fast
- easy to debug
- useful as a regression guard

But it is still a different backbone family from U4a. If the next unified phase keeps `asr_ctc` as the main ASR anchor while TTS moves to warm-start SpeechT5, later sharing-boundary results are harder to interpret because the single-task anchors no longer live on comparable pretrained priors.

## Why A SpeechT5-Compatible ASR Anchor Is Needed

“SpeechT5-compatible” on the ASR side means:

- warm-start from the official public SpeechT5 ASR checkpoint `microsoft/speecht5_asr`
- use `SpeechT5Processor.from_pretrained("microsoft/speecht5_asr")` for audio feature extraction and text-target tokenization
- keep the row inside the repo’s `task=asr_only` train/evaluate entrypoints
- keep Hydra composition and the current checkpoint/eval/reporting flow

This row does not replace `asr_ctc`. It becomes the main pretrained-compatible ASR anchor for the next unified phase, while `asr_ctc` remains the small/fast guardrail.

## Chosen A1 Row

- task: `asr_only`
- model: `asr_speecht5_warmstart_a1`
- trainer: `phasea_asr_warmstart`
- train experiment: `phasea_asr_warmstart_a1`
- eval experiment: `phasea_asr_warmstart_a1_eval`

Official checkpoint and processor choice:

- pretrained model: `microsoft/speecht5_asr`
- processor: `microsoft/speecht5_asr`
- local cache root: Hugging Face cache under `~/.cache/huggingface/hub/models--microsoft--speecht5_asr`

## Model / Init / Processor Strategy

The A1 row uses the official Hugging Face `SpeechT5ForSpeechToText` wrapper directly rather than re-creating the architecture from scratch.

The repo wrapper is responsible for:

- explicit `pretrained_model_name_or_path`
- explicit `processor_name_or_path`
- explicit `local_files_only`
- explicit `cache_dir`
- freeze policy
- raw-waveform batching into `SpeechT5Processor(audio=..., sampling_rate=16000, ...)`
- raw-text target batching into `SpeechT5Processor(text_target=..., ...)`
- padding-mask to `-100` conversion for batched text labels

This keeps the row aligned with official SpeechT5 semantics while still fitting the repo task surface.

## How A1 Differs From `asr_ctc`

`asr_ctc`:

- custom mel frontend
- GRU encoder
- CTC objective
- custom grapheme tokenizer
- current small/fast regression guard

A1:

- official SpeechT5 speech encoder + text decoder
- official SpeechT5 processor/tokenizer semantics
- native seq2seq loss
- native seq2seq `generate()` path for held-out decoding
- pretrained-compatible anchor for the next unified phase

## What Stays Shared With The Current Framework

- Hydra config composition
- `task=asr_only`
- `python -m src.train`
- `python -m src.evaluate`
- existing checkpoint payload and artifact flow
- existing LibriSpeech data leaves
- existing held-out WER/CER reporting and decode-sample persistence

The row is integrated into the existing framework. This batch does not move ASR work into an external repo.

## Freeze-First Training Strategy

Initial A1 control surface:

- `model.freeze_backbone`
- `model.trainable_modules`
- `model.future_unfreeze_modules`

Conservative stage-1 default:

- freeze the pretrained backbone
- re-enable only `model.speecht5.decoder` for the first limited-finetune stage
- reserve `model.speecht5.encoder` for later partial unfreeze

This is intentionally conservative. The first bounded pilot should validate the warm-start path before any broader fine-tuning sweep.

## Evaluation Practicality

This batch keeps ASR evaluation checkpoint-backed. It does not add a separate checkpointless ASR eval mode.

That is acceptable because bounded reconfirm can use:

- a dry-run for composition
- a tiny real one-step train smoke to materialize a checkpoint
- the current held-out `src.evaluate` path on that checkpoint

## Out Of Scope For This Batch

- deleting or replacing `asr_ctc`
- long ASR training
- ASR eval acceleration work
- unified redesign
- TTS redesign
- a generic SpeechT5 platform rewrite

## First Pilot Success Criteria

1. Hydra composition works for the new A1 row.
2. The wrapper loads `microsoft/speecht5_asr` and its processor from local cache in `unified-asr-tts`.
3. `python -m src.train ... trainer.max_steps=0` succeeds for A1.
4. A tiny real train step completes forward, native loss, backward, optimizer step, and checkpoint save.
5. `python -m src.evaluate ...` can read that checkpoint and produce held-out decode metrics.
6. `asr_ctc` remains intact as the fast regression guard.

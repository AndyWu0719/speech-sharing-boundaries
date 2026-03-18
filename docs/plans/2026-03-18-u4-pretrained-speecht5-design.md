# 2026-03-18 U4 Pretrained SpeechT5 Design

## Context

The current TTS repair line has established three facts:

- the external frozen SpeechT5 control is intelligible on the project eval stack
- U2 can learn teacher-forced reconstruction but still fails free-running generation
- U3 does not justify continuing the current scratch-style SpeechT5-faithful recipe

This makes the next step a pretrained-compatible design, not another scratch recipe variant.

## Why U3 Failed

U3 reduced architectural drift from SpeechT5, but it still kept too many fragile moving parts at once:

- scratch initialization instead of inheriting the public SpeechT5 TTS prior
- same-speaker reference conditioning from the first trainable launch
- a larger train-time/data-contract surface than the public control path
- extra instability exposure before proving that the pretrained SpeechT5 core itself transfers cleanly

The result is that U3 consumed engineering time on contract failures and still did not provide a convincing free-running repair baseline.

## Why U4 Should Warm-Start

The external control already demonstrates that:

- the project eval stack can measure real SpeechT5 behavior
- the public SpeechT5 tokenizer/processor semantics are compatible with the held-out LibriTTS protocol
- the frozen SpeechT5 checkpoint is a better prior than a new scratch recipe for this stage

Therefore U4 should start from `microsoft/speecht5_tts`, keep the public tokenizer/processor contract, and add only the minimum compatible adaptation surface needed for project fine-tuning.

## Scope Split

### U4a: Warm-Start SpeechT5 Baseline

Primary milestone:

- initialize from `microsoft/speecht5_tts`
- use official `SpeechT5Processor` text/tokenizer semantics
- use the current LibriTTS phase-A holdout/eval stack
- use a freeze-first fine-tuning schedule
- keep speaker conditioning simple and compatible
- preserve current `task=tts_only` train/evaluate entrypoints

U4a is the next launch target.

### U4b: Optional Conditioned Efficient Variant

Only after U4a is healthy:

- add same-speaker reference conditioning back through a small adapter/projection path
- add speaker embedding cache as a real runtime feature
- keep the pretrained backbone intact rather than redesigning the whole model

U4b is not part of the first launch.

## U4a Architecture

### Backbone

- `SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")`
- native SpeechT5 training loss
- native SpeechT5 generate path
- SpeechT5-aligned label preparation and generate-time cap enforcement

### Tokenizer / Processor

- use `SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")`
- tokenizer/processor runs on raw text strings from the collated TTS batch
- keep the existing repo grapheme tokenizer for legacy rows only

### Speaker Conditioning

U4a should not start with same-speaker reference conditioning again.

Use:

- a simple trainable speaker-id embedding table
- optional projection to the SpeechT5 speaker embedding width when needed
- keep the default dataset-side speaker ID mapping on the stable corpus-ID path for U4a

Rationale:

- compatible with SpeechT5's expected speaker embedding interface
- avoids the U3 same-speaker reference dataset dependency for the first warm-start launch
- keeps U4a focused on validating warm-start transfer instead of a new conditioning mechanism

### Freeze-First Training Strategy

Stage-1 launch target:

- freeze backbone
- train a narrow adaptation surface only

Initial trainable surface:

- speaker embedding table / projection
- SpeechT5 speech decoder postnet

Control surface:

- `model.freeze_backbone`
- `model.trainable_modules`

This gives a clean path for later partial unfreeze without redesigning the config system:

- keep `freeze_backbone=true` and expand `trainable_modules`
- or switch to `freeze_backbone=false` for broader fine-tuning

## Data And Eval Protocol

- keep the current phase-A LibriTTS holdout stack
- keep `eval-heldout` as the main eval split
- keep the current metric bundle and TTS task/evaluate entrypoints
- keep checkpoint-less evaluation support for the warm-start initialized state

For U4a:

- `reference_mode=none`
- `mel_backend=speecht5_tts`
- `tts_waveform_backend=speecht5_hifigan`

## Cache-First Acceleration Strategy

The first U4 implementation should expose the acceleration surfaces now, even if not all caches are fully implemented in this batch.

### Dataset Reuse

- reuse the scanned `LibriTTSDataset` instance across epochs when explicitly enabled
- still rebuild the `DataLoader` each epoch so shuffle semantics remain valid

### Target Mel Cache

Contract surface:

- `data.mel_cache_dir`
- `data.speecht5_processor_name_or_path`
- `data.speecht5_local_files_only`
- `data.speecht5_cache_dir`
- reserved for precomputed `speecht5_tts` target mels

This batch only establishes the config/interface contract, not a full cache pipeline.

### Speaker Embedding Cache

Contract surface:

- `data.speaker_embedding_cache_dir`

For U4a this remains a forward-looking interface because the first launch uses speaker-id lookup, not reference-audio embeddings. The cache becomes active work in U4b.

### DataLoader Tuning

Expose:

- `data.pin_memory`
- `data.persistent_workers`
- `data.prefetch_factor`
- `data.reuse_dataset_instance_across_epochs`

These should improve throughput without changing data semantics.

### Eval Observability

Add:

- periodic eval progress logging by batch count
- optional eval summary JSON persistence path

Purpose:

- long checkpoint evals should show progress
- late logging failures should not erase local summaries

## Success Criteria

### First U4a Validation Checkpoints

1. Hydra composition works for train/evaluate entrypoints.
2. The wrapper loads `microsoft/speecht5_tts` from local cache in `unified-asr-tts`.
3. `python -m src.train ... trainer.max_steps=0` builds the model and trainer surface cleanly.
4. `python -m src.evaluate ...` runs checkpoint-less evaluation on the warm-start row.
5. Existing TTS eval bundle still reports through the current surface.

### First Real U4a Launch Promotion Gates

- healthy warm-start train launch without contract failures
- teacher-forced metrics at least competitive with the external control initialization
- free-running intelligibility clearly above the failed U3 floor
- evaluation progress and summary persistence usable enough for long readouts

## First Implementation Slice

This batch should ship:

- U4 design doc
- U4a model wrapper and Hydra leaves
- raw-text batch plumbing for processor-based TTS rows
- freeze control surface
- dataset reuse and dataloader tuning surface
- eval progress / summary persistence hooks
- narrow dry-run validation

This batch should not ship:

- real U4 training
- U4b same-speaker adapter training
- a full cache pipeline implementation
- unified or ASR redesign

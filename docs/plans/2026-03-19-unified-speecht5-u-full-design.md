# 2026-03-19 Unified SpeechT5 U_full Design

## Decision

Introduce a new unified baseline row:

- `model=unified_speecht5_u_full`

This row is the first paper-mainline full-share baseline for the pretrained-compatible unified family.

It does **not** replace A1-ASR or A1-TTS. Those remain the single-task anchor controls.
It does **not** rewrite U1/U2 evidence in place. Those remain useful parity scaffolds and secondary paths.

## Why U1/U2 Are Not Yet The Right Full-Share Baseline

`unified_speecht5_u1_factorized` was intentionally a route-parity scaffold. It kept too much of the “two anchor models in one wrapper” shape.

`unified_speecht5_u2_factorized` improved this by sharing the real SpeechT5 encoder stack (`wrapped_encoder`), but it is still a factorized-sharing row. That makes it the wrong baseline for the paper’s first unified comparison. We should first establish whether a true full-share SpeechT5-style baseline is viable, and only then ask whether factorized sharing beats full sharing.

## Official SpeechT5 Base Availability Result

There **is** an official SpeechT5 base checkpoint source, but it is not directly usable in the current repo runtime:

- Microsoft SpeechT5 GitHub README lists:
  - `SpeechT5 Base -> HuggingFace`
- That source resolves to:
  - `ajyy/SpeechT5`
  - file: `speecht5_base.pt`

However, this is a raw Fairseq-style checkpoint release, not a Transformers-ready model repo:

- the repo exposes `speecht5_base.pt`, `speecht5_base_asr.pt`, and `t5_transformer_lm.pt`
- it does **not** expose `config.json` plus `pytorch_model.bin`/`model.safetensors`
- `SpeechT5ForSpeechToText.from_pretrained("ajyy/SpeechT5")` fails because the expected Transformers weight files are absent
- the current environment also does not have `fairseq`
- the installed `transformers` package does not ship a SpeechT5 conversion helper

Therefore, the official base checkpoint is **real**, but it is **not directly usable in the current Transformers-only runtime without adding a conversion/import path**.

## Chosen Fallback

Use a clearly labeled fallback initialization:

- architecture: true SpeechT5 full-share
- initialization: task-checkpoint fallback

The new row records the official base source explicitly:

- `official_base_repo_id=ajyy/SpeechT5`
- `official_base_checkpoint_file=speecht5_base.pt`

But the runnable initialization strategy for now is:

- `shared_backbone_init_strategy=task_checkpoint_fallback`
- `shared_backbone_init_source=asr`

The default source is `asr` because the shared decoder must already support stable text generation on the ASR route for bounded parity prep. This is a pragmatic initialization choice, not a claim that the fallback is equivalent to the original shared pretraining checkpoint.

## What Makes U_full A True Unified Model

`unified_speecht5_u_full` is not “two anchor models plus a sidecar trunk.”

It shares the central SpeechT5 encoder-decoder backbone itself:

- shared:
  - `encoder.wrapped_encoder`
  - `decoder.wrapped_decoder`
- private ASR edges:
  - speech encoder prenet
  - text decoder prenet
  - text decoder postnet
- private TTS edges:
  - text encoder prenet
  - speech decoder prenet
  - speech decoder postnet
  - speaker embedding + projection

This matches the SpeechT5 paper framing much more closely than U1/U2:

- one shared encoder-decoder backbone
- modality/task-specific pre/post nets around it

## Route Exposure

The row supports the same explicit unified route modes already established in the framework:

- `training_modalities=joint|asr|tts`
- `eval_modalities=all|asr|tts`

Route APIs remain explicit:

- ASR:
  - `forward_asr`
  - `generate_asr`
- TTS:
  - `forward_tts`
  - `generate_tts`

## Anchor-Parity Contract

### ASR route

Preserved as closely as practical:

- official `SpeechT5Processor` ASR semantics
- raw-text target handling with `-100` ignore masking
- native SpeechT5 seq2seq loss
- native `generate()` decode path

Not expected to be identical:

- the central encoder and decoder are shared with TTS
- default initialization comes from the fallback shared-backbone source, not an official shared pretraining export

### TTS route

Preserved as closely as practical:

- official `SpeechT5Processor` TTS semantics
- same speaker embedding/projection contract as A1-TTS
- SpeechT5-aligned teacher-forced spectrogram-label preparation
- native SpeechT5 generate path with frame-cap enforcement

Not expected to be identical:

- the central encoder and decoder are now shared
- fallback initialization is task-biased because the official base checkpoint is not directly wired

## Freeze Controls For Bounded Parity Prep

The row keeps explicit freeze-first controls.

Default joint surface:

- train the shared encoder stack
- train the shared decoder stack
- train the ASR decoder prenet
- train the TTS speaker embedding/projection and speech postnet

Single-route parity overrides:

- ASR-only:
  - train `asr_model.speecht5.decoder`
  - keep the shared encoder frozen
- TTS-only:
  - train speaker embedding/projection + speech postnet
  - keep the shared backbone frozen at first

These controls are there for bounded parity probing, not as the final joint recipe.

## Why This Is The Right Baseline Before Factorized Comparisons

The paper framing needs:

1. a genuine unified full-share baseline
2. then factorized-sharing variants that challenge it

`unified_speecht5_u_full` provides that first baseline in the current repo framework without pretending that we already have a direct import path for the official SpeechT5 base checkpoint.

## First Bounded Validation Should Prove

1. the new row composes cleanly through Hydra
2. the row instantiates from the current offline cache plus fallback task checkpoints
3. the shared encoder and shared decoder are structurally shared objects inside one model
4. ASR-route dry-run works
5. TTS-route dry-run works
6. one tiny ASR-route train step works
7. one tiny TTS-route train step works

## Future Upgrade Path

If we later add a safe Fairseq-to-Transformers import path for `ajyy/SpeechT5:speecht5_base.pt`, we should keep the same `U_full` architecture and change only the backbone initialization strategy. That would preserve the baseline definition while upgrading it from fallback init to official-base init.

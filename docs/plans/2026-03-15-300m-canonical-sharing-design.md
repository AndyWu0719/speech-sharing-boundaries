# 300M Canonical Sharing Design

Date: 2026-03-15

## 1. Decision

The Phase B mechanism study should use one canonical unified model family rather than compare unrelated published architectures directly.

The recommended canonical family is a SpeechT5-like continuous encoder-decoder at roughly `300M` parameters, excluding the frozen vocoder.

The main comparison rows are exactly:

1. `unified_full_share`
2. `unified_shared_trunk`
3. `unified_factorized_content_only`

Published systems such as SpeechT5 and GPA remain important external references, but they should not define the main controlled mechanism table because they vary representation family, backbone class, objective, and output path simultaneously.

## 2. Meaning Of `factorized_content_only`

`factorized_content_only` is intentionally narrower than the older exploratory `unified_factorized` row.

It does keep the central idea:

- shared content representation `z_c`
- private acoustic representation `z_a`
- shared computation should operate only on `z_c`
- `z_a` should only affect the TTS acoustic path

It does not include the older optimization bundle as part of the mechanism definition:

- no GRL as a required part of the first structure comparison
- no required speaker classification heads on `z_c` or `z_a`
- no required F0 or energy auxiliary heads
- no staged or ramped factorization schedule in the first controlled table

Those are second-stage regularization or training-protocol ablations, not the primary mechanism itself.

So the older exploratory row should be interpreted as:

`unified_factorized = factorized_content_only + disentanglement regularization bundle`

The new mainline mechanism row is:

`unified_factorized_content_only = structural factorization only`

## 3. Canonical Backbone

The canonical family should preserve the core SpeechT5 idea:

- modality-specific input interfaces
- shared sequence model backbone
- modality-specific output interfaces

Fixed family-level hyperparameters:

- `d_model = 1024`
- `ffn_dim = 4096`
- `num_heads = 16`
- `encoder_layers = 12`
- `decoder_layers = 6`
- TTS output target: `80`-bin mel spectrogram
- fixed frozen vocoder outside the unified-model parameter count
- same tokenizer family for all rows
- same speaker/reference conditioning source for all rows

The parameter budget target is `296M +- 5M`, excluding the vocoder.

## 4. Shared Modules Across All Rows

Every row uses the same outer recipe and interfaces:

- `SpeechInput`: speech frontend and speech prenet
- `TextInput`: text embedding and text prenet
- `TextOut`: text projection head
- `SpeechOut`: mel head, stop head, and postnet
- `SpeakerRefEnc`: speaker and optional reference-prompt encoder

Every row also uses the same training and evaluation contract:

- identical data leaves
- identical multitask sampling policy
- identical optimizer and schedule
- identical readout cadence
- identical held-out ASR and TTS evaluation protocol

## 5. Variant Definitions

### 5.1 `unified_full_share`

ASR path:

- `SpeechInput -> Shared Encoder[12] -> Shared Decoder[6] -> TextOut`

TTS path:

- `TextInput -> Shared Encoder[12] -> Shared Decoder[6] -> SpeechOut`

Properties:

- no explicit `z_c / z_a` split
- maximal backbone sharing
- only modality/task interfaces differ

This is the canonical continuous full-share row.

### 5.2 `unified_shared_trunk`

ASR path:

- `SpeechInput -> EncSpeechPriv[1] -> EncShared[10] -> DecShared[4] -> DecTextPriv[1] -> TextOut`

TTS path:

- `TextInput -> EncTextPriv[1] -> EncShared[10] -> DecShared[4] -> DecSpeechPriv[1] -> SpeechOut`

Properties:

- middle semantic stack is shared
- shallow task-specific edge blocks absorb modality and endpoint mismatch
- no explicit `z_c / z_a` split

This is the canonical partial-share row.

### 5.3 `unified_factorized_content_only`

ASR path:

- `SpeechInput -> EncSpeechPriv[1] -> EncContentShared[9] -> DecContentShared[3] -> DecTextPriv[1] -> TextOut`

TTS path:

- `TextInput -> EncTextPriv[1] -> EncContentShared[9] -> DecContentShared[3] -> AcousticRendererPriv -> SpeechOut`

Definitions:

- `z_c`: the shared sequence states produced by `EncContentShared` and `DecContentShared`
- `z_a`: acoustic condition produced by `SpeakerRefEnc`

Hard constraints:

- no shared block may consume `z_a`
- `z_a` is injected only into `AcousticRendererPriv`
- ASR never consumes `z_a`

Recommended acoustic injection:

- FiLM or cross-attention from `z_a` into every private TTS acoustic block

This is the canonical hypothesis row for the project.

## 6. Parameter Budget Table

Approximate budget, excluding the frozen vocoder:

| Component | `unified_full_share` | `unified_shared_trunk` | `unified_factorized_content_only` |
| --- | ---: | ---: | ---: |
| `SpeechInput` | 14M | 14M | 14M |
| `TextInput` | 6M | 6M | 6M |
| shared encoder blocks | 151M | 126M | 113M |
| private encoder edge blocks | 0M | 25M | 25M |
| shared decoder blocks | 101M | 67M | 50M |
| private text decode tail | 0M | 17M | 17M |
| private speech decode or acoustic tail | 0M | 17M | 47M |
| `TextOut + SpeechOut + SpeakerRefEnc` | 24M | 24M | 24M |
| total | 296M | 296M | 296M |

Recommended composition of the `47M` private acoustic tail:

- two speech-only acoustic blocks: about `34M`
- `z_a` adaptor or FiLM stack: about `8M`
- mel refinement increment: about `5M`

## 7. Main Ablation Contract

The main Phase B mechanism table should vary only the sharing boundary.

It should keep fixed:

- representation family: continuous encoder-decoder
- parameter budget
- input and output interfaces
- optimizer and schedule
- data policy
- evaluation policy

It should not change during the first structure comparison:

- `grl_scale`
- speaker auxiliary losses
- F0 or energy losses
- acoustic latent size sweeps
- acoustic injection position sweeps
- staged or ramped schedules

## 8. Optional Controls And Exclusions

The main table should stay at three mechanism rows.

Not recommended for the first mechanism table:

- adapter-only soft sharing
- MoE or routed sharing
- GPA-like discrete one-space autoregressive rows
- additional training-protocol sweeps

One optional extra internal control is useful after the main three rows:

- `private_tts_tail_control`

Definition:

- identical private TTS capacity as `unified_factorized_content_only`
- no explicit `z_a`
- same parameter budget

Purpose:

- test whether gains come from the content/acoustic boundary itself rather than simply from more private TTS capacity

That control belongs after the three main rows, not inside the first minimum comparison surface.

## 9. Document Map For Implementation

This design should be reflected in the following documents:

- `docs/research_plan.md`
- `docs/technical_design.md`
- `docs/ablation_matrix.md`
- `docs/implementation_runbook.md`
- `docs/plans/2026-03-15-300m-canonical-sharing-implementation-plan.md`

## 10. Recommendation

Proceed with the three-row canonical family above and treat published models such as SpeechT5 and GPA as external references rather than as the controlled ablation family itself.

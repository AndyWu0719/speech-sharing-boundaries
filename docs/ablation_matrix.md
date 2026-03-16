# Ablation Matrix

## Surface Split

| Task Surface | Model Leaf | Status | Role |
| --- | --- | --- | --- |
| `asr_only` | `asr_ctc` | active | ASR anchor baseline and runtime-protected surface |
| `tts_only` | `tts_mel` | active | TTS anchor baseline and runtime-protected surface |
| `unified_shared_trunk` | `unified_shared_trunk` | active | legacy U0 unified engineering baseline |
| `unified_full_share` | `unified_full_share_300m` | protected | canonical Phase B comparison row |
| `unified_shared_trunk` | `unified_shared_trunk_300m` | protected | canonical Phase B comparison row |
| `unified_factorized_content_only` | `unified_factorized_content_only_300m` | protected | canonical Phase B hypothesis row |
| `unified_factorized` | `unified_factorized` | compatibility-only | legacy exploratory row, not the canonical hypothesis surface |

## Phase B Sharing Matrix

| Axis | Values |
| --- | --- |
| Canonical family | SpeechT5-like continuous encoder-decoder |
| Sharing regime | `unified_full_share`, `unified_shared_trunk`, `unified_factorized_content_only` |
| Canonical model leaves | `unified_full_share_300m`, `unified_shared_trunk_300m`, `unified_factorized_content_only_300m` |
| Data leaves | identical across rows |
| Trainer schedule | identical across rows |
| Readout steps | identical across rows |
| Runtime | identical across rows, default GPUs `2,3` |
| Capacity budget | approximately `300M`, closely matched across rows |

## Deferred Beyond First Sharing Comparison

| Axis | Values |
| --- | --- |
| `private_tts_tail_control` | revisit only after the main three-row structure comparison |
| `grl_scale` | revisit only after Phase B structure comparison |
| injection position | revisit only after Phase B structure comparison |
| staged/ramped training | revisit only after Phase B structure comparison |
| ASR/TTS ratio variants | revisit only after Phase B structure comparison |
| acoustic latent size | revisit only after Phase B structure comparison |
| external GPA-style comparison | report separately from the main internal mechanism table |

## Reporting Contract

Every active Phase A run logs:

- train and held-out data leaves
- checkpoint path
- ASR decode metrics and decode samples
- TTS synthesis metrics and artifact panel
- GPU/runtime metadata

Every Phase B sharing-comparison run additionally logs:

- matched model-width/depth settings for all unified rows
- a note explaining any unavoidable parameter-count mismatch
- the exact unified row name and sharing regime
- the exact canonical model leaf used for that row
- runtime/preflight and CLI smoke coverage for the canonical launch pair
- held-out ASR and TTS metrics from the same checkpoint family

# Ablation Matrix

## Surface Split

Current status: the canonical Phase B matrix remains implemented but deferred. The active TTS mainline is the warm-start A1-TTS baseline, while U2 and U3 are preserved as evidence rather than active launch targets.

| Task Surface | Model Leaf | Status | Role |
| --- | --- | --- | --- |
| `asr_only` | `asr_ctc` | active-guard | ASR anchor baseline and small/fast regression guard |
| `asr_only` | `asr_speecht5_warmstart_a1` | active-prep | pretrained-compatible ASR anchor-prep row for the next unified phase |
| `tts_only` | `tts_mel` | frozen-anchor | legacy TTS anchor baseline |
| `tts_only` | `tts_speecht5_external_control` | active-control | eval-only SpeechT5 control that validates the TTS eval stack |
| `tts_only` | `tts_speecht5_repair_u2` | historical-evidence | teacher-forced improvement with free-running over-generation; preserved for failure analysis |
| `tts_only` | `tts_speecht5_faithful_u3` | historical-no-go | scratch SpeechT5-faithful row; preserved as no-go evidence, not active mainline |
| `tts_only` | `tts_speecht5_warmstart_a1` | active-mainline | validated warm-start TTS-only baseline and current chassis for downstream reuse; legacy alias `tts_speecht5_warmstart_u4a` kept for historical evidence |
| `unified_shared_trunk` | `unified_shared_trunk` | frozen-u0 | legacy U0 unified engineering baseline, currently deferred |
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
- the explicit TTS eval profile used for that readout (`fast` for staged monitoring, `full` for canonical final reporting)

Every Phase B sharing-comparison run additionally logs:

- matched model-width/depth settings for all unified rows
- a note explaining any unavoidable parameter-count mismatch
- the exact unified row name and sharing regime
- the exact canonical model leaf used for that row
- runtime/preflight and CLI smoke coverage for the canonical launch pair
- held-out ASR and TTS metrics from the same checkpoint family

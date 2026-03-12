# Ablation Matrix

## Active Phase A Matrix

| Row | Status | Role |
| --- | --- | --- |
| `asr_only` | active | ASR baseline gate |
| `tts_only` | active | TTS baseline gate |
| `unified_shared_trunk` | active | first unified gate |

## Deferred Phase B Matrix

| Axis | Values |
| --- | --- |
| Sharing regime | `unified_shared_trunk`, `unified_factorized`, optional `unified_full_share` |
| `grl_scale` | revisit only after Phase A success |
| injection position | revisit only after Phase A success |
| staged/ramped training | revisit only after Phase A success |
| ASR/TTS ratio variants | revisit only after Phase A success |

## Reporting Contract

Every active Phase A run logs:

- train and held-out data leaves
- checkpoint path
- ASR decode metrics and decode samples
- TTS synthesis metrics and artifact panel
- GPU/runtime metadata

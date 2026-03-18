# Project Naming

## Canonical Rule

- `A*` = single-task anchors
- `U*` = unified families

This rule is now the canonical naming policy for future work in the root workspace.

## Active Canonical Names

| Surface | Canonical model name | Canonical train experiment | Canonical eval experiment |
| --- | --- | --- | --- |
| TTS anchor | `tts_speecht5_warmstart_a1` | `phasea_tts_warmstart_a1` | `phasea_tts_warmstart_a1_eval` |
| ASR anchor | `asr_speecht5_warmstart_a1` | `phasea_asr_warmstart_a1` | `phasea_asr_warmstart_a1_eval` |
| Unified factorized prep | `unified_speecht5_u1_factorized` | `phasea_unified_speecht5_u1_factorized` | `phasea_unified_speecht5_u1_factorized_eval` |

## Deprecated Legacy Aliases

| Legacy name | Canonical replacement | Status |
| --- | --- | --- |
| `tts_speecht5_warmstart_u4a` | `tts_speecht5_warmstart_a1` | deprecated compatibility alias |
| `phasea_tts_warmstart_u4a` | `phasea_tts_warmstart_a1` | deprecated compatibility alias |
| `phasea_tts_warmstart_u4a_eval` | `phasea_tts_warmstart_a1_eval` | deprecated compatibility alias |

## Compatibility Policy

- Existing evidence checkpoints, staged eval outputs, worktree names, and report references are not renamed just to match the new scheme.
- Historical U4a checkpoints remain loadable through the active A1-TTS runtime.
- Deprecated U4a config leaves remain available for backward-compatible composition and checkpoint-backed eval.

## Evidence And Path Policy

- Do not physically rename evidence-bearing checkpoint files.
- Do not physically rename evidence output roots.
- Do not rewrite historical report paths solely for naming cleanup.
- Existing data leaves such as `libritts_repair_u4a` and `libritts_phasea_clean100_holdout_repair_u4a` remain unchanged when their names are already embedded in evidence chains.
- Prefer explicit alias maps and clear docs over destructive path churn.

## Current Interpretation

- `tts_speecht5_warmstart_a1` is the active TTS anchor label going forward.
- `asr_speecht5_warmstart_a1` is the active pretrained-compatible ASR anchor label.
- `unified_speecht5_u1_factorized` is the canonical pretrained-compatible unified factorized prep row.
- `tts_speecht5_warmstart_u4a` is historical naming for the same TTS anchor evidence line.
- Future unified pretrained-compatible rows should use `U*` names rather than new single-task `U*` labels.

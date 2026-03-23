# Ablation Matrix

## Current Active Matrix

The repository is now narrowed to one completed full-share baseline plus the single-task surfaces needed to interpret it.

| Surface | Task | Model | Status | Role |
| --- | --- | --- | --- | --- |
| ASR anchor | `asr_only` | `asr_speecht5_warmstart_a1` | retained | single-task ASR anchor on the SpeechT5 family |
| TTS control | `tts_only` | `tts_speecht5_external_control` | retained | eval-only external SpeechT5 control |
| TTS warm-start anchor | `tts_only` | `tts_speecht5_warmstart_a1` | retained | single-task TTS anchor |
| Unified full-share | `full_shared_baseline` | `full_shared_baseline` | completed | canonical full-share baseline |

## Full-Share Reporting Contract

Primary training/eval surface:

- train:
  - LibriSpeech `train-clean-100 + train-clean-360`
  - LibriTTS `train-clean-100 + train-clean-360`
- eval:
  - LibriSpeech `dev-clean`
  - LibriTTS `dev-clean`
- secondary TTS diagnosis:
  - speaker-preserving holdout

Current reporting checkpoints:

- balanced full-share checkpoint: `step70000`
- ASR-best checkpoint: `step100000`

## Next Matched Comparison Matrix

The next phase is not a broad search. It is a controlled comparison.

Required next rows:

| Surface | Goal |
| --- | --- |
| matched ASR-only control | measure single-task ASR on the same architecture family used by unified |
| matched TTS-only control | measure single-task TTS on the same architecture family used by unified |
| matched factorized unified | compare factorized sharing boundary against the frozen full-share baseline |

## Matching Constraints For The Next Phase

The factorized matrix must keep fixed:

- clean-only train splits
- dev-clean primary eval
- same cache surfaces
- same checkpoint/readout cadence
- same W&B and local logging behavior
- same official-base conversion source
- same speaker conditioning family

Only the sharing boundary may change.

## Comparison Questions

The next ablation stage should answer:

1. does unified training hurt the matched single-task routes relative to their single-task controls?
2. does factorization reduce that harm?
3. does factorization improve the ASR/TTS balance compared with full-share?

## Not In Scope For The Next Matrix

Do not reopen these during the first factorized pass:

- legacy shared-trunk families
- old U-full fallback rows
- repair-only TTS variants as main comparison units
- unrelated architecture families
- broad data-scale expansion beyond pure clean

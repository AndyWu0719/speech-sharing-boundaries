# Full-Shared Baseline Clean100k Dev-Clean Summary

## Scope

- Model row: `full_shared_baseline`
- Training run:
  - `task=full_shared_baseline`
  - `data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment`
  - `trainer=phasea_unified_speecht5_faithful_100k`
  - `experiment=phasea_full_shared_baseline_clean100k`
- Training checkpoint source:
  - `/data0/determined/users/andywu/workplace/.worktrees/full_share_baseline_460h/outputs/phasea_u3_unified_clean100k_r2_20260323_004926/unified`
- Evaluation run:
  - `experiment=phasea_full_shared_baseline_clean100k_sweep_eval`
  - eval split: `dev-clean`
  - eval profile: `fast`
- Evaluation output root:
  - `/data0/determined/users/andywu/workplace/.worktrees/full_share_baseline_eval/outputs/phasea_u3_unified_clean100k_sweep_eval_r3_20260323_175522`

## Canonical Model Size

- Total parameters: `153,871,812`
- Shared parameters: `141,787,136`
- Private parameters: `12,084,676`

## Staged Results

| step | asr_wer | asr_beam_wer | tf_tts_wer | fr_tts_wer | fr_tts_cer | duration_ratio | tts_mel_l1 | tf_mel_ssim | fr_mel_ssim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10000 | 0.1505 | 0.1455 | 0.0676 | 0.9198 | 0.8074 | 6.7725 | 0.1666 | 0.8665 | 0.1817 |
| 20000 | 0.1257 | 0.1212 | 0.0570 | 0.7662 | 0.6790 | 5.1380 | 0.1586 | 0.8756 | 0.1826 |
| 30000 | 0.1115 | 0.1079 | 0.0548 | 0.8635 | 0.8291 | 5.4187 | 0.1574 | 0.8785 | 0.1858 |
| 40000 | 0.1081 | 0.1060 | 0.0517 | 0.4453 | 0.3238 | 1.2262 | 0.1564 | 0.8796 | 0.1741 |
| 50000 | 0.1071 | 0.1051 | 0.0521 | 0.5023 | 0.4379 | 1.2727 | 0.1549 | 0.8822 | 0.1795 |
| 60000 | 0.1032 | 0.1014 | 0.0516 | 0.7102 | 0.6340 | 4.8669 | 0.1532 | 0.8842 | 0.1747 |
| 70000 | 0.1074 | 0.1063 | 0.0514 | 0.3562 | 0.2851 | 1.1311 | 0.1534 | 0.8831 | 0.1761 |
| 80000 | 0.1020 | 0.1004 | 0.0494 | 0.6560 | 0.6023 | 3.5408 | 0.1525 | 0.8846 | 0.1757 |
| 90000 | 0.1008 | 0.0987 | 0.0501 | 0.6154 | 0.5591 | 3.4316 | 0.1528 | 0.8851 | 0.1801 |
| 100000 | 0.0993 | 0.0973 | 0.0500 | 0.5115 | 0.4674 | 2.0464 | 0.1495 | 0.8878 | 0.1729 |

## Findings

- The clean100k full-share run is fully trainable through `100000` steps and all `10000`-step staged evals completed on `dev-clean`.
- ASR improves steadily throughout training. The best ASR checkpoint in this sweep is `step100000`.
- Teacher-forced TTS is stable and strong across the whole sweep. It improves gradually and does not show collapse.
- Free-running TTS is the main selection axis. It is weak early, becomes clearly usable by `step40000`, and is best at `step70000`.
- No single checkpoint dominates every metric. There is a trade-off between best ASR and best free-running TTS.

## Recommended Checkpoints

- Recommended balanced full-share checkpoint: `step70000`
  - Best free-running TTS in this sweep:
    - `free_running_tts_asr_wer = 0.3562`
    - `free_running_tts_asr_cer = 0.2851`
    - `tts_duration_ratio_median = 1.1311`
  - ASR remains strong:
    - `asr_wer = 0.1074`
    - `asr_beam_wer = 0.1063`

- Recommended ASR-best checkpoint: `step100000`
  - `asr_wer = 0.0993`
  - `asr_beam_wer = 0.0973`
  - But free-running TTS is worse than `step70000`.

## Stage Wrap-Up

- This phase establishes that the SpeechT5-style `full_shared_baseline` succeeds on the clean100k setup under the project's success criterion:
  - ASR is strong.
  - Teacher-forced TTS is strong.
  - Free-running TTS is no longer pinned to the floor and becomes usable.
- The next phase should not keep iterating on full-share as the main question.
- The next phase should build a matched factorized counterpart and compare:
  - single-task matched controls
  - full-share joint
  - factorized joint

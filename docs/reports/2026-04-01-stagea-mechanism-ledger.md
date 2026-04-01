# Stage A Mechanism Ledger

## Purpose

This file is the canonical Stage A result ledger for the active matched unified mechanism study.

It consolidates previously split outputs from:

- `unified_200k_pipeline/20260326_2355`
- `unified_200k_fast_sweep/20260329_hi_gpu23`
- `unified_200k_fast_sweep/20260330_lo_gpu23`
- `shared_trunk_200k_pipeline/20260330_184728`
- `private_tts_tail_control_200k_pipeline/20260331_130751`

## Rows

- `full_shared_baseline`
- `shared_trunk_baseline`
- `factorized_baseline`
- `private_tts_tail_control`

## Evaluation Profiles

- `fast`: full dev-clean split, reduced metric surface
- `full`: full dev-clean split, full waveform metrics

Do not mix `fast` and `full` in a single best/final claim without stating the profile explicitly.

## Canonical Model Size

| row | total params | shared params | private params |
| --- | ---: | ---: | ---: |
| `full_shared_baseline` | 153,871,812 | 141,787,136 | 12,084,676 |
| `shared_trunk_baseline` | 170,411,460 | 125,247,488 | 45,163,972 |
| `factorized_baseline` | 182,227,140 | 113,431,808 | 68,795,332 |
| `private_tts_tail_control` | 182,227,140 | 141,787,136 | 40,440,004 |

## Best Fast Checkpoints

| row | step | ASR WER | TF TTS WER | FR TTS WER | duration ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full_shared_baseline` | 100k | 0.0819 | 0.0488 | 0.2065 | 1.1441 |
| `shared_trunk_baseline` | 190k | 0.0685 | 0.0464 | 0.2022 | 1.1397 |
| `factorized_baseline` | 120k | 0.0747 | 0.0465 | 0.1769 | 1.1240 |
| `private_tts_tail_control` | 190k | 0.0681 | 0.0467 | 0.2460 | 1.1500 |

## Final Checkpoints

| row | checkpoint | profile | ASR WER | TF TTS WER | FR TTS WER | duration ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `full_shared_baseline` | 200k | `full` | 0.0684 | 0.0465 | 0.2909 | 1.1695 |
| `shared_trunk_baseline` | 200k | `fast` | 0.0685 | 0.0465 | 0.2949 | 1.1657 |
| `factorized_baseline` | 200k | `full` | 0.0688 | 0.0457 | 0.2980 | 1.1250 |
| `private_tts_tail_control` | 200k | `fast` | 0.0683 | 0.0465 | 0.3837 | 1.3736 |

## Stage Sweep Summary

### `full_shared_baseline`

- Early phase is unstable.
- Best visible fast checkpoint is `100k`.
- `120k` and `140k` show strong free-running degradation driven by duration drift.
- `200k full` recovers and is close to the other unified rows.

### `shared_trunk_baseline`

- Clearly stronger than naive full sharing through most of the trajectory.
- Late-phase behavior is stable.
- Best visible fast checkpoint is `190k`.
- `200k full` still needs a clean rerun; the old attempt OOMed and should not be cited.

### `factorized_baseline`

- Best visible fast checkpoint is `120k`.
- Delivers the best Stage A `FR TTS WER` among the matched unified rows.
- Middle and late trajectory is comparatively stable.
- `200k full` is not the best checkpoint, but it stays competitive.

### `private_tts_tail_control`

- Demonstrates that a TTS-private decoder tail is a real effect.
- Produces strong local checkpoints, especially around `130k` to `190k`.
- Still shows more oscillation than `factorized_baseline`.
- Current evidence suggests private tail capacity helps, but does not fully explain the factorized row.

## Current Stage A Interpretation

- Naive full sharing is not the best default for unified ASR/TTS.
- Partial privatization is necessary.
- `shared_trunk_baseline` shows that partial privatization alone already helps substantially.
- `factorized_baseline` remains the strongest Stage A mainline row because it provides the best best-checkpoint result and a strong time-to-quality curve.
- `private_tts_tail_control` weakens the strongest possible "only explicit factorization matters" claim, but it does not erase the factorized advantage.

## Sources

- `full_shared_baseline` `200k full`:
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/unified_200k_pipeline/20260326_2355/full_shared_baseline_460h_200k/final_eval_step200000/summary.json`
- `factorized_baseline` `200k full`:
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/unified_200k_pipeline/20260326_2355/factorized_baseline_460h_200k/final_eval_step200000/summary.json`
- `full_shared_baseline` `10k-190k fast`:
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/unified_200k_fast_sweep/20260330_lo_gpu23/full_shared_baseline_460h_200k`
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/unified_200k_fast_sweep/20260329_hi_gpu23/full_shared_baseline_460h_200k`
- `factorized_baseline` `10k-190k fast`:
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/unified_200k_fast_sweep/20260330_lo_gpu23/factorized_baseline_460h_200k`
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/unified_200k_fast_sweep/20260329_hi_gpu23/factorized_baseline_460h_200k`
- `shared_trunk_baseline` `10k-200k fast`:
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/shared_trunk_200k_pipeline/20260330_184728/shared_trunk_baseline_460h_200k/latest_ckpt_fast_eval`
- `private_tts_tail_control` `10k-200k fast`:
  - `/data0/determined/users/andywu/workplace/.worktrees/unified_200k_cosine_exec/outputs/private_tts_tail_control_200k_pipeline/20260331_130751/private_tts_tail_control_460h_200k/latest_ckpt_fast_eval`

# Exploratory Artifact

This experiment log captures the earlier exploratory phase.

- Keep the records.
- Do not treat the Phase 2 / Phase 2B rows here as the active mainline.
- New active runs should follow the usable-regime-first reset plan.

# Experiment Tracking

## Phase 2 Protocol

- Phase-1 mechanism-validation history remains below unchanged.
- Phase-2 source of truth: `docs/plans/2026-03-11-stronger-validation-design.md`
- Phase-2 main comparison:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`, staged training, and ramped late-phase weighting
- Phase-2 training roots:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Phase-2 training splits:
  - LibriSpeech: `train-clean-100`, `train-clean-360`, `train-other-500`
  - LibriTTS: `train-clean-100`, `train-clean-360`, `train-other-500`
- Phase-2 held-out roots:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/dev`
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/dev`
- Phase-2 held-out split:
  - `dev-clean`
- Full-coverage setting:
  - `data.asr.max_speakers=null`
  - `data.tts.max_speakers=null`
  - `model.num_speakers=2338`
- Evaluation policy:
  - full held-out evaluation with `experiment.eval_batches=0`
  - full held-out probe with `experiment.probe_batches=0`
  - greedy plus beam decode with `asr_beam_size=4`

## Phase 2B Protocol

- Goal: preserve the held-out factorization result while improving larger-scale ASR competitiveness and decode maturity.
- Control:
  - keep the existing Phase-2 shared-trunk checkpoint as the comparison row
- Fixed factorized protocol:
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - staged training with late-phase ramped weighting
  - full-train LibriSpeech and LibriTTS with full speaker coverage
  - held-out `dev-clean` eval and probe
- Narrow recipe changes only:
  - `2:1` ASR:TTS sampling ratio
  - optional `experiment.asr_ctc_loss_weight=1.25`
- Do not add seeds, add data, or open a broader sweep before reading out this batch.

## Phase 2 Batch SV1

- Date: 2026-03-11
- Scope: first stronger-validation seed-`1337` head-to-head
- Status: completed
- Launcher: `/data0/determined/users/andywu/workplace/scripts/run_stronger_validation_batch.sh`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/phase2_stronger_validation_20260311`
- Train/eval config leaves:
  - `data=unified_librispeech_fulltrain_libritts_fulltrain`
  - `data=unified_librispeech_devclean_libritts_devclean`
  - `experiment=unified_stronger_joint`
  - `experiment=unified_stronger_staged`
- Planned runs:
  - `unified_shared_trunk`, seed `1337`, `10000` joint steps from scratch
  - `unified_factorized`, seed `1337`, `5000` joint warmup steps from scratch
  - `unified_factorized`, seed `1337`, `5000` staged continuation steps
- Planned held-out readout:
  - eval on shared-trunk final checkpoint
  - probe on shared-trunk final checkpoint
  - eval on factorized staged checkpoint
  - probe on factorized staged checkpoint
- Constraints:
  - use GPUs `2,3` only
  - keep scope to the two-model comparison only
  - do not open a broader ablation sweep before this batch is read out

## Phase 2B Batch RV1

- Date: 2026-03-11
- Scope: narrow scale-up recipe revision on the factorized arm
- Status: running
- Launcher: `/data0/determined/users/andywu/workplace/scripts/run_phase2b_recipe_revision_batch.sh`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/phase2b_recipe_revision_20260311`
- Control:
  - held-out eval/probe refresh for the completed shared-trunk Phase-2 checkpoint
- Factorized variants:
  - `ratio2x`: `2:1` ASR:TTS ratio, `experiment.asr_ctc_loss_weight=1.0`
  - `ratio2x_ctc1p25`: `2:1` ASR:TTS ratio, `experiment.asr_ctc_loss_weight=1.25`
- Train/eval config leaves:
  - `data=unified_librispeech_fulltrain_libritts_fulltrain`
  - `data=unified_librispeech_devclean_libritts_devclean`
  - `experiment=unified_stronger_asr_favor_joint`
  - `experiment=unified_stronger_asr_favor_staged`

## Batch 1

- Date: 2026-03-10
- Scope: sharing-regime comparison only
- Status: completed
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Trainer steps: `50`
- Logging mode: `disabled`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch1_20260310`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100` for the finalized table below

## Batch 1 Launch

```bash
CHECKPOINT_ROOT=/data0/determined/users/andywu/workplace/outputs/ablation_batch1_20260310 \
GRL_SCALES=1.0 \
TTS_CONDITION_INJECTIONS=decoder_input \
scripts/run_ablation_suite.sh \
  trainer.max_steps=50 \
  logging=disabled \
  data.asr.dataset_root=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
  data.asr.split=train-clean-100 \
  data.tts.dataset_root=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
  data.tts.split=train-clean-100 \
  experiment.eval_batches=5 \
  experiment.probe_batches=5
```

## Finalized Probe Refresh

The initial launcher probe horizon (`5` batches) landed on a degenerate single-speaker slice, so probe reporting below was refreshed from the saved checkpoints with `experiment.probe_batches=100`.

## Runs

| Run | Task | Model | `grl_scale` | `tts_condition_injection` | Steps | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| batch1-a | `unified_full_share` | `unified_full_share` | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch1_20260310/unified_full_share__grl_1p0__inj_decoder_input.pt` |
| batch1-b | `unified_shared_trunk` | `unified_shared_trunk` | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch1_20260310/unified_shared_trunk__grl_1p0__inj_decoder_input.pt` |
| batch1-c | `unified_factorized` | `unified_factorized` | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch1_20260310/unified_factorized__grl_1p0__inj_decoder_input.pt` |

## Notes

- All three sharing-regime runs completed without runtime failure on the default `torchrun` launcher over GPUs `2,3`.
- Follow-on evaluation and probing were run from checkpoints after training.
- Batch 1 covers only the first core axis of the ablation plan.
- Pending next: factorized `grl_scale` sweep and TTS conditioning injection sweep.

## Batch 2

- Date: 2026-03-10
- Scope: factorized-only internal `grl_scale` ablation
- Status: completed
- Task/model: `unified_factorized`
- Fixed `tts_condition_injection`: `decoder_input`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Trainer steps: `50`
- Logging mode: `disabled`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/results_batch2.json`

## Batch 2 Launch Pattern

Each run used:

```bash
scripts/launch_train.sh \
  task=unified_factorized \
  data=unified_librispeech_libritts \
  model=unified_factorized \
  experiment=unified_ablation \
  trainer.max_steps=50 \
  logging=disabled \
  data.asr.dataset_root=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
  data.asr.split=train-clean-100 \
  data.tts.dataset_root=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
  data.tts.split=train-clean-100 \
  model.tts_condition_injection=decoder_input \
  experiment.checkpoint_path=/path/to/checkpoint.pt \
  model.grl_scale=<value>
```

Follow-on checkpoint-backed evaluation and probing were run with `runtime=single_gpu`, `experiment.eval_batches=5`, and `experiment.probe_batches=100`.

## Batch 2 Runs

| Run | `grl_scale` | Steps | Checkpoint |
| --- | --- | --- | --- |
| batch2-a | `0.0` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/unified_factorized__grl_0p0__inj_decoder_input.pt` |
| batch2-b | `0.1` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/unified_factorized__grl_0p1__inj_decoder_input.pt` |
| batch2-c | `1.0` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/unified_factorized__grl_1p0__inj_decoder_input.pt` |
| batch2-d | `2.0` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/unified_factorized__grl_2p0__inj_decoder_input.pt` |

## Batch 2 Notes

- All four runs completed without runtime failure.
- `grl_scale=0.0` and `0.1` left `z_c` and `z_a` nearly equally speaker-predictive.
- `grl_scale=1.0` and `2.0` both produced positive leakage gaps, so the factorized path started to align with the intended hypothesis in this batch.

## Batch 3

- Date: 2026-03-10
- Scope: factorized TTS conditioning injection ablation
- Status: completed
- Task/model: `unified_factorized`
- Fixed train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- Fixed TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Fixed train split: `train-clean-100`
- Fixed TTS split: `train-clean-100`
- Fixed trainer steps: `50`
- Fixed logging mode: `disabled`
- Fixed eval horizon: `experiment.eval_batches=5`
- Fixed probe horizon: `experiment.probe_batches=100`
- New checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch3_injection_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch3_injection_20260310/results_batch3.json`
- Reused exact-match baselines:
  - `grl_scale=1.0`, `tts_condition_injection=decoder_input` from Batch 2
  - `grl_scale=2.0`, `tts_condition_injection=decoder_input` from Batch 2

## Batch 3 Launch Pattern

The new runs used:

```bash
scripts/launch_train.sh \
  task=unified_factorized \
  data=unified_librispeech_libritts \
  model=unified_factorized \
  experiment=unified_ablation \
  trainer.max_steps=50 \
  logging=disabled \
  data.asr.dataset_root=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
  data.asr.split=train-clean-100 \
  data.tts.dataset_root=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
  data.tts.split=train-clean-100 \
  model.grl_scale=<value> \
  model.tts_condition_injection=post_trunk \
  experiment.checkpoint_path=/path/to/checkpoint.pt
```

Follow-on checkpoint-backed evaluation and probing were run with `runtime=single_gpu`, `experiment.eval_batches=5`, and `experiment.probe_batches=100`.

## Batch 3 Runs

| Run | Source | `grl_scale` | `tts_condition_injection` | Steps | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| batch3-a | reused from Batch 2 | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/unified_factorized__grl_1p0__inj_decoder_input.pt` |
| batch3-b | new | `1.0` | `post_trunk` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch3_injection_20260310/unified_factorized__grl_1p0__inj_post_trunk.pt` |
| batch3-c | reused from Batch 2 | `2.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch2_grl_20260310/unified_factorized__grl_2p0__inj_decoder_input.pt` |
| batch3-d | new | `2.0` | `post_trunk` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch3_injection_20260310/unified_factorized__grl_2p0__inj_post_trunk.pt` |

## Batch 3 Notes

- Both new `post_trunk` runs completed without runtime failure.
- `post_trunk` improved TTS mel reconstruction relative to `decoder_input` at `grl_scale=1.0`, but collapsed the factorization signal back to near-zero leakage gap.
- At `grl_scale=2.0`, `decoder_input` remained both more factorized and slightly better on TTS mel than `post_trunk`.

## Batch 4

- Date: 2026-03-10
- Scope: refreshed sharing-regime comparison with the validated factorized setting
- Status: completed
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Trainer steps: `50`
- Logging mode: `disabled`
- Fixed factorized overrides:
  - `model.grl_scale=1.0`
  - `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/results_batch4.json`

## Batch 4 Runs

| Run | Task | Model | `grl_scale` | `tts_condition_injection` | Steps | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| batch4-a | `unified_full_share` | `unified_full_share` | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/unified_full_share__grl_1p0__inj_decoder_input.pt` |
| batch4-b | `unified_shared_trunk` | `unified_shared_trunk` | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/unified_shared_trunk__grl_1p0__inj_decoder_input.pt` |
| batch4-c | `unified_factorized` | `unified_factorized` | `1.0` | `decoder_input` | `50` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/unified_factorized__grl_1p0__inj_decoder_input.pt` |

## Batch 4 Notes

- All three refreshed runs completed without runtime failure.
- The refreshed factorized run improved surface losses relative to the older Batch 1 factorized row, but its probe outcome regressed:
  - older Batch 1 factorized leakage gap: `-0.065`
  - Batch 2 factorized at the same settings: `0.305`
  - refreshed Batch 4 factorized leakage gap: `-0.020`
- This indicates the factorized result is not yet stable enough to treat as a settled win on the main hypothesis.

## Batch 5

- Date: 2026-03-10
- Scope: seed-stability confirmation on the strongest remaining candidates
- Status: completed
- Explicit seeds: `1337`, `2026`, `31415`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Trainer steps: `50`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Configs:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=1.0`, `model.tts_condition_injection=decoder_input`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/results_batch5.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/summary_batch5.json`

## Batch 5 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch5-a | `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_shared_trunk__seed_1337.pt` |
| batch5-b | `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_shared_trunk__seed_2026.pt` |
| batch5-c | `unified_shared_trunk` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_shared_trunk__seed_31415.pt` |
| batch5-d | `unified_factorized grl=1.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_1p0__seed_1337.pt` |
| batch5-e | `unified_factorized grl=1.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_1p0__seed_2026.pt` |
| batch5-f | `unified_factorized grl=1.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_1p0__seed_31415.pt` |
| batch5-g | `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_2p0__seed_1337.pt` |
| batch5-h | `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_2p0__seed_2026.pt` |
| batch5-i | `unified_factorized grl=2.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_2p0__seed_31415.pt` |

## Batch 5 Notes

- All nine seeded runs completed without runtime failure.
- The seed study is meaningful because the unified task path now consumes `cfg.seed` and passes it into model initialization and distributed sampling.
- Leakage-gap sign was not stable for either factorized setting:
  - `grl_scale=1.0`: `1` positive run, `2` non-positive runs
  - `grl_scale=2.0`: `1` positive run, `2` non-positive runs
- At this `50`-step budget, factorization behavior is dominated by run-to-run variance rather than cleanly reproducible separation.

## Batch 6

- Date: 2026-03-10
- Scope: longer-budget confirmation without adding a new ablation axis
- Status: completed
- Medium-length budget: `trainer.max_steps=200`
- Explicit seeds: `1337`, `31415`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Configs:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=1.0`, `model.tts_condition_injection=decoder_input`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/results_batch6.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/summary_batch6.json`

## Batch 6 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch6-a | `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_shared_trunk__seed_1337.pt` |
| batch6-b | `unified_shared_trunk` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_shared_trunk__seed_31415.pt` |
| batch6-c | `unified_factorized grl=1.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_1p0__seed_1337.pt` |
| batch6-d | `unified_factorized grl=1.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_1p0__seed_31415.pt` |
| batch6-e | `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_2p0__seed_1337.pt` |
| batch6-f | `unified_factorized grl=2.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_2p0__seed_31415.pt` |

## Batch 6 Notes

- All six longer-budget runs completed without runtime failure.
- Leakage-gap stability improved relative to the `50`-step seed batch.
- `grl_scale=1.0` is still mixed at `200` steps:
  - `1` positive run, `1` negative run
- `grl_scale=2.0` is now consistently positive across both tested seeds:
  - `2` positive runs, `0` non-positive runs
- This is the first batch where a factorized setting shows a repeatable positive leakage gap across multiple seeds.

## Batch 7

- Date: 2026-03-10
- Scope: final third-seed confirmation for the current best factorized setting
- Status: completed
- Training budget: `trainer.max_steps=200`
- Additional explicit seed: `2026`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Configs:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310/results_batch7.json`
- Structured combined 200-step summary: `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310/summary_batch7_combined_200step.json`

## Batch 7 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch7-a | `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310/unified_shared_trunk__seed_2026.pt` |
| batch7-b | `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310/unified_factorized_grl_2p0__seed_2026.pt` |

## Batch 7 Notes

- Both third-seed confirmation runs completed without runtime failure.
- The additional factorized run stayed positive on leakage gap, so the current best factorized setting is now positive on all tested `200`-step seeds.
- Combined over the three available `200`-step seeds:
  - `unified_factorized grl=2.0`: `3` positive leakage-gap runs, `0` non-positive runs
  - `unified_shared_trunk`: remains the control with no acoustic-private latent and no leakage-gap metric

## Batch 8

- Date: 2026-03-10
- Scope: larger-budget head-to-head comparison
- Status: completed
- Larger budget: `trainer.max_steps=500`
- Explicit seeds: `1337`, `2026`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Configs:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/results_batch8.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/summary_batch8.json`

## Batch 8 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch8-a | `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_shared_trunk__seed_1337.pt` |
| batch8-b | `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_shared_trunk__seed_2026.pt` |
| batch8-c | `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt` |
| batch8-d | `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_factorized_grl_2p0__seed_2026.pt` |

## Batch 8 Notes

- All four larger-budget runs completed without runtime failure.
- The factorized configuration kept a positive leakage gap on both tested `500`-step seeds.
- At this larger budget, factorized still leads on ASR CTC and slightly on TTS mel, while keeping `z_c` markedly less speaker-predictive than the shared-trunk control.
- `WER` and `CER` remain saturated, so the more meaningful task-side comparison is still CTC loss plus TTS mel reconstruction rather than discrete-error metrics.

## Batch 9

- Date: 2026-03-10
- Scope: next larger-budget head-to-head comparison
- Status: completed
- Larger budget: `trainer.max_steps=1000`
- Explicit seeds: `1337`, `2026`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Configs:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/results_batch9.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/summary_batch9.json`

## Batch 9 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch9-a | `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_1337.pt` |
| batch9-b | `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_2026.pt` |
| batch9-c | `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt` |
| batch9-d | `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_factorized_grl_2p0__seed_2026.pt` |

## Batch 9 Notes

- All four `1000`-step runs completed without runtime failure.
- Task-side losses continued to favor the factorized model.
- The representation result regressed relative to the `500`-step batch:
  - factorized leakage gap was positive on only `1` of `2` seeds
  - combined leakage-gap mean turned negative: `-0.045 ± 0.071`
- So the larger budget improved ASR/TTS losses but did not preserve a stable factorized separation signal.

## Batch 10

- Date: 2026-03-10
- Scope: additional `500`-step seed plus representation-regression review
- Status: completed
- Training budget: `trainer.max_steps=500`
- Added explicit seed: `31415`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Configs:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/results_batch10.json`
- Structured combined 500-step summary: `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/summary_batch10_combined_500step.json`
- Representation-regression review: `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/representation_regression_review.json`

## Batch 10 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch10-a | `unified_shared_trunk` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/unified_shared_trunk__seed_31415.pt` |
| batch10-b | `unified_factorized grl=2.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/unified_factorized_grl_2p0__seed_31415.pt` |

## Batch 10 Notes

- Both added `500`-step runs completed without runtime failure.
- The updated `500`-step factorized aggregate is positive on all `3 / 3` seeds:
  - mean leakage gap: `0.022 ± 0.012`
- The checkpoint review shows the representation gap is strongest around the mid-training regime and then degrades later.
- The clearest regression pattern from `500` to `1000` is:
  - `z_c` speaker predictiveness rises
  - `z_a` speaker predictiveness does not keep increasing and can weaken
  - GRL-side speaker loss rises while F0 auxiliary loss collapses sharply

## Batch 11

- Date: 2026-03-10
- Scope: minimal staged-training continuation
- Status: completed
- Model: `unified_factorized`
- Fixed settings:
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - base seed: `1337`
  - total target budget: `1000` steps
- Staged schedule:
  - resume from the validated `500`-step checkpoint `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt`
  - continue for another `500` steps
  - `trainer.shared_grad_scale=0.1` on the shared/content path
  - task heads and acoustic supervision paths left at full rate
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch11_staged_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch11_staged_20260310/results_batch11.json`
- Loss breakdown cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch11_staged_20260310/loss_breakdown_batch11.json`

## Batch 11 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch11-a | `unified_factorized grl=2.0 staged` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch11_staged_20260310/unified_factorized_grl_2p0__seed_1337__staged.pt` |

## Batch 11 Notes

- The staged continuation completed without runtime failure.
- Relative to the plain `1000`-step joint run at the same seed, staged training restored a positive leakage gap and improved the TTS mel metric.
- The staged loss breakdown suggests the acoustic side remains more active than in plain late joint training:
  - staged `speaker_cls` is higher than the plain `1000`-step joint seed-matched run
  - staged `speaker_adv` is far lower than the plain `1000`-step joint seed-matched run
  - staged `f0_aux` stays low, but the latent separation recovers instead of collapsing

## Batch 12

- Date: 2026-03-10
- Scope: main staged head-to-head comparison
- Status: completed
- Shared-trunk protocol:
  - reuse the strongest joint `1000`-step shared-trunk checkpoints from Batch 9
- Factorized protocol:
  - `experiment=unified_staged`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - staged continuation from the validated `500`-step checkpoints for seeds `1337` and `2026`
- Total budget: `1000` steps
- Explicit seeds: `1337`, `2026`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- New staged config leaf: `/data0/determined/users/andywu/workplace/configs/experiment/unified_staged.yaml`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch12_main_staged_20260310`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch12_main_staged_20260310/results_batch12.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch12_main_staged_20260310/summary_batch12.json`

## Batch 12 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch12-a | `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_1337.pt` |
| batch12-b | `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_2026.pt` |
| batch12-c | `unified_factorized grl=2.0 staged` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch12_main_staged_20260310/unified_factorized_grl_2p0__seed_1337__staged.pt` |
| batch12-d | `unified_factorized grl=2.0 staged` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch12_main_staged_20260310/unified_factorized_grl_2p0__seed_2026__staged.pt` |

## Batch 12 Notes

- The clean staged experiment leaf is now the explicit protocol surface for the factorized arm, replacing ad-hoc late-training overrides.
- The staged factorized model improves the mean proxy metrics over the strongest shared-trunk baseline:
  - ASR CTC: `2.895 ± 0.025` vs `3.434 ± 0.042`
  - TTS Mel L1: `3.254 ± 0.077` vs `3.360 ± 0.152`
  - `z_c` probe accuracy: `0.407 ± 0.124` vs `0.672 ± 0.124`
- The main-hypothesis signal is better on average than the plain `1000`-step joint factorized run:
  - staged leakage gap: `0.045 ± 0.184`
  - plain joint leakage gap at the same total budget: `-0.045 ± 0.071`
- But staged factorized is not yet a clean `2 / 2` win on the separation sign:
  - seed `1337`: leakage gap `+0.175`
  - seed `2026`: leakage gap `-0.085`
- So the staged protocol is directionally stronger than plain joint continuation, but still needs one more seed at the same budget before it can be treated as the stable main paper row.

## Batch 13

- Date: 2026-03-10
- Scope: final extra staged-seed confirmation at the same total budget
- Status: completed
- Model: `unified_factorized`
- Fixed settings:
  - `experiment=unified_staged`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - total target budget: `1000` steps
- Added explicit seed: `31415`
- Resume source checkpoint: `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/unified_factorized_grl_2p0__seed_31415.pt`
- Staged continuation checkpoint: `/data0/determined/users/andywu/workplace/outputs/ablation_batch13_staged_seed3_20260310/unified_factorized_grl_2p0__seed_31415__staged.pt`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Single-run result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch13_staged_seed3_20260310/results_batch13_single.json`
- Combined staged result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch13_staged_seed3_20260310/results_batch13_combined_staged.json`
- Combined staged summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch13_staged_seed3_20260310/summary_batch13_combined_staged.json`

## Batch 13 Run

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch13-a | `unified_factorized grl=2.0 staged` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch13_staged_seed3_20260310/unified_factorized_grl_2p0__seed_31415__staged.pt` |

## Batch 13 Notes

- The added staged seed is positive on the separation metric:
  - `z_c` probe acc: `0.380`
  - `z_a` probe acc: `0.475`
  - leakage gap: `+0.095`
- The updated staged aggregate over all available seeds is:
  - train loss: `3.228 ± 0.204`
  - ASR CTC: `2.891 ± 0.019`
  - WER: `1.000 ± 0.000`
  - CER: `1.000 ± 0.000`
  - TTS Mel L1: `3.234 ± 0.064`
  - `z_c` probe acc: `0.398 ± 0.089`
  - `z_a` probe acc: `0.460 ± 0.044`
  - leakage gap: `0.062 ± 0.133`
- The staged leakage gap is now positive on `2 / 3` seeds, not `3 / 3`.
- So staged training remains the best current factorized protocol, but the representation result is still not stable enough to treat as a finished main-table row.

## Batch 14

- Date: 2026-03-11
- Scope: minimal staged-phase loss reweighting batch
- Status: completed
- Model: `unified_factorized`
- Fixed settings:
  - `experiment=unified_staged`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - staged continuation budget: `500` additional steps to the same `1000`-step total budget
- Explicit seeds: `1337`, `2026`
- Staged-phase weight grid:
  - control: `zc_speaker_adv_loss_weight=1.0`, `za_speaker_cls_loss_weight=1.0`
  - moderate: `zc_speaker_adv_loss_weight=0.5`, `za_speaker_cls_loss_weight=1.5`
  - strong: `zc_speaker_adv_loss_weight=0.25`, `za_speaker_cls_loss_weight=2.0`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/results_batch14.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/summary_batch14.json`

## Batch 14 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch14-a | `control` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/unified_factorized__control__seed_1337__staged.pt` |
| batch14-b | `control` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/unified_factorized__control__seed_2026__staged.pt` |
| batch14-c | `moderate` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/unified_factorized__moderate__seed_1337__staged.pt` |
| batch14-d | `moderate` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/unified_factorized__moderate__seed_2026__staged.pt` |
| batch14-e | `strong` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/unified_factorized__strong__seed_1337__staged.pt` |
| batch14-f | `strong` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch14_reweight_20260311/unified_factorized__strong__seed_2026__staged.pt` |

## Batch 14 Notes

- The moderate rebalance is the best of the three tested settings on the mean leakage-gap metric:
  - control: `-0.043 ± 0.081`
  - moderate: `0.040 ± 0.163`
  - strong: `-0.053 ± 0.110`
- But none of the three settings is stable across both seeds:
  - control: `1 / 2` positive
  - moderate: `1 / 2` positive
  - strong: `1 / 2` positive
- Surface metrics remain almost unchanged across the whole grid:
  - ASR CTC stays near `2.895`
  - TTS Mel L1 stays near `3.254`
- The main effect of reweighting is on the probe behavior:
  - moderate reduces mean `z_c` speaker predictiveness the most
  - strong over-corrects and regresses the mean leakage-gap again
- So static staged-phase reweighting helps directionally, but does not yet make the representation result stable enough for the main table.

## Batch 15

- Date: 2026-03-11
- Scope: late-phase weight-ramp comparison
- Status: completed
- Model: `unified_factorized`
- Fixed settings:
  - `experiment=unified_staged`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - staged continuation budget: `500` additional steps to the same `1000`-step total budget
- Explicit seeds: `1337`, `2026`
- Compared schedules:
  - control: `1.0 / 1.0`
  - static moderate: `0.5 / 1.5`
  - ramped moderate: `1.0 / 1.0 -> 0.5 / 1.5`
- Train data root: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
- TTS data root: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Train split: `train-clean-100`
- TTS split: `train-clean-100`
- Logging mode: `disabled`
- Eval horizon: `experiment.eval_batches=5`
- Probe horizon: `experiment.probe_batches=100`
- Checkpoint root: `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311`
- Structured result cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/results_batch15.json`
- Structured summary cache: `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/summary_batch15.json`

## Batch 15 Runs

| Run | Config | Seed | Checkpoint |
| --- | --- | --- | --- |
| batch15-a | `control` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__control__seed_1337__staged.pt` |
| batch15-b | `control` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__control__seed_2026__staged.pt` |
| batch15-c | `static_moderate` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__static_moderate__seed_1337__staged.pt` |
| batch15-d | `static_moderate` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__static_moderate__seed_2026__staged.pt` |
| batch15-e | `ramped_moderate` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt` |
| batch15-f | `ramped_moderate` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_2026__staged.pt` |

## Batch 15 Notes

- The ramped schedule is the first late-phase weighting variant that is positive on leakage gap for both tested seeds:
  - control: `0 / 2` positive
  - static moderate: `0 / 2` positive
  - ramped moderate: `2 / 2` positive
- Mean leakage-gap comparison:
  - control: `-0.078 ± 0.039`
  - static moderate: `-0.055 ± 0.014`
  - ramped moderate: `0.047 ± 0.004`
- The ramped schedule also lowers mean `z_c` speaker predictiveness the most while keeping `z_a` slightly higher:
  - control `z_c`: `0.537`
  - static moderate `z_c`: `0.537`
  - ramped moderate `z_c`: `0.422`
- Task-side metrics remain essentially unchanged across the three schedules, so the improvement is representational rather than a task-loss trade.
- This is the first batch where the late-phase weighting revision looks stable enough to support the factorized hypothesis at the tested budget.

## Main Candidate

- Date: 2026-03-11
- Decision: adopt the ramped-moderate staged factorized protocol as the default factorized arm
- Default factorized experiment surface:
  - `experiment=unified_staged`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - late-phase weights now default to `1.0 -> 0.5` for `z_c` adversarial and `1.0 -> 1.5` for `z_a` speaker classification
- Main comparison candidate:
  - shared-trunk baseline from `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/summary_batch9.json`
  - ramped factorized row from `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/summary_batch15.json`

## Data Scope Clarification

- The main comparison runs use the raw dataset roots under:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Exact configured splits:
  - LibriSpeech: `train-clean-100`
  - LibriTTS: `train-clean-100`
- Full selected split sizes as scanned by the current loaders:
  - LibriSpeech `train-clean-100`: `28,539` utterances
  - LibriTTS `train-clean-100`: `33,232` utterances
- Practical interpretation of the reported main results:
  - training is run against the full configured split roots with shuffled dataloaders
  - checkpoint-backed evaluation and probing rebuild from the same active data config, so the current reported eval/probe metrics also come from `train-clean-100`, not a separate held-out dev/test split
  - the staged main factorized row uses an equivalent `1000` total unified-step budget, which under alternating ASR/TTS scheduling and batch size `2` is about `500` ASR updates and `500` TTS updates, or about `1,000` seen examples from each corpus
  - evaluation is subset-limited: `experiment.eval_batches=5` with batch size `2`, so the current table uses `10` deterministic examples per task
  - probing is subset-limited: `experiment.probe_batches=100` with batch size `2`, so the current probe table uses `200` ASR examples
- Therefore the right label is:
  - short-budget partial-pass training on full configured `train-clean-100` roots, with subset-limited eval/probe
  - not converged full-dataset training
  - not static subset-only training

## ASR Metric Maturity Review

- The current WER/CER saturation is not primarily a scorer bug, but the two main comparison rows fail in different ways.
- On the staged-ramped factorized checkpoints:
  - greedy decode produces empty strings while references are full sentences
  - mean blank argmax rate: `1.000`
  - mean blank probability mass: `0.861`
  - greedy non-empty hypothesis rate: `0.000`
- On the shared-trunk checkpoints:
  - greedy decode is not blank-dominant
  - mean blank argmax rate: `0.000`
  - mean blank probability mass: `0.005`
  - greedy non-empty hypothesis rate: `1.000`, but those hypotheses are degenerate single-space outputs
- The greedy CTC decode path itself is straightforward and not obviously incorrect:
  - blank token is the configured CTC blank
  - repeated non-blank tokens are collapsed
  - special tokens are stripped at decode time
- So the shortest path forward is not to redesign WER/CER scoring.
- The paper should treat `ASR CTC + probe metrics` as the main evidence for the current unified comparison and explicitly mark `WER/CER` as undertrained short-budget metrics on full configured roots with subset-limited evaluation.
- The smallest next ASR-maturity action is a small ASR-focused continuation pass from the winning staged-ramped checkpoint:
  - keep the factorized sharing protocol fixed
  - continue from the existing checkpoint rather than opening a new sweep
  - evaluate with greedy plus small beam-search decode, while logging blank-rate and non-empty-hypothesis rate by default on the same fixed evaluation slice

## ASR Eval Maturity Pass

- Date: 2026-03-11
- Scope: checkpoint-only ASR decode review on the main comparison checkpoints
- Status: completed
- Checkpoints:
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_1337.pt`
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_2026.pt`
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt`
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_2026__staged.pt`
- Structured review cache: `/data0/determined/users/andywu/workplace/outputs/asr_eval_maturity_20260311/main_checkpoint_decode_review.json`

## ASR Eval Maturity Findings

- Shared-trunk decode behavior:
  - mean blank argmax rate: `0.000`
  - mean blank probability mass: `0.005`
  - greedy non-empty hypothesis rate: `1.000`
  - beam non-empty hypothesis rate: `1.000`
  - greedy WER: `1.000`
  - beam WER: `1.000`
  - greedy CER: `0.996`
  - beam CER: `0.931`
  - sample outputs are mostly single spaces under greedy decode and repetitive `e`-heavy strings under beam decode
- Staged-ramped factorized decode behavior:
  - mean blank argmax rate: `1.000`
  - mean blank probability mass: `0.861`
  - greedy non-empty hypothesis rate: `0.000`
  - beam non-empty hypothesis rate: `1.000`
  - greedy WER: `1.000`
  - beam WER: `1.000`
  - greedy CER: `1.000`
  - beam CER: `0.990`
  - sample outputs remain mostly runs of spaces under beam decode
- Conclusion:
  - the CTC decode path is not fundamentally broken
  - the current checkpoints are still too degenerate for mature WER/CER reporting
  - `CTC + probe metrics` remain the right evidence for the present paper draft

## Larger-Data ASR Continuation

- Date: 2026-03-11
- Scope: one larger-data continuation from the current winning staged-ramped factorized checkpoint, aimed at ASR decode maturity without changing the factorized mechanism
- Status: completed
- Source checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt`
- Continued checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/unified_factorized__ramped_moderate__seed_1337__large_continue.pt`
- Training config:
  - `task=unified_factorized`
  - `data=unified_librispeech_large_libritts_large`
  - `model=unified_factorized`
  - `experiment=unified_staged`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - default staged-ramped late-phase weighting preserved
- Larger-data train roots:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Larger-data train splits:
  - `train-clean-100`
  - `train-clean-360`
  - `train-other-500`
- Practical continuation setting:
  - because the resumed checkpoint still has `512`-way speaker heads, this is a speaker-capped larger-data continuation rather than a true full-split continuation
  - effective LibriSpeech continuation subset: `61,014` utterances across `512` speakers
  - effective LibriTTS continuation subset: `69,933` utterances across `512` speakers
  - additional continuation budget: `500` unified steps
  - resulting total checkpoint step: `1500`
  - effective continuation updates: `250` ASR steps and `250` TTS steps
- Clean-100 comparison protocol:
  - to avoid conflating result types, the continuation checkpoint was evaluated and probed back on the original `train-clean-100` mechanism slice
  - clean-100 comparison cache: `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/clean100_comparison.json`
  - decode sample cache: `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/decode_samples_clean100.json`

## Larger-Data ASR Continuation Launch

```bash
cp \
  /data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt \
  /data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/unified_factorized__ramped_moderate__seed_1337__large_continue.pt

scripts/launch_train.sh \
  task=unified_factorized \
  data=unified_librispeech_large_libritts_large \
  model=unified_factorized \
  experiment=unified_staged \
  logging=disabled \
  seed=1337 \
  trainer.max_steps=500 \
  data.asr.dataset_root=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
  data.tts.dataset_root=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
  model.grl_scale=2.0 \
  model.tts_condition_injection=decoder_input \
  experiment.checkpoint_path=/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/unified_factorized__ramped_moderate__seed_1337__large_continue.pt
```

## Larger-Data ASR Continuation Findings

- Clean-100 baseline checkpoint versus larger-data continuation, both evaluated on the same clean-100 slice:
  - ASR CTC: `2.913 -> 2.933`
  - greedy WER: `1.000 -> 1.000`
  - greedy CER: `1.000 -> 1.000`
  - beam CER: `0.994 -> 0.965`
  - blank argmax rate: `1.000 -> 1.000`
  - blank probability mass: `0.870 -> 0.879`
  - greedy non-empty rate: `0.000 -> 0.000`
  - TTS Mel L1: `3.200 -> 3.183`
  - `z_c` probe accuracy: `0.440 -> 0.810`
  - `z_a` probe accuracy: `0.490 -> 0.880`
  - leakage gap: `0.050 -> 0.070`
- Interpretation:
  - greedy ASR decode remains fully blank-dominant
  - beam decode becomes slightly less degenerate, but still does not yield usable WER
  - the continuation therefore improves ASR maturity only marginally
  - the positive leakage-gap result is preserved, but absolute `z_c` invariance degrades sharply on the original clean-100 probe slice
- Result-type separation:
  - the main mechanism table remains the clean-100 short-budget result
  - this larger-data continuation is an ASR-maturity side pass and should not replace the main factorized comparison row
- Smallest next step:
  - do one short ASR-side focused continuation from the larger-data checkpoint, with the current blank-rate, non-empty-hypothesis, greedy, and beam logging kept on the fixed clean-100 comparison slice

## ASR-Focused Clean-100 Extension

- Date: 2026-03-11
- Scope: one narrow ASR-focused continuation from the current winning clean-100 staged-ramped factorized checkpoint
- Status: completed
- Result-type separation:
  - the main mechanism table remains the clean-100 short-budget staged-ramped result
  - this run is a separate ASR-maturity extension and should not replace the main factorized paper row
- Source checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt`
- Extension checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/unified_factorized__ramped_moderate__seed_1337__asr_extension.pt`
- Training config:
  - `task=unified_factorized`
  - `data=unified_librispeech_libritts`
  - `model=unified_factorized`
  - `experiment=unified_asr_extension`
  - `model.grl_scale=2.0`
  - `model.tts_condition_injection=decoder_input`
  - staged training and ramped late-phase weighting preserved
- Data roots:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Active splits:
  - LibriSpeech: `train-clean-100`
  - LibriTTS: `train-clean-100`
- Practical setting:
  - this is still full configured clean-100-root training, but only a short resumed partial-pass continuation rather than a converged full-dataset run
  - additional continuation budget: `500` unified steps
  - resulting total checkpoint step: `1500`
  - multitask schedule: `3` ASR steps for every `1` TTS step
  - effective continuation updates: `375` ASR and `125` TTS
  - continuation learning rate: `5e-4`
- Structured comparison cache:
  - `/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/clean100_extension_comparison.json`
- Decode sample cache:
  - `/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/decode_samples_clean100.json`

## ASR-Focused Clean-100 Launch

```bash
cp \
  /data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt \
  /data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/unified_factorized__ramped_moderate__seed_1337__asr_extension.pt

scripts/launch_train.sh \
  task=unified_factorized \
  data=unified_librispeech_libritts \
  model=unified_factorized \
  experiment=unified_asr_extension \
  logging=disabled \
  seed=1337 \
  trainer.max_steps=500 \
  +trainer.learning_rate=5e-4 \
  data.asr.dataset_root=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
  data.asr.split=train-clean-100 \
  data.tts.dataset_root=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
  data.tts.split=train-clean-100 \
  model.grl_scale=2.0 \
  model.tts_condition_injection=decoder_input \
  experiment.checkpoint_path=/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/unified_factorized__ramped_moderate__seed_1337__asr_extension.pt
```

## ASR-Focused Clean-100 Findings

- Compared with the main clean-100 staged-ramped checkpoint on the same clean-100 eval/probe slice:
  - ASR CTC: `2.913 -> 2.899`
  - blank argmax rate: `1.000 -> 1.000`
  - blank probability mass: `0.870 -> 0.868`
  - greedy non-empty rate: `0.000 -> 0.000`
  - beam non-empty rate: `1.000 -> 1.000`
  - greedy WER: `1.000 -> 1.000`
  - greedy CER: `1.000 -> 1.000`
  - beam WER: `1.000 -> 1.000`
  - beam CER: `0.994 -> 0.985`
  - TTS Mel L1: `3.200 -> 3.225`
  - `z_c` probe accuracy: `0.440 -> 0.515`
  - `z_a` probe accuracy: `0.490 -> 0.420`
  - leakage gap: `0.050 -> -0.095`
- Interpretation:
  - ASR decode becomes only slightly less degenerate on the beam path, with sample outputs moving from pure spaces to short `t...` strings
  - greedy decode remains blank-dominant and empty
  - discrete ASR error metrics are still not informative enough for the main paper table
  - factorization weakens rather than improves under this narrow ASR-focused continuation
- Paper-facing status:
  - keep the clean-100 staged-ramped result as the main mechanism row
  - include this run only as a supplementary ASR-maturity extension if needed
  - do not merge it into the main mechanism comparison

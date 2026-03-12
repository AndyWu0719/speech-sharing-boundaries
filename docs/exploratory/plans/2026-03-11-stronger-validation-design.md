# Exploratory Artifact

This design document is retained as exploratory evidence from the previous factorized-first direction.

- It is not deleted.
- It is not the current source of truth.
- Its protocol choices may be revisited only after a usable unified baseline exists.

# Phase-2 Stronger Validation Design

## Summary

- `PLAN.md` remains the Phase-1 mechanism-validation master plan.
- This document is the Phase-2 NeurIPS-strengthening source of truth for larger-scale, from-scratch validation.
- The main comparison is only:
  - `unified_shared_trunk`
  - `unified_factorized` with:
    - `model.grl_scale=2.0`
    - `model.tts_condition_injection=decoder_input`
    - staged training
    - late-phase ramped weighting

## Exact Data And Eval Protocol

- Training is from scratch for both arms.
- Training roots:
  - LibriSpeech: `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
  - LibriTTS: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- Exact training splits:
  - LibriSpeech: `train-clean-100`, `train-clean-360`, `train-other-500`
  - LibriTTS: `train-clean-100`, `train-clean-360`, `train-other-500`
- Exact training scale:
  - LibriSpeech full train: `281,241` utterances, `2,338` speakers
  - LibriTTS full train: `354,729` utterances, `2,311` speakers
- Speaker coverage:
  - full coverage
  - `data.asr.max_speakers=null`
  - `data.tts.max_speakers=null`
  - `model.num_speakers=2338`
- Batch size:
  - `2` per GPU per task loader
  - effective global batch = `4` on GPUs `2,3`
- Effective ASR/TTS sampling ratio:
  - `1:1`
  - alternating schedule
- Shared-trunk control:
  - `10000` total unified steps, joint from scratch
  - effective updates: `5000` ASR + `5000` TTS
- Factorized main arm:
  - phase 1 warmup: `5000` joint steps from scratch
  - phase 2 staged: `5000` resumed staged steps with ramped late-phase weights
  - effective total updates: `5000` ASR + `5000` TTS
- Held-out evaluation roots:
  - LibriSpeech: `/data0/determined/users/andywu/data/raw/LibriSpeech/dev`
  - LibriTTS: `/data0/determined/users/andywu/data/raw/LibriTTS_R/dev`
- Held-out evaluation protocol:
  - ASR held-out split: LibriSpeech `dev-clean`
  - TTS held-out validation slice: LibriTTS `dev-clean`
  - held-out probe slice: LibriSpeech `dev-clean`
  - `experiment.eval_batches=0`
  - `experiment.probe_batches=0`
  - `asr_beam_size=4`

## Minimum Success Criteria

- Successful scale-up of the main hypothesis:
  - on held-out `dev-clean`, factorized keeps `speaker_leakage_gap > 0`
  - target threshold for a usable win: held-out `speaker_leakage_gap >= 0.03`
  - factorized `z_c` held-out probe accuracy is at least `0.10` lower than shared-trunk primary-latent speaker-probe accuracy
  - factorized task losses remain within `10%` relative of shared-trunk on held-out ASR CTC and TTS Mel L1
- ASR decode maturity threshold before treating WER/CER as paper-informative:
  - `asr_greedy_non_empty_rate >= 0.95`
  - `asr_blank_argmax_rate <= 0.20`
  - `asr_blank_probability_mass <= 0.50`
  - `asr_beam_cer < 0.90`
  - if these fail, `WER/CER` remain diagnostic only
- Representation evidence that must still hold on held-out data:
  - `za_probe_accuracy > zc_probe_accuracy`
  - positive held-out leakage gap
  - factorized `z_c` remains materially less speaker-predictive than shared-trunk shared latent

## First Batch To Run

- Keep the first batch tight: only seed `1337`.
- Batch contents:
  1. `unified_shared_trunk`, seed `1337`, from scratch, `10000` joint steps
  2. `unified_factorized`, seed `1337`, from scratch, `5000` joint warmup steps
  3. `unified_factorized`, seed `1337`, staged continuation for `5000` more steps
  4. held-out eval for both final checkpoints on `dev-clean`
  5. held-out probe for both final checkpoints on `dev-clean`
- Promotion rule:
  - only after the seed-`1337` pair completes and the outputs are coherent, run seed `2026`
  - do not add new ablation axes before the two-model larger-scale comparison is read out

## Expected Risks

- Full-speaker from-scratch training may still be under-trained at `10000` steps relative to corpus size.
- Full coverage increases speaker-head size and may slow or weaken the factorized arm.
- Held-out `dev-clean` may not preserve the train-slice probe trend.
- The current code still uses corpus-local speaker ID spaces rather than aligned cross-corpus identities.
- Full-split held-out eval/probe costs more wall-clock than the Phase-1 subset-limited protocol.

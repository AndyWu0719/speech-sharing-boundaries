#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
checkpoint_root="${CHECKPOINT_ROOT:-${script_dir}/../outputs/phase2b_recipe_revision_20260311}"
mkdir -p "${checkpoint_root}"
log_root="${checkpoint_root}/logs"
mkdir -p "${log_root}"

seed="${SEED:-1337}"
factorized_warmup_steps="${FACTORIZED_WARMUP_STEPS:-5000}"
factorized_staged_steps="${FACTORIZED_STAGED_STEPS:-5000}"
num_speakers="${MODEL_NUM_SPEAKERS:-2338}"

train_asr_root="${TRAIN_ASR_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/train}"
train_tts_root="${TRAIN_TTS_ROOT:-/data0/determined/users/andywu/data/raw/LibriTTS_R/train}"
heldout_asr_root="${HELDOUT_ASR_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/dev}"
heldout_tts_root="${HELDOUT_TTS_ROOT:-/data0/determined/users/andywu/data/raw/LibriTTS_R/dev}"

shared_trunk_control_checkpoint="${SHARED_TRUNK_CONTROL_CHECKPOINT:-${script_dir}/../outputs/phase2_stronger_validation_20260311/unified_shared_trunk__seed_${seed}__fulltrain.pt}"
skip_control_refresh="${SKIP_CONTROL_REFRESH:-0}"

common_train_args=(
  data=unified_librispeech_fulltrain_libritts_fulltrain
  data.asr.dataset_root="${train_asr_root}"
  data.tts.dataset_root="${train_tts_root}"
  seed="${seed}"
  model.num_speakers="${num_speakers}"
)

common_eval_args=(
  data=unified_librispeech_devclean_libritts_devclean
  data.asr.dataset_root="${heldout_asr_root}"
  data.tts.dataset_root="${heldout_tts_root}"
  runtime=single_gpu
  seed="${seed}"
  model.num_speakers="${num_speakers}"
)

if [[ "${skip_control_refresh}" != "1" ]]; then
  NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
    task=unified_shared_trunk \
    model=unified_shared_trunk \
    experiment=unified_stronger_joint \
    experiment.checkpoint_path="${shared_trunk_control_checkpoint}" \
    model.tts_condition_injection=decoder_input \
    "${common_eval_args[@]}" \
    "$@" | tee "${log_root}/shared_trunk__seed_${seed}__eval.txt"

  NPROC_PER_NODE=1 "${script_dir}/run_probes.sh" \
    task=unified_shared_trunk \
    model=unified_shared_trunk \
    experiment=unified_stronger_joint \
    experiment.checkpoint_path="${shared_trunk_control_checkpoint}" \
    model.tts_condition_injection=decoder_input \
    "${common_eval_args[@]}" \
    "$@" | tee "${log_root}/shared_trunk__seed_${seed}__probe.txt"
fi

run_factorized_variant() {
  local variant_name="${1:?expected variant name}"
  local asr_ctc_loss_weight="${2:?expected asr ctc loss weight}"
  shift 2

  local warmup_checkpoint="${checkpoint_root}/unified_factorized__${variant_name}__seed_${seed}__warmup.pt"
  local staged_checkpoint="${checkpoint_root}/unified_factorized__${variant_name}__seed_${seed}__staged.pt"

  "${script_dir}/launch_train.sh" \
    task=unified_factorized \
    model=unified_factorized \
    experiment=unified_stronger_asr_favor_joint \
    trainer.max_steps="${factorized_warmup_steps}" \
    experiment.checkpoint_path="${warmup_checkpoint}" \
    experiment.asr_ctc_loss_weight="${asr_ctc_loss_weight}" \
    model.grl_scale=2.0 \
    model.tts_condition_injection=decoder_input \
    "${common_train_args[@]}" \
    "$@"

  cp "${warmup_checkpoint}" "${staged_checkpoint}"

  "${script_dir}/launch_train.sh" \
    task=unified_factorized \
    model=unified_factorized \
    experiment=unified_stronger_asr_favor_staged \
    trainer.max_steps="${factorized_staged_steps}" \
    experiment.checkpoint_path="${staged_checkpoint}" \
    experiment.asr_ctc_loss_weight="${asr_ctc_loss_weight}" \
    model.grl_scale=2.0 \
    model.tts_condition_injection=decoder_input \
    "${common_train_args[@]}" \
    "$@"

  NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
    task=unified_factorized \
    model=unified_factorized \
    experiment=unified_stronger_asr_favor_staged \
    experiment.checkpoint_path="${staged_checkpoint}" \
    experiment.asr_ctc_loss_weight="${asr_ctc_loss_weight}" \
    model.grl_scale=2.0 \
    model.tts_condition_injection=decoder_input \
    "${common_eval_args[@]}" \
    "$@" | tee "${log_root}/unified_factorized__${variant_name}__seed_${seed}__eval.txt"

  NPROC_PER_NODE=1 "${script_dir}/run_probes.sh" \
    task=unified_factorized \
    model=unified_factorized \
    experiment=unified_stronger_asr_favor_staged \
    experiment.checkpoint_path="${staged_checkpoint}" \
    experiment.asr_ctc_loss_weight="${asr_ctc_loss_weight}" \
    model.grl_scale=2.0 \
    model.tts_condition_injection=decoder_input \
    "${common_eval_args[@]}" \
    "$@" | tee "${log_root}/unified_factorized__${variant_name}__seed_${seed}__probe.txt"
}

run_factorized_variant ratio2x 1.0 "$@"
run_factorized_variant ratio2x_ctc1p25 1.25 "$@"

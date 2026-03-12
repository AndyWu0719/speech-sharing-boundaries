#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
output_root="${OUTPUT_ROOT:-${script_dir}/../outputs/phasea_u0_reset}"
mkdir -p "${output_root}"

seed="${SEED:-1337}"
asr_train_root="${ASR_TRAIN_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/train}"
asr_eval_root="${ASR_EVAL_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/dev}"
tts_root="${TTS_ROOT:-/data0/determined/users/andywu/data/raw/LibriTTS_R/train}"

run_asr_only() {
  local run_dir="${output_root}/asr_only"
  local checkpoint_path="${run_dir}/asr_only_step80000.pt"
  mkdir -p "${run_dir}"

  "${script_dir}/launch_train.sh" \
    task=asr_only \
    data=librispeech_phasea_clean100_devclean \
    model=asr_ctc \
    trainer=phasea_asr \
    experiment=phasea_asr_baseline \
    seed="${seed}" \
    data.dataset_root="${asr_train_root}" \
    data.eval_dataset_root="${asr_eval_root}" \
    experiment.checkpoint_path="${checkpoint_path}" \
    "$@"

  NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
    task=asr_only \
    data=librispeech_phasea_clean100_devclean \
    model=asr_ctc \
    experiment=phasea_eval \
    seed="${seed}" \
    data.dataset_root="${asr_train_root}" \
    data.eval_dataset_root="${asr_eval_root}" \
    experiment.checkpoint_path="${checkpoint_path}" \
    experiment.artifact_root="${run_dir}/eval_step80000_artifacts" \
    "$@"
}

run_tts_only() {
  local run_dir="${output_root}/tts_only"
  local checkpoint_path="${run_dir}/tts_only_step100000.pt"
  mkdir -p "${run_dir}"

  "${script_dir}/launch_train.sh" \
    task=tts_only \
    data=libritts_phasea_clean100_holdout \
    model=tts_mel \
    trainer=phasea_tts \
    experiment=phasea_tts_baseline \
    seed="${seed}" \
    data.dataset_root="${tts_root}" \
    experiment.checkpoint_path="${checkpoint_path}" \
    "$@"

  NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
    task=tts_only \
    data=libritts_phasea_clean100_holdout \
    model=tts_mel \
    experiment=phasea_eval \
    seed="${seed}" \
    data.dataset_root="${tts_root}" \
    experiment.checkpoint_path="${checkpoint_path}" \
    experiment.artifact_root="${run_dir}/eval_step100000_artifacts" \
    "$@"
}

run_unified_shared_trunk() {
  local run_dir="${output_root}/unified_shared_trunk"
  local latest_checkpoint="${run_dir}/unified_shared_trunk_latest.pt"
  mkdir -p "${run_dir}"

  local previous_step=0
  local resume_flag=false
  for readout_step in 40000 80000 120000; do
    local delta_steps=$((readout_step - previous_step))

    "${script_dir}/launch_train.sh" \
      task=unified_shared_trunk \
      data=unified_phasea_clean100_holdout \
      model=unified_shared_trunk \
      trainer=phasea_unified \
      experiment=phasea_unified_shared_trunk \
      seed="${seed}" \
      data.asr.dataset_root="${asr_train_root}" \
      data.asr.eval_dataset_root="${asr_eval_root}" \
      data.tts.dataset_root="${tts_root}" \
      trainer.max_steps="${delta_steps}" \
      experiment.checkpoint_path="${latest_checkpoint}" \
      $( [[ "${resume_flag}" == true ]] && printf '%s' "experiment.resume_from_checkpoint=true" ) \
      "$@"

    local readout_checkpoint="${run_dir}/unified_shared_trunk_step${readout_step}.pt"
    cp "${latest_checkpoint}" "${readout_checkpoint}"

    NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
      task=unified_shared_trunk \
      data=unified_phasea_clean100_holdout \
      model=unified_shared_trunk \
      experiment=phasea_eval \
      seed="${seed}" \
      data.asr.dataset_root="${asr_train_root}" \
      data.asr.eval_dataset_root="${asr_eval_root}" \
      data.tts.dataset_root="${tts_root}" \
      experiment.checkpoint_path="${readout_checkpoint}" \
      experiment.artifact_root="${run_dir}/readouts/step${readout_step}_artifacts" \
      "$@"

    previous_step="${readout_step}"
    resume_flag=true
  done
}

run_asr_only "$@"
run_tts_only "$@"
run_unified_shared_trunk "$@"

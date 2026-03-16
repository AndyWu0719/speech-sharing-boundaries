#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
output_root="${OUTPUT_ROOT:-${repo_root}/outputs/phasea_u0_20260312}"
log_dir="${output_root}/logs"
conda_env_name="${CONDA_ENV_NAME:-unified-asr-tts}"
use_conda_run="${USE_CONDA_RUN:-0}"
seed="${SEED:-1337}"
asr_train_root="${ASR_TRAIN_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/train}"
asr_eval_root="${ASR_EVAL_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/dev}"
tts_root="${TTS_ROOT:-/data0/determined/users/andywu/data/raw/LibriTTS_R/train}"
tts_holdout_manifest="${TTS_HOLDOUT_MANIFEST:-}"
phasea_u0_mode="${PHASEA_U0_MODE:-serial}"
asr_gate_steps="${ASR_GATE_STEPS:-20000}"
tts_gate_steps="${TTS_GATE_STEPS:-20000}"
phasea_u0_gate_skip_anchor_eval="${PHASEA_U0_GATE_SKIP_ANCHOR_EVAL:-1}"
tts_holdout_args=()
unified_tts_holdout_args=()

if [[ -n "${tts_holdout_manifest}" ]]; then
  tts_holdout_args+=(data.holdout_manifest="${tts_holdout_manifest}")
  unified_tts_holdout_args+=(data.tts.holdout_manifest="${tts_holdout_manifest}")
fi

mkdir -p \
  "${output_root}/asr_only" \
  "${output_root}/tts_only" \
  "${output_root}/unified_shared_trunk/readouts" \
  "${log_dir}"

run_with_conda() {
  if [[ "${use_conda_run}" == "1" ]]; then
    conda run --live-stream -n "${conda_env_name}" "$@"
    return
  fi
  "$@"
}

if [[ "${use_conda_run}" != "1" ]]; then
  conda_sh="${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
  # shellcheck source=/dev/null
  source "${conda_sh}"
  set +u
  conda activate "${conda_env_name}"
  set -u
fi

run_asr_only() {
  local max_steps="${1:-80000}"
  local checkpoint_path="${2:-${output_root}/asr_only/asr_only_step80000.pt}"
  local run_eval_after_train="${3:-1}"
  local eval_artifact_root="${4:-${output_root}/asr_only/eval_step80000_artifacts}"
  local train_args=(
    task=asr_only
    data=librispeech_phasea_clean100_devclean
    model=asr_ctc
    runtime=single_gpu
    runtime.cuda_visible_devices=2
    trainer=phasea_asr
    experiment=phasea_asr_baseline
    seed="${seed}"
    data.dataset_root="${asr_train_root}"
    data.eval_dataset_root="${asr_eval_root}"
    experiment.checkpoint_path="${checkpoint_path}"
  )
  if [[ "${max_steps}" != "80000" ]]; then
    train_args+=(trainer.max_steps="${max_steps}")
  fi

  CUDA_VISIBLE_DEVICES=2 NPROC_PER_NODE=1 TRAIN_PROGRESS_LOG="${log_dir}/asr_only.log" run_with_conda python -m src.train "${train_args[@]}"

  if [[ "${run_eval_after_train}" == "1" ]]; then
    CUDA_VISIBLE_DEVICES=2 NPROC_PER_NODE=1 run_with_conda python -m src.evaluate \
      task=asr_only \
      data=librispeech_phasea_clean100_devclean \
      model=asr_ctc \
      runtime=single_gpu \
      runtime.cuda_visible_devices=2 \
      experiment=phasea_eval \
      seed="${seed}" \
      data.dataset_root="${asr_train_root}" \
      data.eval_dataset_root="${asr_eval_root}" \
      experiment.checkpoint_path="${checkpoint_path}" \
      experiment.artifact_root="${eval_artifact_root}"
  fi
}

run_tts_only() {
  local max_steps="${1:-100000}"
  local checkpoint_path="${2:-${output_root}/tts_only/tts_only_step100000.pt}"
  local run_eval_after_train="${3:-1}"
  local eval_artifact_root="${4:-${output_root}/tts_only/eval_step100000_artifacts}"
  local train_args=(
    task=tts_only
    data=libritts_phasea_clean100_holdout
    model=tts_mel
    runtime=single_gpu
    runtime.cuda_visible_devices=3
    trainer=phasea_tts
    experiment=phasea_tts_baseline
    seed="${seed}"
    data.dataset_root="${tts_root}"
    experiment.checkpoint_path="${checkpoint_path}"
    "${tts_holdout_args[@]}"
  )
  if [[ "${max_steps}" != "100000" ]]; then
    train_args+=(trainer.max_steps="${max_steps}")
  fi

  CUDA_VISIBLE_DEVICES=3 NPROC_PER_NODE=1 TRAIN_PROGRESS_LOG="${log_dir}/tts_only.log" run_with_conda python -m src.train "${train_args[@]}"

  if [[ "${run_eval_after_train}" == "1" ]]; then
    CUDA_VISIBLE_DEVICES=3 NPROC_PER_NODE=1 run_with_conda python -m src.evaluate \
      task=tts_only \
      data=libritts_phasea_clean100_holdout \
      model=tts_mel \
      runtime=single_gpu \
      runtime.cuda_visible_devices=3 \
      experiment=phasea_eval \
      seed="${seed}" \
      data.dataset_root="${tts_root}" \
      "${tts_holdout_args[@]}" \
      experiment.checkpoint_path="${checkpoint_path}" \
      experiment.artifact_root="${eval_artifact_root}"
  fi
}

run_unified_readout() {
  local readout_step="${1:?readout step required}"
  CUDA_VISIBLE_DEVICES=2 NPROC_PER_NODE=1 run_with_conda bash "${script_dir}/launch_eval.sh" \
    task=unified_shared_trunk \
    data=unified_phasea_clean100_holdout \
    model=unified_shared_trunk \
    runtime=single_gpu \
    runtime.cuda_visible_devices=2 \
    experiment=phasea_eval \
    seed="${seed}" \
    data.asr.dataset_root="${asr_train_root}" \
    data.asr.eval_dataset_root="${asr_eval_root}" \
    data.tts.dataset_root="${tts_root}" \
    "${unified_tts_holdout_args[@]}" \
    experiment.checkpoint_path="${output_root}/unified_shared_trunk/unified_shared_trunk_step${readout_step}.pt" \
    experiment.artifact_root="${output_root}/unified_shared_trunk/readouts/step${readout_step}_artifacts"
}

run_unified_shared_trunk() {
  CUDA_VISIBLE_DEVICES=2,3 NPROC_PER_NODE=2 TRAIN_PROGRESS_LOG="${log_dir}/unified_shared_trunk.log" run_with_conda bash "${script_dir}/launch_train.sh" \
    task=unified_shared_trunk \
    data=unified_phasea_clean100_holdout \
    model=unified_shared_trunk \
    trainer=phasea_unified \
    experiment=phasea_unified_shared_trunk \
    seed="${seed}" \
    data.asr.dataset_root="${asr_train_root}" \
    data.asr.eval_dataset_root="${asr_eval_root}" \
    data.tts.dataset_root="${tts_root}" \
    "${unified_tts_holdout_args[@]}" \
    trainer.max_steps=40000 \
    experiment.checkpoint_path="${output_root}/unified_shared_trunk/unified_shared_trunk_latest.pt"
  cp "${output_root}/unified_shared_trunk/unified_shared_trunk_latest.pt" "${output_root}/unified_shared_trunk/unified_shared_trunk_step40000.pt"
  run_unified_readout 40000

  CUDA_VISIBLE_DEVICES=2,3 NPROC_PER_NODE=2 TRAIN_PROGRESS_LOG="${log_dir}/unified_shared_trunk.log" run_with_conda bash "${script_dir}/launch_train.sh" \
    task=unified_shared_trunk \
    data=unified_phasea_clean100_holdout \
    model=unified_shared_trunk \
    trainer=phasea_unified \
    experiment=phasea_unified_shared_trunk \
    seed="${seed}" \
    data.asr.dataset_root="${asr_train_root}" \
    data.asr.eval_dataset_root="${asr_eval_root}" \
    data.tts.dataset_root="${tts_root}" \
    "${unified_tts_holdout_args[@]}" \
    trainer.max_steps=40000 \
    experiment.resume_from_checkpoint=true \
    experiment.checkpoint_path="${output_root}/unified_shared_trunk/unified_shared_trunk_latest.pt"
  cp "${output_root}/unified_shared_trunk/unified_shared_trunk_latest.pt" "${output_root}/unified_shared_trunk/unified_shared_trunk_step80000.pt"
  run_unified_readout 80000

  CUDA_VISIBLE_DEVICES=2,3 NPROC_PER_NODE=2 TRAIN_PROGRESS_LOG="${log_dir}/unified_shared_trunk.log" run_with_conda bash "${script_dir}/launch_train.sh" \
    task=unified_shared_trunk \
    data=unified_phasea_clean100_holdout \
    model=unified_shared_trunk \
    trainer=phasea_unified \
    experiment=phasea_unified_shared_trunk \
    seed="${seed}" \
    data.asr.dataset_root="${asr_train_root}" \
    data.asr.eval_dataset_root="${asr_eval_root}" \
    data.tts.dataset_root="${tts_root}" \
    "${unified_tts_holdout_args[@]}" \
    trainer.max_steps=40000 \
    experiment.resume_from_checkpoint=true \
    experiment.checkpoint_path="${output_root}/unified_shared_trunk/unified_shared_trunk_latest.pt"
  cp "${output_root}/unified_shared_trunk/unified_shared_trunk_latest.pt" "${output_root}/unified_shared_trunk/unified_shared_trunk_step120000.pt"
  run_unified_readout 120000
}

run_serial_mode() {
  (
    run_asr_only
  ) > "${log_dir}/asr_only.log" 2>&1 &
  local asr_pid=$!
  echo "${asr_pid}" > "${log_dir}/asr_only.pid"

  (
    run_tts_only
  ) > "${log_dir}/tts_only.log" 2>&1 &
  local tts_pid=$!
  echo "${tts_pid}" > "${log_dir}/tts_only.pid"

  wait "${asr_pid}" "${tts_pid}"

  (
    run_unified_shared_trunk
  ) > "${log_dir}/unified_shared_trunk.log" 2>&1 &
  local unified_pid=$!
  echo "${unified_pid}" > "${log_dir}/unified_shared_trunk.pid"
  wait "${unified_pid}"
}

run_gate_mode() {
  local run_anchor_eval_after_train=1
  if [[ "${phasea_u0_gate_skip_anchor_eval}" == "1" ]]; then
    run_anchor_eval_after_train=0
  fi

  (
    run_asr_only \
      "${asr_gate_steps}" \
      "${output_root}/asr_only/asr_only_gate_step${asr_gate_steps}.pt" \
      "${run_anchor_eval_after_train}" \
      "${output_root}/asr_only/eval_gate_step${asr_gate_steps}_artifacts"
  ) > "${log_dir}/asr_only.log" 2>&1 &
  local asr_pid=$!
  echo "${asr_pid}" > "${log_dir}/asr_only.pid"

  (
    run_tts_only \
      "${tts_gate_steps}" \
      "${output_root}/tts_only/tts_only_gate_step${tts_gate_steps}.pt" \
      "${run_anchor_eval_after_train}" \
      "${output_root}/tts_only/eval_gate_step${tts_gate_steps}_artifacts"
  ) > "${log_dir}/tts_only.log" 2>&1 &
  local tts_pid=$!
  echo "${tts_pid}" > "${log_dir}/tts_only.pid"

  wait "${asr_pid}" "${tts_pid}"

  (
    run_unified_shared_trunk
  ) > "${log_dir}/unified_shared_trunk.log" 2>&1 &
  local unified_pid=$!
  echo "${unified_pid}" > "${log_dir}/unified_shared_trunk.pid"
  wait "${unified_pid}"
}

case "${phasea_u0_mode}" in
  serial)
    run_serial_mode
    ;;
  gate)
    run_gate_mode
    ;;
  *)
    echo "Unsupported PHASEA_U0_MODE: ${phasea_u0_mode}" >&2
    exit 1
    ;;
esac

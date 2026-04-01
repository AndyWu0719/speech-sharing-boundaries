#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
timestamp="${PIPELINE_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
pipeline_root="${PIPELINE_ROOT:-${repo_root}/outputs/unified_200k_pipeline/${timestamp}}"
mkdir -p "${pipeline_root}/logs"
supervisor_log="${pipeline_root}/logs/supervisor.log"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${supervisor_log}"
}

run_unified_train() {
  local row_name="$1"
  local model_name="$2"
  local task_name="$3"
  local experiment_name="$4"
  local train_log="$5"
  local checkpoint_path="$6"

  mkdir -p "$(dirname "${train_log}")" "$(dirname "${checkpoint_path}")"
  log "train/start row=${row_name} model=${model_name} experiment=${experiment_name}"
  (
    export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES:-2,3}"
    export NPROC_PER_NODE="${TRAIN_NPROC_PER_NODE:-2}"
    export LAUNCHER="${TRAIN_LAUNCHER:-torchrun}"
    export HYDRA_FULL_ERROR=1
    "${script_dir}/launch_train.sh" \
      "task=${task_name}" \
      "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment" \
      "model=${model_name}" \
      "trainer=phasea_unified_speecht5_faithful_200k_cosine" \
      "runtime=gpu23" \
      "experiment=${experiment_name}" \
      "experiment.checkpoint_path=${checkpoint_path}" \
      "logging.mode=${LOGGING_MODE:-online}" \
      "logging.log_checkpoints=false"
  ) 2>&1 | tee "${train_log}"
  log "train/done row=${row_name} checkpoint=${checkpoint_path}"
}

run_unified_final_eval() {
  local row_name="$1"
  local model_name="$2"
  local task_name="$3"
  local eval_experiment="$4"
  local checkpoint_path="$5"
  local eval_root="$6"
  local gpu_id="$7"

  local summary_path="${eval_root}/summary.json"
  local eval_log="${eval_root}/eval.log"
  mkdir -p "${eval_root}"
  log "eval/start row=${row_name} checkpoint=${checkpoint_path} gpu=${gpu_id}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    export NPROC_PER_NODE=1
    export LAUNCHER=python
    export HYDRA_FULL_ERROR=1
    "${script_dir}/launch_eval.sh" \
      "task=${task_name}" \
      "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment" \
      "model=${model_name}" \
      "trainer=phasea_unified_speecht5_faithful_200k_cosine" \
      "runtime=single_gpu" \
      "experiment=${eval_experiment}" \
      "experiment.checkpoint_path=${checkpoint_path}" \
      "experiment.artifact_root=${eval_root}/artifacts" \
      "+experiment.eval_summary_path=${summary_path}" \
      "+experiment.eval_progress_every_n_batches=25" \
      "+experiment.tts_intelligibility_batch_size=8" \
      "logging.mode=${LOGGING_MODE:-online}" \
      "logging.log_checkpoints=false"
  ) 2>&1 | tee "${eval_log}"
  log "eval/done row=${row_name} summary=${summary_path}"
}

run_unified_fast_sweep() {
  local row_name="$1"
  local model_name="$2"
  local task_name="$3"
  local sweep_experiment="$4"
  local checkpoint_path="$5"
  local gpu_id="$6"
  local sweep_root="$7"
  shift 7
  local steps=("$@")

  mkdir -p "${sweep_root}/logs"
  export UNIFIED_STEP_SWEEP_CHECKPOINT_ROOT="$(dirname "${checkpoint_path}")"
  export LOGGING_MODE="${LOGGING_MODE:-online}"
  log "sweep/start row=${row_name} gpu=${gpu_id}"
  "${script_dir}/run_unified_single_gpu_step_sweep.sh" \
    "${row_name}" \
    "${task_name}" \
    "${model_name}" \
    "${sweep_experiment}" \
    "${gpu_id}" \
    "${sweep_root}" \
    "${steps[@]}"
  log "sweep/done row=${row_name} gpu=${gpu_id}"
}

main() {
  local factorized_root="${pipeline_root}/factorized_baseline_460h_200k"
  local full_shared_root="${pipeline_root}/full_shared_baseline_460h_200k"
  local factorized_ckpt="${factorized_root}/checkpoints/factorized_baseline_460h_200k.pt"
  local full_shared_ckpt="${full_shared_root}/checkpoints/full_shared_baseline_460h_200k.pt"

  log "pipeline/start root=${pipeline_root}"

  run_unified_train \
    "factorized_baseline_460h_200k" \
    "factorized_baseline" \
    "factorized_baseline" \
    "factorized_baseline_460h_200k" \
    "${factorized_root}/logs/train.log" \
    "${factorized_ckpt}"

  run_unified_final_eval \
    "factorized_baseline_460h_200k" \
    "factorized_baseline" \
    "factorized_baseline" \
    "factorized_baseline_460h_200k_eval" \
    "${factorized_ckpt}" \
    "${factorized_root}/final_eval_step200000" \
    "${FACTORIZED_FINAL_EVAL_GPU:-2}"

  run_unified_train \
    "full_shared_baseline_460h_200k" \
    "full_shared_baseline" \
    "full_shared_baseline" \
    "full_shared_baseline_460h_200k" \
    "${full_shared_root}/logs/train.log" \
    "${full_shared_ckpt}"

  run_unified_final_eval \
    "full_shared_baseline_460h_200k" \
    "full_shared_baseline" \
    "full_shared_baseline" \
    "full_shared_baseline_460h_200k_eval" \
    "${full_shared_ckpt}" \
    "${full_shared_root}/final_eval_step200000" \
    "${FULL_SHARED_FINAL_EVAL_GPU:-2}"

  if [[ "${ENABLE_FAST_SWEEP:-0}" == "1" ]]; then
    local steps=(10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000 130000 140000 150000 160000 170000 180000 190000 200000)
    run_unified_fast_sweep \
      "factorized_baseline_460h_200k" \
      "factorized_baseline" \
      "factorized_baseline" \
      "factorized_baseline_460h_200k_sweep_eval" \
      "${factorized_ckpt}" \
      "${FACTORIZED_SWEEP_GPU:-2}" \
      "${factorized_root}/sweep_eval" \
      "${steps[@]}" &
    local factorized_sweep_pid=$!

    run_unified_fast_sweep \
      "full_shared_baseline_460h_200k" \
      "full_shared_baseline" \
      "full_shared_baseline" \
      "full_shared_baseline_460h_200k_sweep_eval" \
      "${full_shared_ckpt}" \
      "${FULL_SHARED_SWEEP_GPU:-3}" \
      "${full_shared_root}/sweep_eval" \
      "${steps[@]}" &
    local full_shared_sweep_pid=$!

    wait "${factorized_sweep_pid}"
    wait "${full_shared_sweep_pid}"
  else
    log "pipeline/skip_fast_sweep enable_fast_sweep=0"
  fi

  log "pipeline/done"
}

main "$@"

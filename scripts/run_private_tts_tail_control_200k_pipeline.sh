#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
timestamp="${PIPELINE_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
pipeline_root="${PIPELINE_ROOT:-${repo_root}/outputs/private_tts_tail_control_200k_pipeline/${timestamp}}"
row_name="private_tts_tail_control_460h_200k"
row_root="${pipeline_root}/${row_name}"
checkpoint_root="${row_root}/checkpoints"
checkpoint_path="${checkpoint_root}/${row_name}.pt"
final_eval_root="${row_root}/final_eval_step200000"
sweep_root="${row_root}/sweep_eval_fast"
mkdir -p "${pipeline_root}/logs" "${row_root}/logs" "${checkpoint_root}" "${final_eval_root}" "${sweep_root}"
supervisor_log="${pipeline_root}/logs/supervisor.log"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${supervisor_log}"
}

run_train() {
  log "train/start row=${row_name} gpus=${TRAIN_CUDA_VISIBLE_DEVICES:-2,3}"
  (
    cd "${repo_root}"
    export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES:-2,3}"
    export NPROC_PER_NODE="${TRAIN_NPROC_PER_NODE:-2}"
    export LAUNCHER="${TRAIN_LAUNCHER:-torchrun}"
    export HYDRA_FULL_ERROR=1
    "${script_dir}/launch_train.sh" \
      "task=private_tts_tail_control" \
      "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment" \
      "model=private_tts_tail_control" \
      "trainer=phasea_unified_speecht5_faithful_200k_cosine" \
      "runtime=gpu23" \
      "experiment=private_tts_tail_control_460h_200k" \
      "experiment.checkpoint_path=${checkpoint_path}" \
      "logging.mode=${LOGGING_MODE:-online}" \
      "logging.log_checkpoints=false"
  ) 2>&1 | tee "${row_root}/logs/train.log"
  log "train/done row=${row_name} checkpoint=${checkpoint_path}"
}

run_final_eval() {
  local gpu_id="$1"
  log "eval/final_start row=${row_name} gpu=${gpu_id}"
  (
    cd "${repo_root}"
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    export NPROC_PER_NODE=1
    export LAUNCHER=python
    export HYDRA_FULL_ERROR=1
    "${script_dir}/launch_eval.sh" \
      "task=private_tts_tail_control" \
      "data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment" \
      "model=private_tts_tail_control" \
      "trainer=phasea_unified_speecht5_faithful_200k_cosine" \
      "runtime=single_gpu" \
      "experiment=private_tts_tail_control_460h_200k_eval" \
      "experiment.checkpoint_path=${checkpoint_path}" \
      "experiment.artifact_root=${final_eval_root}/artifacts" \
      "+experiment.eval_summary_path=${final_eval_root}/summary.json" \
      "+experiment.eval_progress_every_n_batches=25" \
      "+experiment.tts_intelligibility_batch_size=8" \
      "+experiment.tts_waveform_render_batch_size=8" \
      "+experiment.tts_waveform_metric_workers=32" \
      "logging.mode=${LOGGING_MODE:-online}" \
      "logging.log_checkpoints=false"
  ) 2>&1 | tee "${final_eval_root}/eval.log"
  log "eval/final_done row=${row_name} summary=${final_eval_root}/summary.json"
}

run_fast_sweep() {
  local gpu_id="$1"
  shift
  log "eval/fast_sweep_start row=${row_name} gpu=${gpu_id}"
  (
    cd "${repo_root}"
    export HYDRA_FULL_ERROR=1
    export SWEEP_CLAIM_STALE_AFTER_SECONDS="${SWEEP_CLAIM_STALE_AFTER_SECONDS:-1800}"
    export UNIFIED_STEP_SWEEP_CHECKPOINT_ROOT="${checkpoint_root}"
    export LOGGING_MODE="${LOGGING_MODE:-online}"
    "${script_dir}/run_unified_single_gpu_step_sweep.sh" \
      "${row_name}" \
      "private_tts_tail_control" \
      "private_tts_tail_control" \
      "private_tts_tail_control_460h_200k_sweep_eval" \
      "${gpu_id}" \
      "${sweep_root}" \
      "$@"
  ) 2>&1 | tee "${row_root}/logs/sweep_gpu${gpu_id}.log"
}

main() {
  local steps=(10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000 130000 140000 150000 160000 170000 180000 190000 200000)
  log "pipeline/start root=${pipeline_root}"
  run_train
  run_final_eval "${FINAL_EVAL_GPU:-2}"
  if [[ "${ENABLE_FAST_SWEEP:-0}" == "1" ]]; then
    run_fast_sweep "${SWEEP_GPU_PRIMARY:-2}" "${steps[@]}"
  else
    log "pipeline/skip_fast_sweep enable_fast_sweep=0"
  fi
  log "pipeline/done root=${pipeline_root}"
}

main "$@"

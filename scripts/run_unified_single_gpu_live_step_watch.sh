#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "usage: $0 <row_name> <task_name> <model_name> <experiment_name> <gpu_id> <output_root> [step ...]" >&2
  exit 2
fi

row_name="$1"
task_name="$2"
model_name="$3"
experiment_name="$4"
gpu_id="$5"
output_root="$6"
shift 6

if [[ $# -eq 0 ]]; then
  steps=(10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000 130000 140000 150000 160000 170000 180000 190000 200000)
else
  steps=("$@")
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
checkpoint_root="${UNIFIED_STEP_SWEEP_CHECKPOINT_ROOT:-${repo_root}/outputs/unified_200k_pipeline/20260326_2355/${row_name}/checkpoints}"
poll_seconds="${LIVE_STEP_WATCH_POLL_SECONDS:-30}"
mkdir -p "${output_root}/logs"
watch_log="${output_root}/logs/live_watch_gpu${gpu_id}.log"

log() {
  printf '[%s] %s\n' "$(date +'%F %T')" "$*" | tee -a "${watch_log}"
}

last_available_signature=""
last_completed_count=-1
requested_count="${#steps[@]}"

log "watch/start row=${row_name} gpu=${gpu_id} checkpoint_root=${checkpoint_root}"
while true; do
  mapfile -t available_steps < <(
    cd "${repo_root}" &&
      python -m src.utils.step_sweep_manifest available "${checkpoint_root}" "${row_name}" "${steps[@]}"
  )

  if [[ "${#available_steps[@]}" -gt 0 ]]; then
    available_signature="$(IFS=,; echo "${available_steps[*]}")"
    if [[ "${available_signature}" != "${last_available_signature}" ]]; then
      log "watch/available row=${row_name} gpu=${gpu_id} steps=${available_signature}"
      last_available_signature="${available_signature}"
    fi

    "${script_dir}/run_unified_single_gpu_step_sweep.sh" \
      "${row_name}" \
      "${task_name}" \
      "${model_name}" \
      "${experiment_name}" \
      "${gpu_id}" \
      "${output_root}" \
      "${available_steps[@]}"

    mapfile -t completed_steps < <(
      cd "${repo_root}" &&
        python -m src.utils.step_sweep_manifest completed "${output_root}" ignored "${steps[@]}"
    )
    completed_count="${#completed_steps[@]}"
    if [[ "${completed_count}" != "${last_completed_count}" ]]; then
      log "watch/completed row=${row_name} gpu=${gpu_id} completed=${completed_count}/${requested_count}"
      last_completed_count="${completed_count}"
    fi
    if [[ "${completed_count}" -eq "${requested_count}" ]]; then
      log "watch/done row=${row_name} gpu=${gpu_id}"
      break
    fi
  else
    log "watch/wait row=${row_name} gpu=${gpu_id} reason=no_available_checkpoints"
  fi

  sleep "${poll_seconds}"
done

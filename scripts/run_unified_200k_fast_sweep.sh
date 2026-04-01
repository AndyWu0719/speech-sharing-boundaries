#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

timestamp="${1:-$(date +%Y%m%d_%H%M%S)}"
output_root="${repo_root}/outputs/unified_200k_fast_sweep/${timestamp}"
mkdir -p "${output_root}"

supervisor_log="${output_root}/supervisor.log"

factorized_root="${repo_root}/outputs/unified_200k_pipeline/20260326_2355/factorized_baseline_460h_200k"
full_shared_root="${repo_root}/outputs/unified_200k_pipeline/20260326_2355/full_shared_baseline_460h_200k"

steps=(
  10000 20000 30000 40000 50000
  60000 70000 80000 90000 100000
  110000 120000 130000 140000 150000
  160000 170000 180000 190000 200000
)

log() {
  printf '[%s] %s\n' "$(date +'%F %T')" "$*" | tee -a "${supervisor_log}"
}

run_eval_single() {
  local row_name="$1"
  local task_name="$2"
  local experiment_name="$3"
  local model_name="$4"
  local checkpoint_root="$5"
  local sweep_root="$6"
  local gpu_id="$7"

  mkdir -p "${sweep_root}/logs"
  local index=0
  while [[ ${index} -lt ${#steps[@]} ]]; do
    local step="${steps[${index}]}"
    local checkpoint_path="${checkpoint_root}/checkpoints/${row_name}_step${step}.pt"
    local eval_root="${sweep_root}/step${step}"
    local summary_path="${eval_root}/summary.json"
    local eval_log="${sweep_root}/logs/eval_step${step}.log"
    mkdir -p "${eval_root}"

    if [[ -f "${summary_path}" ]] && python - "${summary_path}" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
try:
    payload = json.loads(path.read_text())
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if payload.get("status") == "completed" else 1)
PY
    then
      log "skip row=${row_name} step=${step} reason=completed_summary"
      index=$((index + 1))
      continue
    fi

    log "start row=${row_name} step=${step} gpu=${gpu_id}"
    (
      cd "${repo_root}"
      export CUDA_VISIBLE_DEVICES="${gpu_id}"
      export HYDRA_FULL_ERROR=1
      conda run -n unified-asr-tts python -m src.evaluate \
        task="${task_name}" \
        data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment \
        model="${model_name}" \
        trainer=phasea_unified_speecht5_faithful_200k_cosine \
        runtime=single_gpu \
        experiment="${experiment_name}" \
        experiment.checkpoint_path="${checkpoint_path}" \
        experiment.artifact_root="${eval_root}/artifacts" \
        experiment.eval_summary_path="${summary_path}" \
        experiment.eval_progress_every_n_batches=25 \
        "logging.mode=${LOGGING_MODE:-online}" \
        logging.log_checkpoints=false
    ) 2>&1 | tee "${eval_log}"
    log "done row=${row_name} step=${step}"
    index=$((index + 1))
  done
}

log "sweep/start output_root=${output_root}"

run_eval_single \
  "factorized_baseline_460h_200k" \
  "factorized_baseline" \
  "factorized_baseline_460h_200k_sweep_eval" \
  "factorized_baseline" \
  "${factorized_root}" \
  "${output_root}/factorized_baseline_460h_200k" \
  "${FACTORIZED_SWEEP_GPU:-2}" &
factorized_pid=$!

run_eval_single \
  "full_shared_baseline_460h_200k" \
  "full_shared_baseline" \
  "full_shared_baseline_460h_200k_sweep_eval" \
  "full_shared_baseline" \
  "${full_shared_root}" \
  "${output_root}/full_shared_baseline_460h_200k" \
  "${FULL_SHARED_SWEEP_GPU:-3}" &
full_shared_pid=$!

wait "${factorized_pid}"
wait "${full_shared_pid}"

log "sweep/done output_root=${output_root}"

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
  steps=(100000 110000 120000 130000 140000 150000 160000 170000 180000 190000)
else
  steps=("$@")
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
checkpoint_root="${UNIFIED_STEP_SWEEP_CHECKPOINT_ROOT:-${repo_root}/outputs/unified_200k_pipeline/20260326_2355/${row_name}/checkpoints}"
require_idle_gpu="${UNIFIED_STEP_SWEEP_REQUIRE_IDLE_GPU:-0}"
mkdir -p "${output_root}/logs"
supervisor_log="${output_root}/logs/supervisor.log"

log() {
  printf '[%s] %s\n' "$(date +'%F %T')" "$*" | tee -a "${supervisor_log}"
}

gpu_is_idle() {
  local target_gpu="$1"
  local pids
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i "${target_gpu}" 2>/dev/null | tr -d '[:space:]')"
  [[ -z "${pids}" ]]
}

summary_completed() {
  local summary_path="$1"
  python - "$summary_path" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(1)
try:
    payload = json.loads(path.read_text())
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if payload.get("status") == "completed" else 1)
PY
}

claim_step() {
  local summary_path="$1"
  local claim_path="$2"
  local owner_id="$3"
  python -m src.utils.sweep_claims claim "${summary_path}" "${claim_path}" "$$" "${owner_id}"
}

release_step_claim() {
  local summary_path="$1"
  local claim_path="$2"
  local owner_id="$3"
  python -m src.utils.sweep_claims release "${summary_path}" "${claim_path}" "$$" "${owner_id}" >/dev/null 2>&1 || true
}

log "sweep/start row=${row_name} gpu=${gpu_id} output_root=${output_root}"
while true; do
  pending_steps=0
  claimed_work=0

  if [[ "${require_idle_gpu}" == "1" ]] && ! gpu_is_idle "${gpu_id}"; then
    log "wait row=${row_name} gpu=${gpu_id} reason=gpu_busy"
    sleep 20
    continue
  fi

  for step in "${steps[@]}"; do
    checkpoint_path="${checkpoint_root}/${row_name}_step${step}.pt"
    eval_root="${output_root}/step${step}"
    summary_path="${eval_root}/summary.json"
    claim_path="${eval_root}/claim.json"
    eval_log="${output_root}/logs/eval_step${step}.log"
    owner_id="${row_name}:gpu${gpu_id}:step${step}"
    mkdir -p "${eval_root}"

    if summary_completed "${summary_path}"; then
      continue
    fi
    pending_steps=$((pending_steps + 1))

    if claim_step "${summary_path}" "${claim_path}" "${owner_id}" >/dev/null; then
      claimed_work=1
      log "start row=${row_name} step=${step} gpu=${gpu_id}"
      (
        cd "${repo_root}"
        export CUDA_VISIBLE_DEVICES="${gpu_id}"
        export HYDRA_FULL_ERROR=1
        export SWEEP_CLAIM_STALE_AFTER_SECONDS="${SWEEP_CLAIM_STALE_AFTER_SECONDS:-1800}"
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
          +experiment.tts_waveform_render_batch_size=8 \
          experiment.tts_intelligibility_batch_size=8 \
          "logging.mode=${LOGGING_MODE:-online}" \
          logging.log_checkpoints=false
      ) 2>&1 | tee "${eval_log}"

      if summary_completed "${summary_path}"; then
        release_step_claim "${summary_path}" "${claim_path}" "${owner_id}"
        log "done row=${row_name} step=${step}"
      else
        release_step_claim "${summary_path}" "${claim_path}" "${owner_id}"
        log "failed row=${row_name} step=${step} reason=missing_or_incomplete_summary"
        exit 1
      fi
    else
      status="$?"
      if [[ "${status}" == "10" ]]; then
        log "skip row=${row_name} step=${step} reason=completed_summary"
      elif [[ "${status}" == "11" ]]; then
        log "skip row=${row_name} step=${step} reason=claimed_by_other_worker"
      else
        log "failed row=${row_name} step=${step} reason=claim_error status=${status}"
        exit 1
      fi
    fi
  done

  if [[ "${pending_steps}" == "0" ]]; then
    break
  fi
  if [[ "${claimed_work}" == "0" ]]; then
    log "wait row=${row_name} reason=all_pending_claimed"
    sleep 20
  fi
done

log "sweep/done row=${row_name}"

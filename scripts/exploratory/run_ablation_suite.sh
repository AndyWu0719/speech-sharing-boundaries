#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
checkpoint_root="${CHECKPOINT_ROOT:-${script_dir}/../outputs/unified_ablation}"
mkdir -p "${checkpoint_root}"

IFS=',' read -r -a grl_scales <<< "${GRL_SCALES:-1.0}"
IFS=',' read -r -a injection_points <<< "${TTS_CONDITION_INJECTIONS:-decoder_input}"

has_asr_root=0
has_tts_root=0
dry_run_only=0
for arg in "$@"; do
  case "${arg}" in
    data.asr.dataset_root=*)
      has_asr_root=1
      ;;
    data.tts.dataset_root=*)
      has_tts_root=1
      ;;
    trainer.max_steps=0|experiment.dry_run=true)
      dry_run_only=1
      ;;
  esac
done

run_follow_up_loop=0
if [[ "${has_asr_root}" -eq 1 && "${has_tts_root}" -eq 1 && "${dry_run_only}" -eq 0 ]]; then
  run_follow_up_loop=1
fi

task_variants=(
  unified_full_share
  unified_shared_trunk
  unified_factorized
)

for task_variant in "${task_variants[@]}"; do
  for injection_point in "${injection_points[@]}"; do
    active_grl_scales=("1.0")
    if [[ "${task_variant}" == "unified_factorized" ]]; then
      active_grl_scales=("${grl_scales[@]}")
    fi
    for grl_scale in "${active_grl_scales[@]}"; do
      sanitized_grl="${grl_scale//./p}"
      checkpoint_path="${checkpoint_root}/${task_variant}__grl_${sanitized_grl}__inj_${injection_point}.pt"
      "${script_dir}/launch_train.sh" \
        task="${task_variant}" \
        data=unified_librispeech_libritts \
        model="${task_variant}" \
        experiment=unified_ablation \
        "experiment.checkpoint_path=${checkpoint_path}" \
        "model.tts_condition_injection=${injection_point}" \
        $( [[ "${task_variant}" == "unified_factorized" ]] && printf '%s' "model.grl_scale=${grl_scale}" ) \
        "$@"
      if [[ "${run_follow_up_loop}" -eq 1 ]]; then
        NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
          task="${task_variant}" \
          data=unified_librispeech_libritts \
          model="${task_variant}" \
          experiment=unified_ablation \
          runtime=single_gpu \
          "experiment.checkpoint_path=${checkpoint_path}" \
          "model.tts_condition_injection=${injection_point}" \
          $( [[ "${task_variant}" == "unified_factorized" ]] && printf '%s' "model.grl_scale=${grl_scale}" ) \
          "$@"
        NPROC_PER_NODE=1 "${script_dir}/run_probes.sh" \
          task="${task_variant}" \
          data=unified_librispeech_libritts \
          model="${task_variant}" \
          experiment=unified_ablation \
          runtime=single_gpu \
          "experiment.checkpoint_path=${checkpoint_path}" \
          "model.tts_condition_injection=${injection_point}" \
          $( [[ "${task_variant}" == "unified_factorized" ]] && printf '%s' "model.grl_scale=${grl_scale}" ) \
          "$@"
      fi
    done
  done
done

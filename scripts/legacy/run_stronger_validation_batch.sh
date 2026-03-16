#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
checkpoint_root="${CHECKPOINT_ROOT:-${script_dir}/../outputs/phase2_stronger_validation_20260311}"
mkdir -p "${checkpoint_root}"

seed="${SEED:-1337}"
shared_trunk_steps="${SHARED_TRUNK_STEPS:-10000}"
factorized_warmup_steps="${FACTORIZED_WARMUP_STEPS:-5000}"
factorized_staged_steps="${FACTORIZED_STAGED_STEPS:-5000}"
num_speakers="${MODEL_NUM_SPEAKERS:-2338}"

train_asr_root="${TRAIN_ASR_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/train}"
train_tts_root="${TRAIN_TTS_ROOT:-/data0/determined/users/andywu/data/raw/LibriTTS_R/train}"
heldout_asr_root="${HELDOUT_ASR_ROOT:-/data0/determined/users/andywu/data/raw/LibriSpeech/dev}"
heldout_tts_root="${HELDOUT_TTS_ROOT:-/data0/determined/users/andywu/data/raw/LibriTTS_R/dev}"

shared_trunk_checkpoint="${checkpoint_root}/unified_shared_trunk__seed_${seed}__fulltrain.pt"
factorized_warmup_checkpoint="${checkpoint_root}/unified_factorized__seed_${seed}__fulltrain_warmup.pt"
factorized_staged_checkpoint="${checkpoint_root}/unified_factorized__seed_${seed}__fulltrain_staged.pt"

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

"${script_dir}/launch_train.sh" \
  task=unified_shared_trunk \
  model=unified_shared_trunk \
  experiment=unified_stronger_joint \
  trainer.max_steps="${shared_trunk_steps}" \
  experiment.checkpoint_path="${shared_trunk_checkpoint}" \
  model.tts_condition_injection=decoder_input \
  "${common_train_args[@]}" \
  "$@"

"${script_dir}/launch_train.sh" \
  task=unified_factorized \
  model=unified_factorized \
  experiment=unified_stronger_joint \
  trainer.max_steps="${factorized_warmup_steps}" \
  experiment.checkpoint_path="${factorized_warmup_checkpoint}" \
  model.grl_scale=2.0 \
  model.tts_condition_injection=decoder_input \
  "${common_train_args[@]}" \
  "$@"

cp "${factorized_warmup_checkpoint}" "${factorized_staged_checkpoint}"

"${script_dir}/launch_train.sh" \
  task=unified_factorized \
  model=unified_factorized \
  experiment=unified_stronger_staged \
  trainer.max_steps="${factorized_staged_steps}" \
  experiment.checkpoint_path="${factorized_staged_checkpoint}" \
  model.grl_scale=2.0 \
  model.tts_condition_injection=decoder_input \
  "${common_train_args[@]}" \
  "$@"

NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
  task=unified_shared_trunk \
  model=unified_shared_trunk \
  experiment=unified_stronger_joint \
  experiment.checkpoint_path="${shared_trunk_checkpoint}" \
  model.tts_condition_injection=decoder_input \
  "${common_eval_args[@]}" \
  "$@"

NPROC_PER_NODE=1 "${script_dir}/run_probes.sh" \
  task=unified_shared_trunk \
  model=unified_shared_trunk \
  experiment=unified_stronger_joint \
  experiment.checkpoint_path="${shared_trunk_checkpoint}" \
  model.tts_condition_injection=decoder_input \
  "${common_eval_args[@]}" \
  "$@"

NPROC_PER_NODE=1 "${script_dir}/launch_eval.sh" \
  task=unified_factorized \
  model=unified_factorized \
  experiment=unified_stronger_staged \
  experiment.checkpoint_path="${factorized_staged_checkpoint}" \
  model.grl_scale=2.0 \
  model.tts_condition_injection=decoder_input \
  "${common_eval_args[@]}" \
  "$@"

NPROC_PER_NODE=1 "${script_dir}/run_probes.sh" \
  task=unified_factorized \
  model=unified_factorized \
  experiment=unified_stronger_staged \
  experiment.checkpoint_path="${factorized_staged_checkpoint}" \
  model.grl_scale=2.0 \
  model.tts_condition_injection=decoder_input \
  "${common_eval_args[@]}" \
  "$@"

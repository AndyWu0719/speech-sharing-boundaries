#!/usr/bin/env bash
set -euo pipefail

module_name="${1:?expected python module name}"
shift || true

launcher="${LAUNCHER:-torchrun}"
nproc_per_node="${NPROC_PER_NODE:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"

case "${launcher}" in
  torchrun)
    exec torchrun --standalone --nproc_per_node="${nproc_per_node}" -m "${module_name}" "$@"
    ;;
  python)
    exec python -m "${module_name}" "$@"
    ;;
  *)
    echo "unsupported launcher: ${launcher}" >&2
    exit 2
    ;;
esac

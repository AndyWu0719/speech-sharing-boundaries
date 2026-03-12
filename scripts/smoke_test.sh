#!/usr/bin/env bash
set -euo pipefail

pytest tests/contract tests/evaluation tests/probes tests/baselines tests/unified -q
python -m src.train task=asr_only trainer.max_steps=0 logging.mode=disabled runtime=single_gpu
python -m src.evaluate task=tts_only trainer.max_steps=0 logging.mode=disabled runtime=single_gpu
python -m src.probe task=unified_factorized trainer.max_steps=0 logging.mode=disabled runtime=single_gpu

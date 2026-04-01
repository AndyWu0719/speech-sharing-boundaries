# Unified 200k Cosine Execution Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add the new `200k + cosine` unified experiment line, launch `factorized_baseline_460h_200k` first, then chain `full_shared_baseline_460h_200k`, and prepare renamed warm-start anchor surfaces for later runs.

**Architecture:** Keep model structure unchanged. Add scheduler support at the task-training layer, introduce new Hydra trainer/experiment/runtime surfaces, and use one lightweight orchestration script to sequence training, final-checkpoint eval, and optional full sweeps once both finals are available.

**Tech Stack:** Python, Hydra, torchrun/DDP, PyTorch, shell launch scripts, pytest.

---

### Task 1: Lock the new training/eval contract in tests

**Files:**
- Create: `tests/utils/test_lr_schedule.py`
- Modify: `tests/contract/test_config_contract.py`
- Modify: `tests/contract/test_entrypoints.py`

**Step 1:** Add scheduler tests for constant and `linear_warmup_cosine_decay`.

**Step 2:** Add config-contract tests for:
- `trainer=phasea_unified_speecht5_faithful_200k_cosine`
- `experiment=factorized_baseline_460h_200k`
- `experiment=full_shared_baseline_460h_200k`
- `runtime=gpu0123`
- `model=asr_speecht5_warmstart`
- `model=tts_speecht5_warmstart`

**Step 3:** Add dry-run entrypoint tests for the two unified 200k surfaces under `runtime=single_gpu`.

### Task 2: Implement scheduler support and new Hydra surfaces

**Files:**
- Create: `src/utils/lr_schedule.py`
- Modify: `src/tasks/asr_task.py`
- Modify: `src/tasks/tts_task.py`
- Modify: `src/tasks/unified_task.py`
- Add: `configs/runtime/gpu0123.yaml`
- Add: `configs/trainer/phasea_unified_speecht5_faithful_200k_cosine.yaml`
- Add: `configs/trainer/phasea_asr_warmstart_200k.yaml`
- Add: `configs/trainer/phasea_tts_warmstart_200k.yaml`
- Add: `configs/experiment/factorized_baseline_460h_200k.yaml`
- Add: `configs/experiment/factorized_baseline_460h_200k_eval.yaml`
- Add: `configs/experiment/factorized_baseline_460h_200k_sweep_eval.yaml`
- Add: `configs/experiment/full_shared_baseline_460h_200k.yaml`
- Add: `configs/experiment/full_shared_baseline_460h_200k_eval.yaml`
- Add: `configs/experiment/full_shared_baseline_460h_200k_sweep_eval.yaml`
- Add: `configs/model/asr_speecht5_warmstart.yaml`
- Add: `configs/model/tts_speecht5_warmstart.yaml`
- Add: `configs/experiment/phasea_asr_warmstart_200k.yaml`
- Add: `configs/experiment/phasea_asr_warmstart_200k_eval.yaml`
- Add: `configs/experiment/phasea_tts_warmstart_200k.yaml`
- Add: `configs/experiment/phasea_tts_warmstart_200k_eval.yaml`
- Modify: `src/models/registry.py`

**Step 1:** Centralize LR scheduling helpers so ASR/TTS/unified use the same scheduler semantics.

**Step 2:** Keep unified/full-shared/factorized model structures unchanged; only read trainer scheduler fields in task loops.

**Step 3:** Add the new 200k experiment surfaces with exact user-facing names and `readout_steps=[10000..200000]`.

**Step 4:** Add warm-start alias model configs without `a1` in external names while preserving backward compatibility.

### Task 3: Add orchestration

**Files:**
- Add: `scripts/run_unified_200k_pipeline.sh`

**Step 1:** Sequence:
- train `factorized_baseline_460h_200k` on `GPU0,1,2,3`
- eval final checkpoint
- train `full_shared_baseline_460h_200k` on `GPU0,1,2,3`
- eval final checkpoint

**Step 2:** Gate full sweeps only after both finals exist and factorized is not worse on free-running TTS while ASR is not materially worse.

**Step 3:** If gate passes, run both full sweeps with paired checkpoint eval scheduling.

### Task 4: Validate and launch

**Files:**
- No new files beyond Task 3 outputs

**Step 1:** Run targeted pytest for scheduler, config contract, and entrypoints.

**Step 2:** Run dry-run train/eval composition for both unified 200k surfaces.

**Step 3:** Launch the pipeline and capture logs under `outputs/unified_200k_pipeline/...`.

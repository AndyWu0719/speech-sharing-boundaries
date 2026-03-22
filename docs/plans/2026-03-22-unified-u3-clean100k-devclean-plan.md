# Unified U3 Clean-Train 100k Dev-Clean Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a clean-train unified U3 100k training/evaluation surface with proper UnifiedTask staged checkpoint retention, dev-clean primary evaluation, optional speaker-preserving holdout diagnostics, and real W&B online logging.

**Architecture:** Keep the current U3 faithful/full-alignment model and recipe, but move the long-run experiment to a dedicated pure-clean unified data surface. Extend `UnifiedTask` itself, not `TTSTask`, so unified 100k runs preserve readout checkpoints every 10000 steps plus final. Expand the unified eval surface to emit a fuller ASR+TTS metric set suitable for comparing sharing regimes at matched 100k checkpoints.

**Tech Stack:** Hydra, PyTorch, UnifiedTask, W&B, pytest

---

### Task 1: Pin the new config contract

**Files:**
- Create: `configs/data/unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment.yaml`
- Create: `configs/experiment/phasea_unified_speecht5_u3_full_share_clean100k.yaml`
- Create: `configs/experiment/phasea_unified_speecht5_u3_full_share_clean100k_eval.yaml`
- Modify: `tests/contract/test_config_contract.py`

**Step 1: Write failing config-contract tests**
- Add assertions that a new pure-clean unified U3 data leaf composes to:
  - ASR train splits `train-clean-100` + `train-clean-360`
  - TTS train splits `train-clean-100` + `train-clean-360`
  - ASR eval `dev-clean`
  - TTS primary eval `dev-clean`
  - optional speaker-preserving secondary diagnostic retained in config
- Add assertions that the new 100k train experiment composes with `readout_steps=[10000,...,100000]`.
- Add assertions that the new eval leaf defaults to full held-out eval (`eval_batches=0`).

**Step 2: Run tests to verify RED**
Run: `pytest tests/contract/test_config_contract.py -q`
Expected: FAIL on missing leaves / missing assertions.

**Step 3: Write minimal config leaves**
- Create the data and experiment leaves with exact values required for the clean-100k unified row.

**Step 4: Run tests to verify GREEN**
Run: `pytest tests/contract/test_config_contract.py -q`
Expected: PASS for the new config assertions.

### Task 2: Add UnifiedTask staged-checkpoint retention

**Files:**
- Modify: `src/tasks/unified_task.py`
- Modify: `tests/unified/test_unified_smoke.py`
- Modify: `tests/evaluation/test_unified_eval_surface.py`

**Step 1: Write failing retention test**
- Add a focused test proving unified training can preserve additive readout checkpoints every 10000 steps plus final.
- Add a focused test for periodic rolling checkpoint retention if we keep that surface on UnifiedTask.
- Ensure tests distinguish final checkpoint from readout checkpoints.

**Step 2: Run tests to verify RED**
Run: `pytest tests/unified/test_unified_smoke.py tests/evaluation/test_unified_eval_surface.py -q`
Expected: FAIL because UnifiedTask does not yet provide the required retention behavior.

**Step 3: Implement minimal UnifiedTask retention logic**
- Extend UnifiedTask checkpoint helpers so unified runs preserve configured readout checkpoints.
- If periodic rolling retention is retained, implement it in UnifiedTask instead of TTSTask.
- Keep final checkpoint save unchanged.

**Step 4: Run tests to verify GREEN**
Run: `pytest tests/unified/test_unified_smoke.py tests/evaluation/test_unified_eval_surface.py -q`
Expected: PASS.

### Task 3: Expand unified eval metrics for 100k comparisons

**Files:**
- Modify: `src/tasks/unified_task.py`
- Modify: `tests/evaluation/test_unified_eval_surface.py`
- Modify: `docs/implementation_runbook.md`

**Step 1: Write failing eval-surface tests**
- Add tests asserting the unified eval summary includes the complete ASR+TTS metric set we need for 100k comparison.
- At minimum cover:
  - ASR loss / WER / CER / non-empty / greedy / beam / decode samples
  - TTS TF + FR intelligibility, mel L1, mel SSIM, duration ratio, collapse rate, finite/non-silent rates, artifact counts
  - explicit eval dataset metadata where practical

**Step 2: Run tests to verify RED**
Run: `pytest tests/evaluation/test_unified_eval_surface.py -q`
Expected: FAIL on missing summary fields.

**Step 3: Implement the missing summary fields minimally**
- Add only the fields needed for the comparison table and runbook.
- Do not refactor unrelated evaluation logic.

**Step 4: Run tests to verify GREEN**
Run: `pytest tests/evaluation/test_unified_eval_surface.py -q`
Expected: PASS.

### Task 4: Enable real W&B online defaults for the new run surface

**Files:**
- Inspect/modify only if needed: `src/train.py`, `src/evaluate.py`, `configs/logging/*`, launcher scripts
- Test: existing targeted config / dry-run checks

**Step 1: Verify current logging contract**
- Confirm how `logging.mode=online` maps to W&B.
- Confirm env-based API key discovery works.

**Step 2: Add minimal fixes only if RED appears**
- If the current surface still degrades to offline with a valid API key, add the smallest fix necessary.
- Otherwise do not churn the logging stack.

**Step 3: Verify with dry-run / short command evidence**
Run a short train/eval dry-run with `WANDB_API_KEY` exported.
Expected: W&B online initialization path is used cleanly.

### Task 5: Validate the full clean 100k unified row surface

**Files:**
- Modify docs if behavior changes: `docs/research_plan.md`, `docs/technical_design.md`, `docs/implementation_runbook.md`

**Step 1: Run dedicated dry-runs**
Run:
- `python -m src.train task=unified_speecht5_u3_full_share data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment model=unified_speecht5_u3_full_share trainer=phasea_unified_speecht5_faithful experiment=phasea_unified_speecht5_u3_full_share_clean100k runtime=single_gpu logging.mode=disabled trainer.max_steps=0 experiment.training_modalities=joint`
- `python -m src.evaluate task=unified_speecht5_u3_full_share data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment model=unified_speecht5_u3_full_share experiment=phasea_unified_speecht5_u3_full_share_clean100k_eval runtime=single_gpu logging.mode=disabled experiment.dry_run=true`

**Step 2: Run targeted tests**
Run:
- `pytest tests/contract/test_config_contract.py tests/evaluation/test_unified_eval_surface.py tests/unified/test_speecht5_u3_full_share.py tests/unified/test_unified_smoke.py -q`
- `git diff --check`

**Step 3: Summarize implementation readiness**
- Report exact new surfaces
- Report whether the row is ready for a fresh 100k unified experiment worktree

# Single-Task Family Baselines Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace invalid modality-disabled controls with dedicated ASR/TTS single-task family baselines that preserve each unified variant's active route structure and support clean, matched unified-vs-single-task comparisons.

**Architecture:** Implement four dedicated single-task model surfaces: full-shared ASR, factorized ASR, full-shared TTS, and factorized TTS. Each should instantiate only the task-relevant route, use official-base converted initialization, and run under `ASRTask` or `TTSTask` rather than `UnifiedTask`.

**Tech Stack:** Python, PyTorch, Hugging Face SpeechT5, Hydra, pytest.

---

### Task 1: Add failing tests for the new family-baseline surfaces

**Files:**
- Create: `tests/baselines/test_single_task_family_baselines.py`
- Reference: `tests/baselines/test_asr_family_controls.py`
- Reference: `tests/unified/test_full_shared_baseline.py`

**Step 1: Write failing tests**

Add tests that assert:

- new model names compose through Hydra:
  - `full_shared_asr_family_baseline`
  - `factorized_asr_family_baseline`
  - `full_shared_tts_family_baseline`
  - `factorized_tts_family_baseline`
- ASR family baselines use `ASRTask`
- TTS family baselines use `TTSTask`
- obsolete control names are no longer present in the active contract
- one-step train/eval smoke composes for one ASR family baseline and one TTS family baseline

**Step 2: Run tests to verify they fail**

Run:

```bash
pytest tests/baselines/test_single_task_family_baselines.py -q
```

Expected: FAIL because the new model names and configs do not exist yet.

### Task 2: Implement dedicated ASR family baseline models

**Files:**
- Create: `src/models/baselines/asr_family_baselines.py`
- Modify: `src/models/registry.py`
- Modify: `src/tasks/asr_task.py`
- Modify: `configs/model/default.yaml`
- Create: `configs/model/full_shared_asr_family_baseline.yaml`
- Create: `configs/model/factorized_asr_family_baseline.yaml`

**Step 1: Write the minimal model classes**

Implement:

- `FullSharedASRFamilyBaselineModel`
- `FactorizedASRFamilyBaselineModel`

They should:

- instantiate only the ASR route,
- load official-base converted modules for the ASR path,
- expose the same ASR forward/generate contract expected by `ASRTask`,
- report metadata with the new row/model names.

**Step 2: Run the new tests**

Run:

```bash
pytest tests/baselines/test_single_task_family_baselines.py -q -k asr
```

Expected: fewer failures, moving from missing surface to behavior-level failures.

### Task 3: Implement dedicated TTS family baseline models

**Files:**
- Create: `src/models/baselines/tts_family_baselines.py`
- Modify: `src/models/registry.py`
- Modify: `src/tasks/tts_task.py`
- Create: `configs/model/full_shared_tts_family_baseline.yaml`
- Create: `configs/model/factorized_tts_family_baseline.yaml`

**Step 1: Write the minimal model classes**

Implement:

- `FullSharedTTSFamilyBaselineModel`
- `FactorizedTTSFamilyBaselineModel`

They should:

- instantiate only the TTS route,
- preserve continuous speaker conditioning,
- load official-base converted TTS-side modules,
- expose the forward/generate contract expected by `TTSTask`.

**Step 2: Run the new tests**

Run:

```bash
pytest tests/baselines/test_single_task_family_baselines.py -q -k tts
```

Expected: TTS surface tests now fail only on remaining config/contract gaps.

### Task 4: Replace old control configs with new family-baseline configs

**Files:**
- Delete: `configs/model/full_shared_asr_control.yaml`
- Delete: `configs/model/factorized_asr_control.yaml`
- Delete: `configs/experiment/phasea_full_shared_baseline_clean100k_asr_only.yaml`
- Delete: `configs/experiment/phasea_full_shared_baseline_clean100k_asr_only_eval.yaml`
- Delete: `configs/experiment/phasea_factorized_baseline_clean100k_asr_only.yaml`
- Delete: `configs/experiment/phasea_factorized_baseline_clean100k_asr_only_eval.yaml`
- Delete: old modality-disabled TTS-only experiment surfaces
- Create: dedicated `*_family_baseline_*` experiment surfaces for ASR and TTS
- Modify: `tests/contract/test_config_contract.py`
- Modify: `tests/contract/test_entrypoints.py`

**Step 1: Write failing contract updates**

Update tests to require the new family-baseline names and to stop expecting the old invalid control surfaces.

**Step 2: Run tests to verify the contract fails**

Run:

```bash
pytest tests/contract/test_config_contract.py tests/contract/test_entrypoints.py -q
```

Expected: FAIL on missing configs or obsolete registry entries.

**Step 3: Implement the config and registry changes**

Add dedicated experiment surfaces for:

- `phasea_full_shared_asr_family_baseline_clean100k`
- `phasea_full_shared_asr_family_baseline_clean100k_eval`
- `phasea_factorized_asr_family_baseline_clean100k`
- `phasea_factorized_asr_family_baseline_clean100k_eval`
- `phasea_full_shared_tts_family_baseline_clean100k`
- `phasea_full_shared_tts_family_baseline_clean100k_eval`
- `phasea_factorized_tts_family_baseline_clean100k`
- `phasea_factorized_tts_family_baseline_clean100k_eval`

### Task 5: Verify end-to-end dry-runs and one-step smokes

**Files:**
- Reuse the files above

**Step 1: Run targeted tests**

Run:

```bash
pytest tests/baselines/test_single_task_family_baselines.py tests/contract/test_config_contract.py tests/contract/test_entrypoints.py -q
```

Expected: PASS.

**Step 2: Run dry-runs**

Run:

```bash
python -m src.train task=asr_only model=full_shared_asr_family_baseline experiment=phasea_full_shared_asr_family_baseline_clean100k trainer.max_steps=0
python -m src.train task=tts_only model=full_shared_tts_family_baseline experiment=phasea_full_shared_tts_family_baseline_clean100k trainer.max_steps=0
python -m src.evaluate task=asr_only model=full_shared_asr_family_baseline experiment=phasea_full_shared_asr_family_baseline_clean100k_eval experiment.dry_run=true
python -m src.evaluate task=tts_only model=full_shared_tts_family_baseline experiment=phasea_full_shared_tts_family_baseline_clean100k_eval experiment.dry_run=true
```

Expected: all return dry-run summaries without contract errors.

**Step 3: Run bounded validation**

Run:

```bash
python -m src.train task=asr_only model=full_shared_asr_family_baseline experiment=phasea_full_shared_asr_family_baseline_clean100k trainer.max_steps=20000
python -m src.train task=asr_only model=factorized_asr_family_baseline experiment=phasea_factorized_asr_family_baseline_clean100k trainer.max_steps=20000
python -m src.train task=tts_only model=full_shared_tts_family_baseline experiment=phasea_full_shared_tts_family_baseline_clean100k trainer.max_steps=20000
python -m src.train task=tts_only model=factorized_tts_family_baseline experiment=phasea_factorized_tts_family_baseline_clean100k trainer.max_steps=20000
```

Gate on `10k/20k` quick eval before launching any new `100k`.

### Task 6: Update reporting artifacts

**Files:**
- Modify: `docs/reports/unified_baseline_eval_ledger.md`
- Modify: `docs/ablation_matrix.md`
- Modify: `docs/research_plan.md`

**Step 1: Add the new single-task family anchor names**

Record the new comparison contract:

- unified vs dedicated family anchor within each variant

**Step 2: Remove references to invalid modality-disabled controls**

Make the reporting language match the new experimental design.

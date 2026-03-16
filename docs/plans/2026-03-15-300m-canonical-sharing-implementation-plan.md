# 300M Canonical Sharing Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implement a new `300M` SpeechT5-like canonical unified family with `unified_full_share`, `unified_shared_trunk`, and `unified_factorized_content_only` while preserving the current Phase A launch surface.

**Architecture:** Add a new canonical component stack under `src/models/unified/` and wire the three controlled sharing variants to the same family-level interfaces, tokenizer, logging, and evaluation path. Keep the current toy-scale exploratory unified models intact until the canonical family is verified.

**Tech Stack:** Python 3.11, PyTorch, Hydra, pytest, W&B

---

### Task 1: Lock The Canonical Contract In Tests

**Files:**
- Create: `tests/unified/test_canonical_sharing_family.py`
- Modify: `tests/contract/test_config_contract.py`

**Step 1: Write the failing tests**

Add tests that assert:

- the three new model leaves compose
- the three new task leaves compose
- each row reports the expected model name
- each row lands inside the `296M +- 5M` target band

**Step 2: Run test to verify it fails**

Run: `pytest tests/contract/test_config_contract.py tests/unified/test_canonical_sharing_family.py -q`

Expected: FAIL because the new configs and model classes do not exist yet.

### Task 2: Add Canonical Shared Components

**Files:**
- Create: `src/models/unified/canonical_components.py`
- Create: `src/models/unified/canonical_utils.py`

**Step 1: Add reusable modules**

Create reusable components for:

- speech frontend and speech prenet
- text embedding and text prenet
- configurable encoder block stack
- configurable decoder block stack
- speaker/reference encoder
- parameter counting helper

**Step 2: Add unit-level shape tests**

Extend `tests/unified/test_canonical_sharing_family.py` with shape assertions for the shared components.

### Task 3: Implement `unified_full_share`

**Files:**
- Create: `src/models/unified/canonical_full_share.py`
- Modify: `src/models/unified/__init__.py`

**Step 1: Implement the continuous full-share row**

Support:

- ASR forward
- TTS forward
- exposed metadata for parameter count and row name

**Step 2: Run targeted tests**

Run: `pytest tests/unified/test_canonical_sharing_family.py -q`

Expected: partial PASS with failures remaining for the other rows.

### Task 4: Implement `unified_shared_trunk`

**Files:**
- Create: `src/models/unified/canonical_shared_trunk.py`
- Modify: `src/models/unified/__init__.py`

**Step 1: Implement the shared-trunk row**

Wire:

- one private encoder edge block per source modality
- shared encoder and decoder middle blocks
- one private decoder tail per target modality

**Step 2: Extend tests**

Add assertions that:

- ASR and TTS hit the correct private edge modules
- shared middle blocks are reused across both tasks

### Task 5: Implement `unified_factorized_content_only`

**Files:**
- Create: `src/models/unified/canonical_factorized_content_only.py`
- Modify: `src/models/unified/__init__.py`

**Step 1: Implement the factorized hypothesis row**

Support:

- explicit `z_c`
- explicit `z_a`
- no `z_a` access from any shared block
- TTS-only acoustic renderer and injection

**Step 2: Add invariance tests**

Add tests that assert:

- ASR outputs do not depend on `z_a`
- TTS uses `z_a`
- the row stays inside the canonical parameter budget

### Task 6: Add Hydra Leaves And Registry Integration

**Files:**
- Create: `configs/model/unified_full_share_300m.yaml`
- Create: `configs/model/unified_shared_trunk_300m.yaml`
- Create: `configs/model/unified_factorized_content_only_300m.yaml`
- Create: `configs/task/unified_factorized_content_only.yaml`
- Create: `configs/experiment/unified_canonical_ablation.yaml`
- Modify: `src/models/registry.py`
- Modify: `src/tasks/unified_task.py`

**Step 1: Register the new canonical rows**

Keep the old exploratory names intact, but add new canonical names for the new family.

**Step 2: Verify Hydra composition**

Run: `pytest tests/contract/test_config_contract.py -q`

Expected: PASS for the new model and task leaves.

### Task 7: Add Logging, Evaluation, And Reported Metadata

**Files:**
- Modify: `src/tasks/unified_task.py`
- Modify: `tests/unified/test_unified_smoke.py`
- Modify: `tests/contract/test_wandb_logging.py`

**Step 1: Log canonical-family metadata**

Log:

- row name
- sharing regime
- total parameter count
- shared parameter count
- private parameter count
- whether `z_a` exists

**Step 2: Add smoke coverage**

Cover:

- one ASR batch forward
- one TTS batch forward
- one 2-step train smoke

### Task 8: Retarget The Docs And Launch Guidance

**Files:**
- Modify: `docs/research_plan.md`
- Modify: `docs/technical_design.md`
- Modify: `docs/ablation_matrix.md`
- Modify: `docs/implementation_runbook.md`

**Step 1: Align naming**

Use `unified_factorized_content_only` for the canonical hypothesis row and explicitly label the older `unified_factorized` row as exploratory.

**Step 2: Add the new source-of-truth links**

Point the runbook to the canonical design and this implementation plan.

### Task 9: Verification Sweep

**Files:**
- No new files

**Step 1: Run contract and smoke tests**

Run:

- `pytest tests/contract/test_config_contract.py tests/unified/test_canonical_sharing_family.py tests/unified/test_unified_smoke.py -q`

Expected:

- all canonical family tests pass
- existing Phase A contract tests still pass

**Step 2: Run a parameter-count printout**

Add a one-shot verification command or test assertion that prints the total counts for all three canonical rows and verifies they are inside the target band.

### Task 10: Optional Second-Round Control

**Files:**
- Create later only if the first three rows are stable

Do not implement now:

- `private_tts_tail_control`
- GRL
- speaker auxiliary losses
- F0 or energy losses
- injection-position sweeps

Those belong only after the three-row mechanism table is stable.

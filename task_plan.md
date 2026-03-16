# Task Plan

## Goal

Reset the repository around a usable-regime-first unified ASR/TTS project:

- Phase A establishes a minimally usable unified baseline with held-out decode behavior that is not empty or degenerate.
- Phase B compares latent-sharing strategies only after that usable regime exists.

## Phases

| Phase | Status | Notes |
| --- | --- | --- |
| Inspect current repo state, docs, configs, and launchers | completed | Current active surface is still proxy-first / factorization-first. |
| Identify reusable versus blocking platform pieces | completed | Hydra/runtime/loaders/eval scaffolding are reusable; TTS inference and held-out speaker conditioning are not yet usable-regime ready. |
| Write new reset plan and cleanup plan | completed | New source-of-truth reset design lives in `docs/plans/2026-03-11-usable-regime-reset-design.md`. |
| Retarget active docs and metadata away from proxy-first framing | completed | README, PLAN, research/design/runbook docs, and project metadata were updated. |
| Relabel older paper/proxy artifacts as legacy | completed | Prior results remain preserved but are no longer presented as the mainline. |
| Add Phase A TTS inference/eval redesign with tests first | completed | Implemented baseline and shared-trunk free-running TTS evaluation, stable LibriTTS speaker IDs, usable-regime TTS metrics, and artifact saving. |
| Add explicit Phase A holdout configs and checkpoint-backed `asr_only` held-out evaluation | completed | Batch U0 now has fixed Phase A data leaves plus checkpoint-backed held-out eval for all three planned runs. |

## Errors / Constraints

| Item | Status | Resolution |
| --- | --- | --- |
| `planning-with-files` session catchup script path from the provided skill does not exist on this machine | observed | Continued with manual repo inspection and created root planning files directly. |
| Current TTS path depends on ground-truth `mel_lens` during forward/eval | resolved for baseline/shared-trunk eval | Baseline and shared-trunk now support free-running TTS generation; factorized/full-share remain diagnostic-only for TTS eval. |
| Current TTS speaker IDs are dataset-local per split | resolved for numeric LibriTTS speaker keys | Speaker IDs now use stable numeric corpus speaker keys, which is sufficient for the LibriTTS-style Phase A path. |
| `asr_only` had no checkpoint-backed held-out evaluation path | resolved | `asr_only` now saves checkpoints and evaluates held-out decode with blank, non-empty, WER/CER, and decode-sample outputs. |
| Current active mainline still reflects a pre-ESPnet2 usable-regime reset with toy-scale budgets and toy-scale model sizes | observed on 2026-03-12 | New reset plan elevates ESPnet2-style recipe discipline and explicitly replaces the previous `15000`/`20000`-step Phase A defaults. |

## 2026-03-12 ESPnet2 Reset

| Phase | Status | Notes |
| --- | --- | --- |
| Audit current active mainline against the requested ESPnet2-style reset | completed | Current docs still describe a usable-regime reset, but not the new ESPnet2-style baseline-first discipline or the tighter gates. |
| Inspect current results, capacity, scripts, and outputs for cleanup planning | completed | Current models are extremely small (`126k` ASR, `284k` TTS, `210k` unified shared-trunk) and current launchers still foreground legacy factorized batches. |
| Check official ESPnet2 reference recipes for scale signals | completed | LibriSpeech ASR reference is a `116.15M` conformer with `50` epochs on `train_960`; LibriTTS FastSpeech2 uses `250k` updates and VITS uses `1M` iterations. |
| Write new ESPnet2-style Phase A reset design and cleanup classification | completed | New source-of-truth design added at `docs/plans/2026-03-12-espnet2-phasea-reset-design.md`. |
| Execute the planned Phase A reset in code, configs, docs, and launchers | completed | Added Phase A trainer and experiment leaves, upgraded default model capacities, added baseline resume support, and replaced the active batch launcher. |
| Archive or relabel exploratory docs, scripts, outputs, and stale logs | completed | Legacy material now lives under `docs/legacy/`, `scripts/legacy/`, and `outputs/legacy/`; stale logs and `outputs/unified_ablation` were removed. |
| Verify the implementation and assess launch readiness | completed | `pytest -q` passed, but the actual external LibriTTS `eval-heldout` split is still missing under the configured raw data root. |
| Define the future `300M` canonical sharing family and implementation docs | completed | Added the canonical design, implementation plan, and Phase B doc alignment around `unified_factorized_content_only`. |
| Prepare a clean implementation worktree with legacy cleanup | completed | Renamed archive paths to `legacy`, moved old small `full_share` and `factorized_share` implementations under `src/models/unified/legacy/`, synced local manifests into the worktree, and verified the implementation worktree with `89 passed`. |

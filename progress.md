# Progress

## 2026-03-11

- Audited the current repo state, docs, configs, scripts, and task code.
- Confirmed the workspace is still an uncommitted bootstrap branch, so current files are treated as editable working artifacts rather than frozen history.
- Identified the main platform gap for the reset:
  - TTS is currently teacher-forced reconstruction, not inference-capable synthesis
  - held-out multi-speaker TTS eval is not semantically valid with the current speaker ID mapping
- Wrote a new usable-regime-first reset plan in `docs/plans/2026-03-11-usable-regime-reset-design.md`.
- Retargeted the active project-facing docs and metadata so the factorized staged/ramped proxy-first story is no longer the mainline objective.
- Relabeled existing results/paper/stronger-validation documents as legacy artifacts to preserve them without letting them define the new project direction.
- Added failing tests for:
  - stable LibriTTS speaker IDs across split-specific datasets
  - baseline TTS free-running synthesis and usable-regime evaluation outputs
  - shared-trunk unified evaluation with TTS usable-regime metrics and artifacts
- Implemented stable LibriTTS speaker IDs, TTS metadata collators, free-running TTS generation for the baseline and shared-trunk models, checkpoint-backed `tts_only` evaluation, and shared-trunk TTS usable-regime evaluation outputs.
- Verified the new behavior with targeted red-green test cycles, then ran:
  - `pytest tests/contract tests/evaluation tests/baselines/test_baseline_smoke.py tests/unified/test_unified_smoke.py -q`
  - result: `71 passed`
- Added the last Batch U0 readiness pieces:
  - explicit Phase A Hydra data leaves for speaker-preserving LibriTTS holdout and LibriSpeech `dev-clean`
  - `phasea_eval` experiment leaf for checkpoint-backed held-out evaluation
  - split-aware held-out dataloaders for `tts_only` and `unified_shared_trunk`
  - checkpoint-backed `asr_only` evaluation with blank metrics, non-empty rates, greedy/beam WER/CER, and saved decode samples
  - unified ASR decode sample export on the same artifact path
- Verified the Batch U0 execution path with:
  - `pytest tests/contract/test_config_contract.py::test_phasea_data_and_experiment_leaves_compose tests/baselines/test_baseline_smoke.py::test_tts_only_phasea_holdout_evaluation_uses_explicit_holdout_split tests/baselines/test_baseline_smoke.py::test_asr_only_evaluate_reports_heldout_decode_metrics_and_saves_samples tests/unified/test_unified_smoke.py::test_unified_shared_trunk_phasea_holdout_evaluation_uses_explicit_tts_eval_split -q`
  - result: `4 passed`
  - `pytest tests/contract tests/evaluation tests/baselines/test_baseline_smoke.py tests/unified/test_unified_smoke.py -q`
  - result: `75 passed`

## 2026-03-12

- Re-audited the repo under the new request to reset the project around an ESPnet2-style usable-regime baseline strategy.
- Inspected active docs, Hydra configs, model configs, launcher scripts, and the latest Phase A output summaries.
- Verified that the current active mainline is still too toy-scale for the newly requested gates:
  - model capacities are sub-megaparameter
  - launcher namespace is still legacy-ablation-heavy
  - `asr_only` and `unified_shared_trunk` are still far from the required ASR gate
- Checked official ESPnet2 recipe references to anchor the new budget recommendation.
- Wrote a new source-of-truth design document:
  - `docs/plans/2026-03-12-espnet2-phasea-reset-design.md`
- Updated root planning files so the current task state, findings, and cleanup classification are preserved on disk.
- Added new Phase A trainer leaves, experiment leaves, and larger active default model configs.
- Added checkpoint-resume support for `asr_only` and `tts_only`.
- Added the new active batch launcher:
  - `scripts/run_phasea_u0_reset.sh`
- Rewrote the active mainline docs and added:
  - `environment.yml`
  - `docs/legacy/README.md`
  - `scripts/legacy/README.md`
  - `outputs/legacy/README.md`
- Archived exploratory docs, launchers, and outputs under explicit legacy directories.
- Removed stale active-surface artifacts:
  - `outputs/unified_ablation`
  - archived `phase2b` log directory
- Verified the implementation with:
  - `pytest -q`
  - result: `81 passed in 177.84s`
- Checked external dataset readiness:
  - LibriSpeech train and dev roots exist
  - LibriTTS train root exists
  - LibriTTS `eval-heldout` under the train root does not yet exist

## 2026-03-15

- Re-audited the exploratory `unified_factorized` implementation and config surface.
- Confirmed that the old factorized row mixes the intended content/acoustic split with GRL and auxiliary disentanglement losses.
- Designed a cleaner future hypothesis row:
  - `unified_factorized_content_only`
  - shared `z_c`
  - private `z_a`
  - no required regularization bundle in the first mechanism table
- Wrote the new Phase B source-of-truth design doc:
  - `docs/plans/2026-03-15-300m-canonical-sharing-design.md`
- Wrote the later implementation handoff plan:
  - `docs/plans/2026-03-15-300m-canonical-sharing-implementation-plan.md`
- Aligned the active mainline docs with the canonical-sharing terminology:
  - `docs/research_plan.md`
  - `docs/technical_design.md`
  - `docs/ablation_matrix.md`
  - `docs/implementation_runbook.md`
- Renamed archive directories from `exploratory` to `legacy` and updated root references:
  - `docs/legacy/`
  - `scripts/legacy/`
  - `outputs/legacy/`
  - `README.md`
  - `PLAN.md`
- Archived the old small unified model implementations under:
  - `src/models/unified/legacy/`
  - original `src/models/unified/full_share.py` and `src/models/unified/factorized_share.py` now act as compatibility shims
- Updated the launcher archive contract test to the new `legacy` path naming.
- Created an implementation worktree:
  - `/data0/determined/users/andywu/workplace/.worktrees/canonical-sharing-300m-impl`
- Synced local ignored `data/manifests/` into that worktree so the local Phase A tests could run there.
- Verified the implementation worktree with:
  - `pytest -q`
  - result: `89 passed in 217.63s`

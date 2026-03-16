# Findings

## 2026-03-11

- The repository already has reusable infrastructure:
  - Hydra config tree
  - GPU `2,3` launcher/runtime contracts
  - W&B logging hooks
  - LibriSpeech and LibriTTS dataset loaders
  - unified checkpoint-backed evaluation and probe entrypoints
- The current public framing is still factorized-first and proxy-first across `README.md`, `PLAN.md`, `docs/research_plan.md`, `docs/results_summary.md`, and `docs/paper_results_draft.md`.
- ASR evaluation is more mature than TTS evaluation:
  - unified eval already computes greedy/beam hypotheses, blank metrics, WER, and CER
  - this is enough to gate decode collapse once training is strong enough
- TTS evaluation is not yet usable-regime ready:
  - current baseline and unified TTS forward paths require ground-truth `mel_lens`
  - current eval reports teacher-forced mel reconstruction only
  - there is no text-only synthesis path, audio artifact export, or usable/non-degenerate synthesis gate
- Held-out TTS evaluation also has a speaker-conditioning issue:
  - `LibriTTSDataset` remaps speaker IDs separately per dataset instance
  - a checkpoint trained on train speakers cannot interpret `dev-clean` speaker IDs consistently
- The repo is therefore sufficient as a research scaffold, but not yet sufficient as a usable unified comparison platform without redesign in the TTS inference/eval path and held-out speaker-conditioning protocol.

## 2026-03-11 Phase A Implementation

- The clean red-cycle failures matched the intended implementation surface exactly:
  - unstable LibriTTS speaker IDs across split-specific datasets
  - no `generate` path on the TTS baseline
  - no checkpoint-backed baseline TTS evaluation path
  - no shared-trunk TTS usable-metric/artifact path in unified evaluation
- Stable TTS speaker semantics are now based on corpus speaker keys when they are numeric, which is sufficient for LibriTTS-style speaker IDs and consistent across split-specific dataset instances.
- Baseline `tts_only` now supports:
  - checkpoint save/load
  - text-only synthesis without ground-truth `mel_lens`
  - usable-regime TTS evaluation metrics
  - saved `.wav` and `.pt` artifacts
- `unified_shared_trunk` now supports the same usable-regime TTS evaluation path while preserving existing unified ASR blank/non-empty/greedy/beam metrics.
- Factorized and full-share models were not pulled back into the Phase A mainline; unified evaluation falls back to teacher-forced TTS diagnostics for models without a generation path.

## 2026-03-11 Batch U0 Readiness

- Phase A held-out semantics are now encoded in explicit Hydra leaves rather than informal overrides:
  - `configs/data/librispeech_phasea_clean100_devclean.yaml`
  - `configs/data/libritts_phasea_clean100_holdout.yaml`
  - `configs/data/unified_phasea_clean100_holdout.yaml`
  - `configs/experiment/phasea_eval.yaml`
- `tts_only` evaluation now reads `data.eval_split` when present, so the speaker-preserving LibriTTS holdout is the actual evaluation surface rather than a documented intention.
- `unified_shared_trunk` evaluation now reads `data.asr.eval_split` and `data.tts.eval_split`, so held-out ASR decode and held-out TTS synthesis are aligned under one Phase A config.
- `asr_only` now has a checkpoint-backed held-out evaluation path with:
  - CTC loss
  - blank argmax rate
  - blank probability mass
  - greedy/beam non-empty rates
  - greedy/beam WER and CER
  - saved decode samples in `decode_samples.json`
- With these pieces in place, Batch U0 is a launch-ready execution batch rather than a plan-only placeholder.

## 2026-03-12 ESPnet2-Style Reset Findings

- The current repo is reusable as a scaffold, but the active Phase A defaults are still much too small for the new baseline-first goal:
  - `configs/model/asr_ctc.yaml`: about `126k` parameters
  - `configs/model/tts_mel.yaml`: about `284k` parameters
  - `configs/model/unified_shared_trunk.yaml`: about `210k` parameters
- The current Phase A output evidence is consistent with a recipe-and-capacity problem, not a mechanism problem:
  - `tts_only` already passes basic validity heuristics at `15000` steps
  - `asr_only` remains far from the requested usable gate on LibriSpeech `dev-clean`
  - `unified_shared_trunk` remains clearly unusable on ASR even though its TTS validity heuristics look acceptable
- Existing launcher and output naming still foreground the old legacy narrative:
  - `scripts/run_ablation_suite.sh`
  - `scripts/run_stronger_validation_batch.sh`
  - `scripts/run_phase2b_recipe_revision_batch.sh`
  - `outputs/ablation_batch*`
  - `outputs/phase2_stronger_validation_20260311`
  - `outputs/phase2b_recipe_revision_20260311`
- Official ESPnet2 recipe signals justify materially larger Phase A budgets:
  - LibriSpeech ASR Conformer recipe: `50` epochs, `116.15M` parameters, `train_960`
  - LibriTTS FastSpeech2 recipe: `250000` updates
  - LibriTTS VITS recipe: `1000000` iterations on `train-clean-460`
- Inference from those references:
  - the current `15000` to `20000`-step budgets are not realistic for the requested usable-regime gate
  - a practical minimum for this repo on GPUs `2,3` is closer to `80k` / `100k` / `120k` steps for ASR / TTS / unified shared-trunk
  - the model family needs to move into at least the low tens of millions of parameters, not remain below `1M`

## 2026-03-12 Execution Findings

- Active Phase A trainer leaves now encode the planned budgets directly:
  - `configs/trainer/phasea_asr.yaml`
  - `configs/trainer/phasea_tts.yaml`
  - `configs/trainer/phasea_unified.yaml`
- Active Phase A experiment leaves now encode the planned run identities and readout schedules:
  - `configs/experiment/phasea_asr_baseline.yaml`
  - `configs/experiment/phasea_tts_baseline.yaml`
  - `configs/experiment/phasea_unified_shared_trunk.yaml`
- Active default model configs now land in the intended credible-capacity band:
  - `asr_ctc`: about `17.4M` params
  - `tts_mel`: about `18.2M` params
  - `unified_shared_trunk`: about `16.8M` params
- `asr_only` and `tts_only` now support checkpoint resume, which makes progressive readout launchers viable without retraining from scratch.
- The active launcher surface is now Phase-A-first:
  - new: `scripts/run_phasea_u0_reset.sh`
  - archived: `scripts/legacy/run_ablation_suite.sh`
  - archived: `scripts/legacy/run_stronger_validation_batch.sh`
  - archived: `scripts/legacy/run_phase2b_recipe_revision_batch.sh`
- Active docs now point to the new Phase A source of truth and use conda-first environment setup through `environment.yml`.
- The remaining non-code blocker is external data state:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/train/train-clean-100` exists
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/dev/dev-clean` exists
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train/train-clean-100` exists
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train/eval-heldout` is missing
- Conclusion:
  - the repository implementation is ready
  - the first Phase A batch is not fully launch-ready until the external `eval-heldout` TTS split exists

## 2026-03-15 Canonical Sharing Findings

- The older exploratory `unified_factorized` row is not identical to the desired Phase B hypothesis row:
  - it already separates `z_c` and `z_a`
  - but it also bundles GRL plus speaker/F0/energy auxiliary losses into the row definition
- For the first controlled sharing-boundary table, the cleaner mechanism definition is:
  - `unified_factorized_content_only`
  - shared `z_c`
  - private `z_a`
  - no required disentanglement regularizers in the structure definition
- A SpeechT5-like continuous encoder-decoder is the best canonical family for the internal mechanism study because:
  - it supports clean full-share and shared-trunk variants
  - it supports a private TTS acoustic path without changing representation family
  - it keeps the comparison aligned with the project's content-vs-acoustic boundary question
- The recommended first internal Phase B comparison surface is exactly:
  - `unified_full_share`
  - `unified_shared_trunk`
  - `unified_factorized_content_only`
- Additional rows such as GPA-like discrete full-share, GRL variants, injection sweeps, and latent-size sweeps should stay out of the first controlled table.

## 2026-03-15 Legacy Cleanup And Worktree Findings

- The previous archive naming `exploratory` was still reflected in user-facing docs and one contract test even after the mainline had moved on.
- Renaming the archive surfaces to `legacy` is safe for docs and scripts:
  - `docs/legacy/`
  - `scripts/legacy/`
  - `outputs/legacy/`
- The old small `full_share` and `factorized_share` implementations can be archived without breaking imports by moving their real code under `src/models/unified/legacy/` and leaving compatibility shims at the original import paths.
- The implementation worktree created at `.worktrees/canonical-sharing-300m-impl` does not automatically inherit local ignored data artifacts.
- This repo currently depends on local ignored manifests for some tests:
  - `data/manifests/libritts_train_clean_100_phasea_holdout.tsv`
  - `data/manifests/libritts_train_clean_100_phasea_holdout_summary.json`
- After copying `data/manifests/` into the worktree and updating the one outdated launcher-archive test, the full suite passed in the worktree:
  - `89 passed`

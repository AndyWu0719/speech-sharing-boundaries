# Implementation Runbook

## Environment

Use the project conda environment:

```bash
conda activate unified-asr-tts
```

Default workflow:

- Hydra for all entrypoints
- `torchrun` launch path
- GPUs `2,3` unless explicitly overridden
- W&B online by default

## Active Entry Points

- train:
  - `python -m src.train ...`
- evaluate:
  - `python -m src.evaluate ...`
- probe:
  - `python -m src.probe ...`

Launcher wrappers:

- [scripts/launch_train.sh](../scripts/launch_train.sh)
- [scripts/launch_eval.sh](../scripts/launch_eval.sh)
- [scripts/run_probes.sh](../scripts/run_probes.sh)

## Active Code Surfaces

Current source of truth:

- [docs/research_plan.md](research_plan.md)
- [docs/technical_design.md](technical_design.md)
- [docs/ablation_matrix.md](ablation_matrix.md)
- [docs/project_naming.md](project_naming.md)
- [docs/reports/2026-03-23-u3-full-share-clean100k-devclean-summary.md](reports/2026-03-23-u3-full-share-clean100k-devclean-summary.md)

## Current Baseline Commands

### ASR anchor

```bash
python -m src.train \
  task=asr_only \
  data=librispeech_phasea_clean100_devclean \
  model=asr_speecht5_warmstart_a1 \
  trainer=phasea_asr_warmstart \
  experiment=phasea_asr_warmstart_a1
```

### TTS warm-start anchor

```bash
python -m src.train \
  task=tts_only \
  data=libritts_phasea_clean100_holdout \
  model=tts_speecht5_warmstart_a1 \
  trainer=phasea_tts_warmstart \
  experiment=phasea_tts_warmstart_a1
```

### Unified full-share clean100k

```bash
python -m src.train \
  task=full_shared_baseline \
  data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment \
  model=full_shared_baseline \
  trainer=phasea_unified_speecht5_faithful_100k \
  experiment=phasea_full_shared_baseline_clean100k
```

### Unified staged eval

Full eval:

```bash
python -m src.evaluate \
  task=full_shared_baseline \
  data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment \
  model=full_shared_baseline \
  trainer=phasea_unified_speecht5_faithful_100k \
  experiment=phasea_full_shared_baseline_clean100k_eval \
  experiment.checkpoint_path=<checkpoint>
```

Checkpoint sweep eval:

```bash
python -m src.evaluate \
  task=full_shared_baseline \
  data=unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment \
  model=full_shared_baseline \
  trainer=phasea_unified_speecht5_faithful_100k \
  experiment=phasea_full_shared_baseline_clean100k_sweep_eval \
  experiment.checkpoint_path=<checkpoint>
```

## Current Cache Surfaces

Speaker embedding cache builder:

- [scripts/build_speaker_embedding_cache.py](../scripts/build_speaker_embedding_cache.py)

Official-base conversion:

- [scripts/convert_speecht5_official_base.py](../scripts/convert_speecht5_official_base.py)

Current cache directories used by clean100k:

- dataset indexes:
  - `artifacts/dataset_indexes/librispeech`
  - `artifacts/dataset_indexes/libritts`
- speaker embeddings:
  - `artifacts/speaker_embeddings/wavlm_base_plus_sv/LibriTTS_R`
- mel cache:
  - `artifacts/mel_cache/speecht5_tts/LibriTTS_R`

## Logging Contract

All official runs should provide:

- local text logs
- periodic progress summaries
- W&B config and metrics
- checkpoint provenance

Current large-run conventions:

- train progress logged every configured `log_every_n_steps`
- eval progress can be written to a summary path during long sweeps
- W&B remains optional only for offline/debug workflows

## Checkpoint Contract

For major unified runs:

- preserve staged readout checkpoints
- preserve final checkpoint
- do not rely on a single latest checkpoint for reporting

Current full-share result interpretation:

- balanced reporting checkpoint: `step70000`
- ASR-best checkpoint: `step100000`

## Current Validation Surface

Keep these tests green when touching current baseline code:

- full-shared baseline tests
- config contract tests
- unified eval surface tests
- ASR anchor tests
- TTS control tests
- dataset index cache tests
- speaker embedding cache tests

## Next Phase Runbook

The next factorized stage must start from the current cleaned codebase and reuse:

- the same clean-only training data
- the same dev-clean evaluation protocol
- the same logging and cache surfaces
- the same official-base conversion bundle

Only after that should the sharing boundary change.

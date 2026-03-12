# Implementation Runbook

## Environment

Use conda:

```bash
conda env create -f environment.yml
conda activate unified-asr-tts
```

## Active Source Of Truth

- [docs/plans/2026-03-12-espnet2-phasea-reset-design.md](/data0/determined/users/andywu/workplace/docs/plans/2026-03-12-espnet2-phasea-reset-design.md)

## Active Phase A Leaves

- ASR: `data=librispeech_phasea_clean100_devclean`, `model=asr_ctc`, `trainer=phasea_asr`, `experiment=phasea_asr_baseline`
- TTS: `data=libritts_phasea_clean100_holdout`, `model=tts_mel`, `trainer=phasea_tts`, `experiment=phasea_tts_baseline`
- Unified: `data=unified_phasea_clean100_holdout`, `model=unified_shared_trunk`, `trainer=phasea_unified`, `experiment=phasea_unified_shared_trunk`

## Active Batch Launcher

```bash
ASR_TRAIN_ROOT=/data0/determined/users/andywu/data/raw/LibriSpeech/train \
ASR_EVAL_ROOT=/data0/determined/users/andywu/data/raw/LibriSpeech/dev \
TTS_ROOT=/data0/determined/users/andywu/data/raw/LibriTTS_R/train \
scripts/run_phasea_u0_reset.sh
```

This launcher runs:

- `asr_only` to `80000` steps, then held-out eval
- `tts_only` to `100000` steps, then held-out eval
- `unified_shared_trunk` with readouts at `40000`, `80000`, `120000`

## Smoke Verification

```bash
scripts/smoke_test.sh
```

## W&B Modes

- default: `logging.mode=online`
- offline fallback: `logging.mode=offline`
- debug: `logging.mode=disabled`

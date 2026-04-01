# Technical Design

## Active Repository Surface

The repository is intentionally reduced to the surfaces that matter for:

- the frozen SpeechT5-style full-share baseline
- the current SpeechT5-family shared-trunk baseline
- current single-task anchors and controls
- the next matched factorized implementation

Active task surfaces:

- `asr_only`
- `tts_only`
- `full_shared_baseline`
- `shared_trunk_baseline`
- `factorized_baseline`

Active model surfaces:

- `asr_speecht5_warmstart_a1`
- `tts_speecht5_external_control`
- `tts_speecht5_warmstart_a1`
- `full_shared_baseline`
- `shared_trunk_baseline`
- `factorized_baseline`

Legacy U0 shared-trunk, old U-full, repair-only unified branches, and toy ablation rows are no longer part of the active code path.

## Current Unified Architecture Family

### `full_shared_baseline`

`full_shared_baseline` keeps:

- one shared SpeechT5 encoder stack
- one shared SpeechT5 decoder stack
- official-base initialization for all alignable shared modules
- official-base initialization for all alignable route-edge modules

The implementation is split between:

- [src/models/unified/full_shared_baseline_core.py](../src/models/unified/full_shared_baseline_core.py)
- [src/models/unified/full_shared_baseline.py](../src/models/unified/full_shared_baseline.py)

`full_shared_baseline_core.py` is an internal base class for the active full-share implementation. It is not a separate experimental surface.

### ASR route

The ASR route uses:

- `microsoft/speecht5_asr`
- native seq2seq loss
- native generate path
- official processor semantics

### TTS route

The TTS route uses:

- `microsoft/speecht5_tts`
- continuous speaker conditioning
- cached external speaker embeddings
- SpeechT5 mel frontend
- SpeechT5 HiFi-GAN waveform backend for evaluation

### `shared_trunk_baseline`

`shared_trunk_baseline` reuses the same SpeechT5 family anchors, official-base
bundle, trainer surface, and evaluation stack as the other active unified rows.

Its only intended mechanism change is the sharing boundary:

- private encoder edge block per route
- shared encoder suffix
- shared decoder prefix
- private decoder tail per route
- no explicit `z_c / z_a` split

This makes it the active partial-share control between:

- `full_shared_baseline`
- `factorized_baseline`

### `factorized_baseline`

`factorized_baseline` keeps the same family and runtime surface, but shifts more
decoder capacity into task-private tails. In the current SpeechT5-family matched
surface, this is still a no-`z_a` row; the intended claim is about the sharing
boundary, not an added acoustic latent.

## Data And Cache Design

The current unified clean-only surface is:

- [configs/data/unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment.yaml](../configs/data/unified_librispeech_trainclean_libritts_trainclean_u3_full_alignment.yaml)

It keeps:

- ASR train on LibriSpeech `train-clean-100 + train-clean-360`
- TTS train on LibriTTS `train-clean-100 + train-clean-360`
- primary eval on `dev-clean`
- secondary TTS diagnosis on speaker-preserving holdout

Current acceleration surfaces:

- dataset index cache
- speaker embedding cache
- mel cache
- cached-speaker path can skip reference-audio loading when possible

These are no longer optional experimental hacks. They are part of the standard
`full_shared_baseline`, `shared_trunk_baseline`, and `factorized_baseline`
runtime.

## Checkpoint And Eval Design

The current large unified run uses:

- a fixed 100k trainer surface
- staged readout checkpoints
- full eval and fast sweep eval as separate experiment leaves

Current important experiment leaves:

- [configs/experiment/phasea_full_shared_baseline_clean100k.yaml](../configs/experiment/phasea_full_shared_baseline_clean100k.yaml)
- [configs/experiment/phasea_full_shared_baseline_clean100k_eval.yaml](../configs/experiment/phasea_full_shared_baseline_clean100k_eval.yaml)
- [configs/experiment/phasea_full_shared_baseline_clean100k_sweep_eval.yaml](../configs/experiment/phasea_full_shared_baseline_clean100k_sweep_eval.yaml)

The eval stack now supports:

- progress summaries during long eval runs
- GPU-backed waveform and intelligibility inference
- chunked TTS intelligibility ASR batches to avoid OOM

## Current Result Interpretation

The repository’s current technical interpretation is:

- full-share succeeds on this SpeechT5-style baseline
- the best balanced unified checkpoint is not necessarily the final checkpoint
- ASR and TTS should be compared from the same staged checkpoint family

That is why the full-share phase preserves:

- a balanced checkpoint recommendation
- an ASR-best checkpoint recommendation

instead of assuming that `latest.pt` is canonical.

## Next Factorized Design Constraints

The active unified mechanism rows should reuse the same technical chassis:

- same official-base initialization family
- same caches
- same data surface
- same TTS conditioning family
- same trainer/logging/eval surfaces

The only intended change is the sharing boundary.

High-level target:

- `full_shared_baseline`: maximal backbone sharing
- `shared_trunk_baseline`: private edge blocks around a shared semantic trunk
- `factorized_baseline`: smaller shared decoder content path with larger private decoder tails

These rows are intended to be matched counterparts, not separate platforms.

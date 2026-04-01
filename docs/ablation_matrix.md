# Ablation Matrix

## Current Unified Matrix

The current paper-facing matrix focuses on the sharing boundary inside a SpeechT5-family unified ASR/TTS model on LibriSpeech + LibriTTS.

| Surface | Task | Model | Status | Role |
| --- | --- | --- | --- | --- |
| Unified full-share | `full_shared_baseline` | `full_shared_baseline` | completed | naive maximal sharing baseline |
| Unified shared-trunk | `shared_trunk_baseline` | `shared_trunk_baseline` | completed | partial-sharing baseline with private edge blocks |
| Unified factorized | `factorized_baseline` | `factorized_baseline` | completed | primary content-sharing / acoustic-private hypothesis |
| Unified private-TTS-tail control | `private_tts_tail_control` | `private_tts_tail_control` | completed-fast | control for TTS-side private capacity without explicit factorization |
| ASR anchor | `asr_only` | `asr_speecht5_warmstart` | completed | strong in-family ASR anchor |
| TTS warm-start anchor | `tts_only` | `tts_speecht5_warmstart` | completed | strong in-family TTS anchor |
| TTS external control | `tts_only` | `tts_speecht5_external_control` | retained | optional external SpeechT5 reference |

## Reporting Contract

Primary unified comparison rows must keep fixed:

- SpeechT5 family backbone and official-base initialization source
- LibriSpeech `train-clean-100 + train-clean-360` ASR data
- LibriTTS `train-clean-100 + train-clean-360` TTS data
- `dev-clean` primary eval for both tasks
- continuous speaker conditioning pathway
- Hydra configuration surfaces
- checkpoint/readout cadence
- trainer family and optimizer schedule for the compared row

Only the sharing boundary or the targeted control mechanism should change.

## Main Comparison Questions

The current ablation program should answer:

1. does naive full sharing hurt free-running TTS stability?
2. does partial privatization alone fix that?
3. does explicit factorized sharing outperform generic partial privatization?
4. are factorized gains explainable only by giving TTS more private tail capacity?

## Row Definitions

### `full_shared_baseline`

- shared encoder trunk
- shared decoder trunk
- route-specific prenet/postnet only

### `shared_trunk_baseline`

- private shallow edge blocks
- shared middle encoder/decoder trunk
- no explicit content/acoustic split

### `factorized_baseline`

- shared content path
- task-private decoder suffixes
- designed to preserve shared linguistic structure while privatizing task-specific acoustics

### `private_tts_tail_control`

- matches the factorized-style TTS private decoder tail idea as a control
- keeps ASR on the shared decoder path
- does not introduce an explicit content/acoustic factorization claim
- exists to test whether factorized gains are merely private-capacity effects

## Near-Term Execution Order

1. freeze the Stage A mechanism table from the current matched rows
2. rerun any missing or stale `200k full` final evals needed for publication-grade tables
3. compare best-checkpoint and final-checkpoint curves across:
   - `full_shared_baseline_460h_200k`
   - `shared_trunk_baseline_460h_200k`
   - `factorized_baseline_460h_200k`
   - `private_tts_tail_control_460h_200k`
4. decide whether a further seed or unified-pretraining extension is needed

## Not In Scope

Do not expand the main matrix yet to:

- unrelated architecture families
- broad data-scale expansion
- dialogue or full-duplex settings
- large collections of alternative sharing tricks

The point of this phase is a tight, interpretable boundary study.

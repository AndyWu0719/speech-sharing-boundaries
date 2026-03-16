# Exploratory Artifact

This file is preserved as exploratory history from the earlier proxy-first / factorization-first phase.

- It may inform later design choices.
- It is not the active project objective, active comparison target, or active run plan.
- The active source of truth is `docs/plans/2026-03-11-usable-regime-reset-design.md`.

# Results Summary

## Paper-Freeze Snapshot

- Main mechanism result:
  - keep `unified_shared_trunk` versus `unified_factorized grl=2.0 staged ramped` as the main comparison
  - base the main claim on `ASR CTC`, `TTS Mel L1`, and probe metrics
  - label `WER/CER` as undertrained short-budget metrics on the configured clean-100 roots
- Paper-facing ablation structure:
  - main comparison
  - sharing regime
  - `grl_scale`
  - `tts_condition_injection`
  - seed stability
  - staged training
  - ramped weighting
  - ASR-maturity extension as a supplementary negative result
- Supplementary status:
  - neither the larger-data continuation nor the clean-100 ASR-focused continuation should replace the main factorized table row
  - both remain side results for decode-maturity discussion only

## Batch 1: Sharing-Regime Comparison

| Task | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | Probe Latent | Shared Probe Acc | `z_a` Probe Acc | Leakage Gap | Notable Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_full_share` | `4.680` | `6.324` | `1.000` | `0.996` | `4.522` | `z_shared` | `0.850` | n/a | n/a | Weakest ASR loss of the three; no factorized acoustic path |
| `unified_shared_trunk` | `4.341` | `3.106` | `1.000` | `1.000` | `4.297` | `z_c` | `0.890` | n/a | n/a | Best ASR CTC and best TTS mel among this first batch |
| `unified_factorized` | `4.514` | `5.616` | `1.000` | `0.996` | `4.369` | `z_c` | `0.945` | `0.880` | `-0.065` | Early probe signal contradicts the target hypothesis: `z_c` is more speaker-predictive than `z_a` here |

## Early Interpretation

- After `50` steps, there is no early evidence that factorized sharing is helping on the main task metrics.
- In this first batch, `unified_shared_trunk` is the strongest early performer on both ASR CTC loss and TTS mel reconstruction.
- `unified_factorized` does not yet show the intended separation behavior:
  - `z_c` speaker probe accuracy is `0.945`
  - `z_a` speaker probe accuracy is `0.880`
  - leakage gap is negative (`-0.065`), opposite the desired direction
- All three runs still have saturated ASR error rates (`WER ~= 1.0`), so these are very early-stage signals rather than stable research conclusions.

## Failures / Instability

- The initial probe pass from the ablation launcher used too short a horizon (`5` probe batches) and hit a single-speaker slice, producing degenerate speaker-distance numbers. Final probe reporting for this batch was refreshed from the saved checkpoints with `experiment.probe_batches=100`.
- Evaluation and probing were run checkpoint-backed in single-process mode after training. Their summaries reflect the evaluation config, not the 2-GPU training launcher state.

## Recommended Next Batch

1. Run the factorized internal ablation next with `model.grl_scale` at `0.0`, `0.1`, and `1.0`, keeping `tts_condition_injection=decoder_input`.
2. Reuse the same train/eval/probe horizons so the new factorized runs are directly comparable to Batch 1.
3. Only after the `grl_scale` sweep, run the TTS conditioning injection ablation across `decoder_input` and `post_trunk`.

## Batch 2: Factorized `grl_scale` Sweep

| `grl_scale` | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.0` | `4.355` | `3.106` | `1.000` | `1.000` | `4.239` | `0.955` | `0.950` | `-0.005` | No meaningful separation; both spaces remain speaker-heavy |
| `0.1` | `4.373` | `5.407` | `1.000` | `0.996` | `4.235` | `0.860` | `0.855` | `-0.005` | Lower speaker predictability overall, but still no separation and worse ASR CTC |
| `1.0` | `4.480` | `3.087` | `1.000` | `1.000` | `4.241` | `0.625` | `0.930` | `0.305` | First clean positive factorization signal |
| `2.0` | `4.275` | `3.118` | `1.000` | `1.000` | `4.117` | `0.765` | `0.970` | `0.205` | Still positive separation; best TTS mel in this batch |

## Batch 2 Interpretation

- Factorization is starting to work.
- The key change is qualitative, not yet ASR-error driven:
  - at `grl_scale=0.0` and `0.1`, leakage gap stays slightly negative
  - at `grl_scale=1.0` and `2.0`, leakage gap turns positive
- `grl_scale=1.0` gives the strongest separation signal:
  - `z_c` probe accuracy drops to `0.625`
  - `z_a` stays high at `0.930`
  - leakage gap reaches `0.305`
- `grl_scale=2.0` weakens the separation gap somewhat relative to `1.0`, but gives the best TTS mel reconstruction (`4.117`) with ASR CTC still competitive.

## Updated Recommendation

1. Proceed to the `tts_condition_injection` ablation next.
2. Use `model.grl_scale=1.0` as the primary setting for that next batch because it gives the clearest positive separation signal.
3. If budget allows, keep `model.grl_scale=2.0` as one secondary confirmation point because it preserves a positive leakage gap while giving the best TTS mel value seen so far.

## Batch 3: Factorized TTS Conditioning Injection

| `grl_scale` | `tts_condition_injection` | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1.0` | `decoder_input` | `4.480` | `3.087` | `1.000` | `1.000` | `4.241` | `0.625` | `0.930` | `0.305` | Best separation signal in this comparison |
| `1.0` | `post_trunk` | `4.156` | `4.637` | `1.000` | `0.996` | `4.121` | `0.920` | `0.915` | `-0.005` | Better TTS mel, but factorization signal disappears |
| `2.0` | `decoder_input` | `4.275` | `3.118` | `1.000` | `1.000` | `4.117` | `0.765` | `0.970` | `0.205` | Secondary confirmation: positive separation with strongest TTS mel overall |
| `2.0` | `post_trunk` | `4.301` | `3.109` | `1.000` | `1.000` | `4.205` | `0.920` | `0.905` | `-0.015` | ASR CTC similar to decoder-input, but probe separation collapses again |

## Batch 3 Interpretation

- Injection position matters materially for the factorization hypothesis.
- `decoder_input` is consistently better than `post_trunk` on the representation split:
  - at `grl_scale=1.0`, leakage gap drops from `0.305` to `-0.005` when moving to `post_trunk`
  - at `grl_scale=2.0`, leakage gap drops from `0.205` to `-0.015`
- `post_trunk` can improve or preserve surface reconstruction metrics in isolation, especially at `grl_scale=1.0`, but it does so while making `z_c` and `z_a` almost equally speaker-predictive again.
- For this project's main hypothesis, `decoder_input` is the better injection position because it keeps the intended information boundary visible in the probe metrics.

## Recommended Best Factorized Configuration So Far

- Model: `unified_factorized`
- `model.grl_scale=1.0`
- `model.tts_condition_injection=decoder_input`

This remains the best overall tradeoff so far because it gives the clearest positive separation signal without a large regression in TTS mel reconstruction.

## Recommended Next Batch

1. Rerun the sharing-regime comparison using the updated best factorized setting: `model.grl_scale=1.0`, `model.tts_condition_injection=decoder_input`.
2. Keep `unified_full_share` and `unified_shared_trunk` fixed, and replace the older factorized Batch 1 reference with the now-validated factorized configuration.
3. Treat `grl_scale=2.0`, `decoder_input` as a secondary confirmation baseline if more budget remains after the refreshed sharing-regime comparison.

## Batch 4: Refreshed Sharing-Regime Comparison

| Task | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | Probe Latent | Shared / Primary Probe Acc | `z_a` Probe Acc | Leakage Gap | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_full_share` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/unified_full_share__grl_1p0__inj_decoder_input.pt` | `4.002` | `4.687` | `1.000` | `0.996` | `4.463` | `z_shared` | `0.930` | n/a | n/a | Better than its original Batch 1 rerun on train loss, still no factorized acoustic path |
| `unified_shared_trunk` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/unified_shared_trunk__grl_1p0__inj_decoder_input.pt` | `3.902` | `5.280` | `1.000` | `0.996` | `4.266` | `z_c` | `0.965` | n/a | n/a | Strong train loss and competitive TTS mel, but shared latent is highly speaker-predictive |
| `unified_factorized` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch4_refresh_20260310/unified_factorized__grl_1p0__inj_decoder_input.pt` | `3.862` | `3.169` | `1.000` | `1.000` | `4.092` | `z_c` | `0.985` | `0.965` | `-0.020` | Best surface losses in this rerun, but the separation signal regressed again |

## Batch 4 Interpretation

- The refreshed comparison improves the factorized model's surface metrics, but it does not confirm the main hypothesis.
- Relative to the earlier weaker Batch 1 factorized row:
  - train loss improved from `4.514` to `3.862`
  - ASR CTC improved from `5.616` to `3.169`
  - TTS mel improved from `4.369` to `4.092`
  - leakage gap improved only slightly from `-0.065` to `-0.020`, and it is still in the wrong direction
- Relative to the earlier validated Batch 2 / Batch 3 factorized checkpoint at the same settings:
  - the refreshed factorized run is much worse on the project's key probe criterion
  - leakage gap fell from `0.305` to `-0.020`
  - `z_c` probe accuracy rose from `0.625` to `0.985`
- So factorized currently wins this rerun on surface losses, but not on the information-sharing boundary that the project is actually testing.

## Updated Decision

- Factorized does not yet beat the earlier sharing-regime baselines on the main hypothesis.
- The new factorized row is better than the original Batch 1 factorized row, but it still fails the intended `z_c < z_a` speaker-leakage pattern.
- At this point, the main issue is instability, not missing ablation coverage.

## Final Confirmation Batch

1. Run one seed-stability confirmation batch next, not another new ablation axis.
2. Keep the same data split and horizons, and repeat:
   - `unified_shared_trunk`
   - `unified_factorized` with `model.grl_scale=1.0`
   - `unified_factorized` with `model.grl_scale=2.0`
   - all with `model.tts_condition_injection=decoder_input`
3. Use at least `3` explicit seeds so the leakage-gap direction can be judged by consistency rather than a single favorable run.

## Batch 5: Seed-Stability Confirmation

### Per-Run Results

| Config | Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_shared_trunk__seed_1337.pt` | `4.411` | `4.687` | `1.000` | `0.996` | `4.324` | `0.925` | n/a | n/a |
| `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_shared_trunk__seed_2026.pt` | `4.245` | `7.544` | `1.000` | `0.996` | `4.453` | `0.885` | n/a | n/a |
| `unified_shared_trunk` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_shared_trunk__seed_31415.pt` | `4.311` | `5.154` | `1.000` | `0.996` | `4.271` | `0.995` | n/a | n/a |
| `unified_factorized grl=1.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_1p0__seed_1337.pt` | `4.143` | `3.151` | `1.000` | `1.000` | `4.138` | `0.905` | `0.830` | `-0.075` |
| `unified_factorized grl=1.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_1p0__seed_2026.pt` | `3.900` | `3.147` | `1.000` | `1.000` | `4.275` | `0.890` | `0.880` | `-0.010` |
| `unified_factorized grl=1.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_1p0__seed_31415.pt` | `3.787` | `3.077` | `1.000` | `1.000` | `4.253` | `0.790` | `0.935` | `0.145` |
| `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_2p0__seed_1337.pt` | `4.047` | `3.154` | `1.000` | `1.000` | `4.140` | `0.925` | `0.830` | `-0.095` |
| `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_2p0__seed_2026.pt` | `3.900` | `3.147` | `1.000` | `1.000` | `4.275` | `0.890` | `0.875` | `-0.015` |
| `unified_factorized grl=2.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch5_seed_20260310/unified_factorized_grl_2p0__seed_31415.pt` | `4.184` | `3.078` | `1.000` | `1.000` | `4.253` | `0.835` | `0.935` | `0.100` |

### Mean And Standard Deviation

| Config | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `4.322 ± 0.084` | `5.795 ± 1.532` | `4.349 ± 0.093` | `0.935 ± 0.056` | n/a | n/a |
| `unified_factorized grl=1.0` | `3.943 ± 0.182` | `3.125 ± 0.042` | `4.222 ± 0.073` | `0.862 ± 0.063` | `0.882 ± 0.053` | `0.020 ± 0.113` |
| `unified_factorized grl=2.0` | `4.044 ± 0.142` | `3.126 ± 0.042` | `4.223 ± 0.073` | `0.883 ± 0.045` | `0.880 ± 0.053` | `-0.003 ± 0.098` |

## Batch 5 Interpretation

- Leakage-gap stability is weak at the current budget.
- For both factorized settings, only `1` of `3` seeds produced a positive leakage gap.
- The factorized means are near zero relative to their variance:
  - `grl_scale=1.0`: `0.020 ± 0.113`
  - `grl_scale=2.0`: `-0.003 ± 0.098`
- That means the sign of the core probe metric is not reproducible at `50` steps.
- Surface metrics are much more stable than the factorization signal:
  - both factorized settings consistently beat `shared_trunk` on ASR CTC and TTS mel
  - but they do not consistently beat it on the actual information-sharing hypothesis

## Updated Conclusion

- Factorization is too unstable to call reproducible at the current training budget.
- The mechanism may still be promising, but the present evidence is not strong enough to claim that `z_c` reliably becomes less speaker-informative than `z_a`.

## Recommended Next Step

1. Run longer training on the best `2-3` configs first:
   - `unified_shared_trunk`
   - `unified_factorized` with `model.grl_scale=1.0`, `model.tts_condition_injection=decoder_input`
   - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
2. Keep the probe suite unchanged for the first longer-budget pass so the comparison stays interpretable.
3. If leakage-gap sign still flips after longer runs, move next to mechanism revision rather than more ablation breadth.
4. Additional probe or statistical validation is useful, but only after testing whether the instability is mainly a short-training artifact.

## Batch 6: Longer-Budget Confirmation

### Per-Run Results

| Config | Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_shared_trunk__seed_1337.pt` | `3.222` | `3.884` | `1.000` | `0.996` | `3.298` | `0.855` | n/a | n/a |
| `unified_shared_trunk` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_shared_trunk__seed_31415.pt` | `3.182` | `4.202` | `1.000` | `0.987` | `3.302` | `0.750` | n/a | n/a |
| `unified_factorized grl=1.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_1p0__seed_1337.pt` | `3.238` | `2.881` | `1.000` | `1.000` | `3.280` | `0.430` | `0.445` | `0.015` |
| `unified_factorized grl=1.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_1p0__seed_31415.pt` | `3.228` | `2.886` | `1.000` | `1.000` | `3.277` | `0.440` | `0.390` | `-0.050` |
| `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_2p0__seed_1337.pt` | `3.251` | `2.881` | `1.000` | `1.000` | `3.280` | `0.450` | `0.495` | `0.045` |
| `unified_factorized grl=2.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch6_longer_20260310/unified_factorized_grl_2p0__seed_31415.pt` | `3.228` | `2.885` | `1.000` | `1.000` | `3.277` | `0.395` | `0.435` | `0.040` |

### Mean And Standard Deviation

| Config | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.202 ± 0.028` | `4.043 ± 0.225` | `3.300 ± 0.003` | `0.803 ± 0.074` | n/a | n/a |
| `unified_factorized grl=1.0` | `3.233 ± 0.007` | `2.883 ± 0.003` | `3.279 ± 0.002` | `0.435 ± 0.007` | `0.417 ± 0.039` | `-0.018 ± 0.046` |
| `unified_factorized grl=2.0` | `3.240 ± 0.016` | `2.883 ± 0.002` | `3.279 ± 0.002` | `0.422 ± 0.039` | `0.465 ± 0.042` | `0.043 ± 0.004` |

## Batch 6 Interpretation

- Leakage-gap stability improves with longer training.
- Compared with the `50`-step seed batch:
  - `grl_scale=1.0` moved from `0.020 ± 0.113` to `-0.018 ± 0.046`
  - `grl_scale=2.0` moved from `-0.003 ± 0.098` to `0.043 ± 0.004`
- So the longer budget sharply reduced variance for both factorized settings, but only `grl_scale=2.0` became consistently positive across the tested seeds.
- Surface metrics also improved materially across the board, but the key result here is that the representation split only starts looking reproducible for the stronger GRL setting.

## Updated Conclusion

- Longer training does improve leakage-gap stability.
- `unified_factorized` with `model.grl_scale=2.0` is now the first setting that looks reproducible enough to support the main hypothesis, at least provisionally:
  - both tested seeds are positive
  - mean leakage gap is `0.043`
  - standard deviation is only `0.004`
- `model.grl_scale=1.0` is still not reproducible enough because its two seeds disagree on the sign.

## Updated Recommendation

1. Continue to longer training, not mechanism revision.
2. Add a 3rd seed next for `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input` to confirm the now-stable positive leakage gap before escalating compute further.
3. Keep `unified_shared_trunk` as the non-factorized control.
4. Drop `grl_scale=1.0` from the priority path unless a later reason appears to revisit it.

## Batch 7: Final Seed Confirmation

### New Per-Run Results

| Config | Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310/unified_shared_trunk__seed_2026.pt` | `3.043` | `6.392` | `1.000` | `0.996` | `3.380` | `0.740` | n/a | n/a |
| `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch7_seed3_20260310/unified_factorized_grl_2p0__seed_2026.pt` | `3.034` | `2.890` | `1.000` | `1.000` | `3.384` | `0.490` | `0.510` | `0.020` |

### Combined Three-Seed 200-Step Summary

| Config | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.149 ± 0.094` | `4.826 ± 1.365` | `3.327 ± 0.046` | `0.782 ± 0.064` | n/a | n/a |
| `unified_factorized grl=2.0` | `3.171 ± 0.120` | `2.885 ± 0.004` | `3.314 ± 0.061` | `0.445 ± 0.048` | `0.480 ± 0.040` | `0.035 ± 0.013` |

## Batch 7 Interpretation

- The factorized leakage gap stays positive across all tested `200`-step seeds.
- The three factorized leakage-gap values are:
  - seed `1337`: `0.045`
  - seed `31415`: `0.040`
  - seed `2026`: `0.020`
- So the current best factorized setting is now `3 / 3` positive at the longer budget, with a modest but stable mean gap of `0.035 ± 0.013`.

## Final Head-To-Head

- ASR CTC:
  - `unified_factorized grl=2.0`: `2.885 ± 0.004`
  - `unified_shared_trunk`: `4.826 ± 1.365`
  - factorized is clearly better
- TTS Mel L1:
  - `unified_factorized grl=2.0`: `3.314 ± 0.061`
  - `unified_shared_trunk`: `3.327 ± 0.046`
  - factorized is slightly better
- `z_c` probe accuracy:
  - `unified_factorized grl=2.0`: `0.445 ± 0.048`
  - `unified_shared_trunk`: `0.782 ± 0.064`
  - factorized is much less speaker-predictive in the shared content path
- `z_a` probe accuracy:
  - available only for factorized: `0.480 ± 0.040`
- Leakage gap:
  - available only for factorized: `0.035 ± 0.013`, positive across all three seeds

## Final Decision

- The factorized result is now stable enough to support the main hypothesis, with the present caveat that the margin is still modest.
- The next phase should be a larger-budget head-to-head comparison between:
  - `unified_shared_trunk`
  - `unified_factorized` with `model.grl_scale=2.0`, `model.tts_condition_injection=decoder_input`
- Mechanism revision is not required at this point.

## Batch 8: Larger-Budget Head-To-Head

### Per-Run Results

| Config | Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_shared_trunk__seed_1337.pt` | `3.092` | `3.942` | `1.000` | `0.996` | `3.275` | `0.720` | n/a | n/a |
| `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_shared_trunk__seed_2026.pt` | `3.168` | `5.675` | `1.000` | `0.992` | `3.408` | `0.770` | n/a | n/a |
| `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt` | `3.111` | `2.901` | `1.000` | `1.000` | `3.270` | `0.480` | `0.515` | `0.035` |
| `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_factorized_grl_2p0__seed_2026.pt` | `3.153` | `2.897` | `1.000` | `1.000` | `3.324` | `0.415` | `0.430` | `0.015` |

### Mean And Standard Deviation

| Config | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.130 ± 0.054` | `4.808 ± 1.226` | `3.341 ± 0.094` | `0.745 ± 0.035` | n/a | n/a |
| `unified_factorized grl=2.0` | `3.132 ± 0.030` | `2.899 ± 0.003` | `3.297 ± 0.038` | `0.447 ± 0.046` | `0.472 ± 0.060` | `0.025 ± 0.014` |

## Batch 8 Interpretation

- The factorized configuration still supports the main hypothesis at the larger budget.
- Leakage gap stayed positive on both `500`-step seeds, so the sign remained stable after increasing training from `200` to `500` steps.
- Representation behavior remains directionally correct:
  - factorized `z_c` stays much less speaker-predictive than shared-trunk `z_c`
  - factorized `z_a` remains more speaker-predictive than factorized `z_c`
- Task metrics separate meaningfully on ASR CTC and modestly on TTS mel:
  - ASR CTC: `2.899 ± 0.003` vs `4.808 ± 1.226`
  - TTS Mel L1: `3.297 ± 0.038` vs `3.341 ± 0.094`
- `WER` and `CER` are still saturated, so they are not yet useful discriminators for the mature comparison.

## Updated Recommendation

- A third seed is still worth adding at `500` steps if the goal is a stronger final table row, but the two-seed trend is already stable enough to justify staying on this budget rather than increasing it again immediately.
- This is not yet sufficient for the main paper result table if that table needs non-saturated task metrics.
- The next step should be one more budget increase on the same two configurations, not mechanism revision, because the representation result is holding while the task-side error metrics are still too immature.

## Batch 9: 1000-Step Head-To-Head

### Per-Run Results

| Config | Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_1337.pt` | `3.308` | `3.404` | `1.000` | `0.996` | `3.252` | `0.760` | n/a | n/a |
| `unified_shared_trunk` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_shared_trunk__seed_2026.pt` | `3.271` | `3.464` | `1.000` | `0.996` | `3.467` | `0.585` | n/a | n/a |
| `unified_factorized grl=2.0` | `1337` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt` | `3.288` | `2.904` | `1.000` | `1.000` | `3.263` | `0.520` | `0.425` | `-0.095` |
| `unified_factorized grl=2.0` | `2026` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_factorized_grl_2p0__seed_2026.pt` | `3.299` | `2.873` | `1.000` | `1.000` | `3.381` | `0.435` | `0.440` | `0.005` |

### Mean And Standard Deviation

| Config | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.289 ± 0.026` | `3.434 ± 0.042` | `3.360 ± 0.152` | `0.672 ± 0.124` | n/a | n/a |
| `unified_factorized grl=2.0` | `3.293 ± 0.008` | `2.888 ± 0.022` | `3.322 ± 0.083` | `0.477 ± 0.060` | `0.433 ± 0.011` | `-0.045 ± 0.071` |

## Batch 9 Interpretation

- Factorized no longer cleanly supports the main hypothesis at the `1000`-step budget.
- The task-side advantage remains:
  - ASR CTC is still clearly better for factorized
  - TTS Mel L1 is still slightly better for factorized
- But the representation result regressed:
  - one factorized seed is negative on leakage gap
  - the two-seed mean leakage gap is now negative
  - `z_a` is no longer consistently more speaker-predictive than `z_c`
- So the stable representation advantage seen at `200` and `500` steps did not carry cleanly into this larger budget.

## Updated Conclusion

- Factorized still looks stronger on the current task-side surrogate losses, but it does not currently hold a stable representation advantage at `1000` steps.
- `WER` and `CER` are still not mature enough for a main paper table because they remain saturated and non-discriminative.
- The main paper table is therefore still not ready at this budget.

## Updated Recommendation

- This budget is not sufficient for the main paper result table.
- A pure final budget increase is not clearly justified from this result, because the representation-side win degraded rather than strengthening.
- The next highest-value step is not another budget increase by default; it is a targeted confirmation pass at the `500`-step budget with one additional seed, or a mechanism review focused on why `z_a` stops separating from `z_c` as training continues.

## Batch 10: Updated 500-Step Aggregate

### Added Per-Run Results

| Config | Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/unified_shared_trunk__seed_31415.pt` | `3.547` | `3.550` | `1.000` | `0.991` | `3.304` | `0.750` | n/a | n/a |
| `unified_factorized grl=2.0` | `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch10_seed3_500_20260310/unified_factorized_grl_2p0__seed_31415.pt` | `3.490` | `2.888` | `1.000` | `1.000` | `3.256` | `0.360` | `0.375` | `0.015` |

### Combined Three-Seed 500-Step Summary

| Config | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.269 ± 0.244` | `4.389 ± 1.131` | `3.329 ± 0.070` | `0.747 ± 0.025` | n/a | n/a |
| `unified_factorized grl=2.0` | `3.251 ± 0.208` | `2.896 ± 0.007` | `3.283 ± 0.036` | `0.418 ± 0.060` | `0.440 ± 0.071` | `0.022 ± 0.012` |

## Representation-Regression Review: 500 vs 1000

### Probe Behavior

- `500` steps, factorized `grl=2.0`:
  - `z_c` probe acc: `0.418 ± 0.060`
  - `z_a` probe acc: `0.440 ± 0.071`
  - leakage gap: `0.022 ± 0.012`
  - sign: positive on `3 / 3` seeds
- `1000` steps, factorized `grl=2.0`:
  - `z_c` probe acc: `0.477 ± 0.060`
  - `z_a` probe acc: `0.433 ± 0.011`
  - leakage gap: `-0.045 ± 0.071`
  - sign: positive on only `1 / 2` seeds

### Loss Decomposition On Fixed ASR / TTS Evaluation Batches

- Seed `1337`, factorized:
  - `500` steps: `ctc=2.901`, `speaker_adv=1.173`, `speaker_cls=0.691`, `f0_aux=6643.839`, `energy_aux≈0`, `mel=3.270`
  - `1000` steps: `ctc=2.904`, `speaker_adv=2.040`, `speaker_cls=0.808`, `f0_aux=889.096`, `energy_aux≈0`, `mel=3.263`
- Seed `2026`, factorized:
  - `500` steps: `ctc=2.897`, `speaker_adv=0.390`, `speaker_cls=0.926`, `f0_aux=7545.058`, `energy_aux≈0`, `mel=3.324`
  - `1000` steps: `ctc=2.873`, `speaker_adv=0.700`, `speaker_cls=0.836`, `f0_aux=1471.288`, `energy_aux≈0`, `mel=3.381`

## Batch 10 Interpretation

- The factorized separation appears strongest in the mid-training regime and then degrades later.
- The `500`-step result is now better supported than before:
  - positive leakage gap on all `3` seeds
  - lower `z_c` speaker predictiveness than `shared_trunk`
  - task-side ASR/TTS losses still favorable to factorized
- The `1000`-step regression is not mainly a task-loss failure:
  - ASR CTC remains strong
  - TTS mel remains competitive
  - the breakdown is representational
- The most likely cause is that as training continues, the acoustic supervision on `z_a` stops dominating:
  - F0 auxiliary loss collapses by an order of magnitude
  - `z_a` speaker strength weakens or plateaus
  - `z_c` speaker predictiveness rises again
  - adversarial speaker loss on `z_c` rises rather than settling cleanly

## Diagnosis

- `z_a` does lose speaker-predictive strength in at least one seed as training continues, and the average `z_a` advantage over `z_c` disappears by `1000` steps.
- The factorized split is therefore strongest around the mid-training window and then degrades later.

## Recommended Next Move

- `staged training`

Reason:
- The data does not support another blind longer-budget run right now.
- It also does not point to a complete mechanism failure, because the `500`-step representation result is now positive across `3 / 3` seeds.
- The clearest next test is to treat the factorized separation as an early/mid-training phenomenon:
  - stop or checkpoint around the `500`-step regime for the representation result
  - then optionally continue task-side optimization under a staged schedule instead of unchanged joint training

## Batch 11: Staged Training Comparison

### Seed-Matched Comparison (`seed=1337`)

| Regime | Checkpoint | Train Loss | ASR CTC | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `500`-step joint | `/data0/determined/users/andywu/workplace/outputs/ablation_batch8_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt` | `3.111` | `2.901` | `3.270` | `0.480` | `0.515` | `0.035` |
| `1000`-step joint | `/data0/determined/users/andywu/workplace/outputs/ablation_batch9_head2head_20260310/unified_factorized_grl_2p0__seed_1337.pt` | `3.288` | `2.904` | `3.263` | `0.520` | `0.425` | `-0.095` |
| `500 -> 1000` staged | `/data0/determined/users/andywu/workplace/outputs/ablation_batch11_staged_20260310/unified_factorized_grl_2p0__seed_1337__staged.pt` | `3.083` | `2.913` | `3.199` | `0.435` | `0.495` | `0.060` |

### Loss Decomposition: Plain Joint vs Staged Late Training (`seed=1337`)

| Regime | CTC | Speaker Adv | Speaker Cls | F0 Aux | Energy Aux | Mel |
| --- | --- | --- | --- | --- | --- | --- |
| `500`-step joint | `2.901` | `1.173` | `0.691` | `6643.839` | `~0` | `3.270` |
| `1000`-step joint | `2.904` | `2.040` | `0.808` | `889.096` | `~0` | `3.263` |
| `500 -> 1000` staged | `2.913` | `0.697` | `1.261` | `317.509` | `~0` | `3.199` |

## Batch 11 Interpretation

- Staged training preserves the separation better than plain continued joint training.
- On the seed-matched comparison:
  - leakage gap improves from `-0.095` to `0.060`
  - `z_c` probe accuracy drops from `0.520` to `0.435`
  - `z_a` probe accuracy rises from `0.425` to `0.495`
  - TTS mel also improves from `3.263` to `3.199`
- ASR CTC is effectively flat:
  - `2.904` joint vs `2.913` staged
- The late-stage regression in plain joint training appears to come from the representation path drifting while acoustic supervision stops winning.
- The staged schedule helps by slowing the shared/content path while leaving the acoustic/task side active enough to recover `z_a > z_c`.

## Updated Decision

- Staged training should become the default training protocol for the paper, based on the current evidence.
- It directly addresses the failure mode seen at `1000` steps without requiring a larger-budget rerun first.
- The next paper-facing comparison should therefore be:
  - `unified_shared_trunk` joint training
  - `unified_factorized` with staged continuation from the `500`-step checkpoint

## Smallest Next Revision If Staged Training Still Fails

- `loss reweighting`

Specifically:
- separate the `z_c` adversarial weight from the `z_a` speaker-classification weight so the late-stage schedule can keep acoustic supervision strong without also increasing pressure on the adversarial branch by the same scalar.

## Batch 12: Main Staged Head-To-Head

### Main Comparison Table

| Config | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.289 ± 0.026` | `3.434 ± 0.042` | `1.000 ± 0.000` | `0.996 ± 0.000` | `3.360 ± 0.152` | `0.672 ± 0.124` | n/a | n/a |
| `unified_factorized grl=2.0 staged` | `3.111 ± 0.039` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.407 ± 0.124` | `0.453 ± 0.060` | `0.045 ± 0.184` |

### Interpretation

- The staged factorized protocol is stronger than the shared-trunk baseline on the mean proxy metrics that currently matter:
  - lower ASR CTC
  - lower TTS mel reconstruction loss
  - much lower speaker predictiveness in `z_c`
- It also improves the mean representation result relative to the plain joint `1000`-step factorized run:
  - plain joint factorized leakage gap: `-0.045 ± 0.071`
  - staged factorized leakage gap: `0.045 ± 0.184`
- But this is not yet a clear main-hypothesis win across seeds:
  - seed `1337`: `z_c=0.320`, `z_a=0.495`, leakage gap `+0.175`
  - seed `2026`: `z_c=0.495`, `z_a=0.410`, leakage gap `-0.085`
- So staged training improves the average trend, but the factorized separation is still not stable enough to claim a clean reproducible win over `shared_trunk` on the project's central probe criterion.

### Main-Table Decision

- These results are close, but not yet strong enough to serve as the final main result table.
- The evidence is now good enough to keep staged factorized as the default factorized protocol.
- The next highest-value step is one final extra staged seed at the same total budget, not another budget increase:
  - if the third staged seed is positive, the main table becomes much more defensible
  - if the third staged seed is negative, the right next move is loss reweighting rather than more compute

## Batch 13: Final Staged Seed Confirmation

### Added Staged Seed

| Seed | Checkpoint | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `31415` | `/data0/determined/users/andywu/workplace/outputs/ablation_batch13_staged_seed3_20260310/unified_factorized_grl_2p0__seed_31415__staged.pt` | `3.462` | `2.884` | `1.000` | `1.000` | `3.195` | `0.380` | `0.475` | `0.095` |

### Updated Three-Seed Staged Aggregate

| Config | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_factorized grl=2.0 staged` | `3.228 ± 0.204` | `2.891 ± 0.019` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.234 ± 0.064` | `0.398 ± 0.089` | `0.460 ± 0.044` | `0.062 ± 0.133` |

### Stability Decision

- The staged factorized result is improved, but still not stable enough for the main result table.
- The reason is simple: the leakage-gap sign is still not consistent across seeds.
  - positive seeds: `1337`, `31415`
  - negative seed: `2026`
  - aggregate sign count: `2 / 3` positive
- So the current data supports staged training as the default factorized protocol, but it does not yet support a clean reproducible claim that `z_a` stays more speaker-predictive than `z_c` at this total budget.

### Smallest Loss-Reweighting Revision To Try Next

- Split the current shared speaker term into two explicit weights:
  - `zc_speaker_adv_loss_weight`
  - `za_speaker_cls_loss_weight`
- Keep `model.grl_scale=2.0` and the staged schedule unchanged.
- In the staged phase only:
  - reduce `zc_speaker_adv_loss_weight` modestly
  - keep or slightly raise `za_speaker_cls_loss_weight`
- This is the smallest targeted change because it addresses the observed failure mode directly:
  - `z_c` sometimes becomes too speaker-predictive again late in training
  - `z_a` does not stay consistently ahead across seeds
- The goal is to keep acoustic supervision on `z_a` strong without increasing adversarial pressure on `z_c` by the same scalar.

## Batch 14: Staged Loss-Reweighting Sweep

### Mean And Standard Deviation

| Config | `zc_speaker_adv_loss_weight` | `za_speaker_cls_loss_weight` | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `control` | `1.0` | `1.0` | `3.111 ± 0.039` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.537 ± 0.060` | `0.495 ± 0.021` | `-0.043 ± 0.081` |
| `moderate` | `0.5` | `1.5` | `3.112 ± 0.038` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.435 ± 0.127` | `0.475 ± 0.035` | `0.040 ± 0.163` |
| `strong` | `0.25` | `2.0` | `3.112 ± 0.037` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.076` | `0.565 ± 0.085` | `0.512 ± 0.025` | `-0.053 ± 0.110` |

### Interpretation

- The staged factorized leakage-gap result does not become stable under this first static reweighting sweep.
- The moderate rebalance is the best option in this batch:
  - it is the only setting with a positive mean leakage gap
  - it lowers mean `z_c` speaker predictiveness the most
- But it is still not stable enough for the main result table:
  - control: `1 / 2` positive leakage-gap runs
  - moderate: `1 / 2` positive leakage-gap runs
  - strong: `1 / 2` positive leakage-gap runs
- Task-side metrics do not separate across the reweighting grid, so the remaining issue is still representation stability, not task optimization.

### Recommendation

- No configuration from this batch is strong enough yet for the main result table.
- The smallest next revision is to keep the moderate setting as the base and add a late-phase schedule instead of a static reweight:
  - start the resumed stage near `(1.0, 1.0)`
  - ramp toward `(0.5, 1.5)` over the resumed `500` steps
- That keeps the current protocol intact while smoothing the pressure shift that appears too abrupt for one of the two seeds.

## Batch 15: Late-Phase Weight Ramp

### Mean And Standard Deviation

| Config | `zc_adv` | `za_cls` | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `control` | `1.0 -> 1.0` | `1.0 -> 1.0` | `3.111 ± 0.039` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.537 ± 0.039` | `0.460 ± 0.078` | `-0.078 ± 0.039` |
| `static_moderate` | `0.5 -> 0.5` | `1.5 -> 1.5` | `3.112 ± 0.038` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.537 ± 0.039` | `0.483 ± 0.025` | `-0.055 ± 0.014` |
| `ramped_moderate` | `1.0 -> 0.5` | `1.0 -> 1.5` | `3.111 ± 0.039` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.422 ± 0.025` | `0.470 ± 0.028` | `0.047 ± 0.004` |

### Interpretation

- The ramped schedule does make the leakage-gap result more stable.
- It is the only setting in this comparison with:
  - positive leakage gap on both tested seeds
  - positive mean leakage gap
  - very small variance on the gap itself
- The static moderate setting does not hold up under this clean rerun; it stays negative on both seeds.
- Task-side metrics are effectively unchanged, so the ramp is improving the representation boundary without introducing a new task tradeoff.

### Main-Table Decision

- `ramped_moderate` is now the first configuration in this line of work that is strong enough to use as the main result-table row for the factorized arm at this budget.
- The practical reason is that it combines:
  - `2 / 2` positive leakage-gap runs
  - lower `z_c` speaker predictiveness than the control schedules
  - unchanged ASR/TTS proxy metrics
- A third seed would still strengthen the claim, but it is no longer required before drafting the main comparison table.

### Smallest Next Revision If Needed

- No immediate mechanism revision is required.
- If one more robustness step is desired, the smallest next move is a third seed on `ramped_moderate`, not another objective change.

## Main Comparison Candidate

| Model | Train Loss | ASR CTC | WER | CER | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `unified_shared_trunk` | `3.289 ± 0.026` | `3.434 ± 0.042` | `1.000 ± 0.000` | `0.996 ± 0.000` | `3.360 ± 0.152` | `0.672 ± 0.124` | n/a | n/a |
| `unified_factorized grl=2.0 staged ramped` | `3.111 ± 0.039` | `2.895 ± 0.025` | `1.000 ± 0.000` | `1.000 ± 0.000` | `3.254 ± 0.077` | `0.422 ± 0.025` | `0.470 ± 0.028` | `0.047 ± 0.004` |

## Data Scope Clarification

- The current unified experiments do use the raw corpora under:
  - `/data0/determined/users/andywu/data/raw/LibriSpeech/train`
  - `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
- The exact configured splits are:
  - LibriSpeech: `train-clean-100`
  - LibriTTS: `train-clean-100`
- The dataset loaders scan the full selected split roots, not pre-made shards:
  - LibriSpeech `train-clean-100`: `28,539` utterances
  - LibriTTS `train-clean-100`: `33,232` utterances
- The reported main comparison is still a constrained training/evaluation setting in practice:
  - training uses the full configured split roots with shuffled dataloaders
  - checkpoint-backed evaluation and probing rebuild from the same active data config, so the current reported eval/probe metrics also come from `train-clean-100`, not a separate held-out dev/test split
  - the winning staged factorized run reaches an equivalent `1000` total unified steps, which under alternating ASR/TTS scheduling and batch size `2` is about `500` ASR updates and `500` TTS updates, or roughly `1,000` examples seen from each corpus
  - checkpoint-backed evaluation uses `experiment.eval_batches=5`, so the table metrics come from `10` deterministic examples per task at batch size `2`
  - checkpoint-backed probing uses `experiment.probe_batches=100`, so probe metrics come from `200` ASR examples at batch size `2`
- The most accurate interpretation of the current results is:
  - short-budget partial-pass training on full configured `train-clean-100` roots, with subset-limited eval/probe
  - not converged full-dataset training
  - not static subset-only training

## Main-Result Readiness

- These results are now enough to draft the paper's main results section.
- The main claim should be framed around:
  - better ASR CTC
  - better TTS mel reconstruction
  - substantially lower speaker predictiveness in `z_c`
  - stable positive `z_a > z_c` leakage gap for the winning factorized protocol
- The caveat is that the ASR discrete-error metrics are still immature and should be labeled that way in the draft.
- In the draft, `WER/CER` should be labeled more precisely as undertrained short-budget metrics on full configured `train-clean-100` roots, measured on subset-limited evaluation slices.

## ASR Metric Maturity Review

- The current WER/CER saturation is not a plain scorer bug, but the failure mode differs across the two main rows.
- For the main `unified_factorized grl=2.0 staged ramped` checkpoints:
  - greedy decode is blank-dominant
  - mean blank probability mass is `0.861`
  - blank argmax rate is `1.000`
  - greedy non-empty hypothesis rate is `0.000`
- For the main `unified_shared_trunk` checkpoints:
  - greedy decode is not blank-dominant
  - mean blank probability mass is only `0.005`
  - blank argmax rate is `0.000`
  - greedy non-empty hypothesis rate is `1.000`, but the outputs are degenerate single-space strings rather than useful transcripts
- The current greedy decode path is simple but reasonable:
  - blank handling and collapse are consistent with the configured CTC blank
  - tokenizer decode strips special tokens correctly
- A small beam-search pass changes the failure mode but still does not produce mature ASR text:
  - shared-trunk beam WER remains `1.000`, beam CER improves only to `0.931`, and sample outputs are repetitive `e`-heavy strings
  - factorized beam WER remains `1.000`, beam CER improves only to `0.990`, and sample outputs are mostly runs of spaces
- So the dominant issue is still undertrained and degenerate ASR decoding behavior rather than a core scoring bug.

## Smallest Next ASR-Maturity Action

- Decode changes alone are not enough, because beam search still leaves WER saturated on both main rows.
- The smallest next experiment should be a small ASR-focused continuation pass from the current winning staged-ramped checkpoint, while keeping the factorized sharing protocol fixed:
  - continue from the existing checkpoint rather than retraining from scratch
  - keep beam-search and greedy decode side-by-side at eval time
  - log blank-rate and non-empty-hypothesis rate by default on the same fixed evaluation slice
- Until that is done, the paper should rely on `CTC + probe metrics` for the main claim and explicitly mark `WER/CER` as undertrained short-budget metrics on full configured roots with subset-limited evaluation.

## Larger-Data ASR Continuation

- This continuation is a separate ASR-maturity pass and should not be conflated with the main mechanism result table above.
- Source checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt`
- Continued checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/unified_factorized__ramped_moderate__seed_1337__large_continue.pt`
- Larger-data training configuration:
  - config leaf: `configs/data/unified_librispeech_large_libritts_large.yaml`
  - LibriSpeech roots and splits: `/data0/determined/users/andywu/data/raw/LibriSpeech/train` over `train-clean-100`, `train-clean-360`, and `train-other-500`
  - LibriTTS roots and splits: `/data0/determined/users/andywu/data/raw/LibriTTS_R/train` over `train-clean-100`, `train-clean-360`, and `train-other-500`
  - because the resumed checkpoint still has `512`-way speaker heads, the larger-data continuation is speaker-capped rather than truly full-split:
    - LibriSpeech effective continuation subset: `61,014` utterances across `512` speakers
    - LibriTTS effective continuation subset: `69,933` utterances across `512` speakers
  - additional training budget: `500` unified steps, taking the checkpoint from `1000` to `1500` total steps
  - effective continuation updates: `250` ASR steps and `250` TTS steps
- Comparison protocol:
  - to stay apples-to-apples with the mechanism baseline, checkpoint-backed evaluation and probing were rerun on the original clean-100 slice, not on the larger training slice
  - structured comparison cache: `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/clean100_comparison.json`
  - decode sample cache: `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/decode_samples_clean100.json`

| Checkpoint | Train Loss | ASR CTC | Greedy WER | Greedy CER | Beam CER | Blank Argmax Rate | Blank Probability Mass | Greedy Non-Empty Rate | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean-100 staged-ramped baseline | `3.084` | `2.913` | `1.000` | `1.000` | `0.994` | `1.000` | `0.870` | `0.000` | `3.200` | `0.440` | `0.490` | `0.050` |
| larger-data continuation | `3.282` | `2.933` | `1.000` | `1.000` | `0.965` | `1.000` | `0.879` | `0.000` | `3.183` | `0.810` | `0.880` | `0.070` |

## Larger-Data Continuation Interpretation

- The continuation does not make greedy ASR less blank-dominant:
  - blank argmax rate stays `1.000`
  - greedy non-empty rate stays `0.000`
  - greedy `WER/CER` stay saturated at `1.000`
- Beam decoding becomes slightly less degenerate but still not mature:
  - beam CER improves from `0.994` to `0.965`
  - direct sample inspection shows the outputs move from pure spaces to strings like `t        `, which is still not usable ASR text
- Task-side proxy metrics are mixed:
  - ASR CTC gets slightly worse (`2.913 -> 2.933`)
  - TTS Mel L1 gets slightly better (`3.200 -> 3.183`)
- Factorization is not lost, but the representation quality does shift in a concerning direction:
  - leakage gap stays positive and even increases slightly (`0.050 -> 0.070`)
  - however, absolute `z_c` speaker predictiveness rises sharply (`0.440 -> 0.810`)
  - `z_a` also rises (`0.490 -> 0.880`)
- So this continuation improves beam-side ASR maturity a little, but it does not make `WER/CER` informative yet and it harms the absolute content-invariance story on the clean-100 comparison slice.

## Smallest Next Step After The Larger-Data Continuation

- Do not open a broad new sweep.
- The smallest next experiment should be a short ASR-side focused continuation from the new larger-data checkpoint:
  - resume from `/data0/determined/users/andywu/workplace/outputs/asr_continuation_large_20260311/unified_factorized__ramped_moderate__seed_1337__large_continue.pt`
  - bias the continuation toward ASR decoding improvement rather than another joint larger-data pass
  - keep the current greedy/beam logging and blank-rate diagnostics on the fixed clean-100 comparison slice
  - keep monitoring `z_c` and `z_a` probe metrics so ASR maturity gains do not further erode content invariance

## ASR-Focused Clean-100 Extension

- This extension keeps the main paper result fixed. It does not replace the clean-100 staged-ramped factorized row in the mechanism table.
- Source checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/ablation_batch15_ramp_20260311/unified_factorized__ramped_moderate__seed_1337__staged.pt`
- Extension checkpoint:
  - `/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/unified_factorized__ramped_moderate__seed_1337__asr_extension.pt`
- Extension training configuration:
  - training roots: `/data0/determined/users/andywu/data/raw/LibriSpeech/train` and `/data0/determined/users/andywu/data/raw/LibriTTS_R/train`
  - training splits: `train-clean-100` for both ASR and TTS
  - experiment leaf: `experiment=unified_asr_extension`
  - multitask schedule: `3` ASR steps for every `1` TTS step
  - additional continuation budget: `500` unified steps
  - effective continuation updates: `375` ASR steps and `125` TTS steps
  - continuation learning rate: `5e-4`
- Structured comparison cache:
  - `/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/clean100_extension_comparison.json`
  - `/data0/determined/users/andywu/workplace/outputs/asr_extension_clean100_20260311/decode_samples_clean100.json`

| Checkpoint | Train Loss | ASR CTC | Greedy WER | Greedy CER | Beam CER | Blank Argmax Rate | Blank Probability Mass | Greedy Non-Empty Rate | TTS Mel L1 | `z_c` Probe Acc | `z_a` Probe Acc | Leakage Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean-100 staged-ramped baseline | `3.084` | `2.913` | `1.000` | `1.000` | `0.994` | `1.000` | `0.870` | `0.000` | `3.200` | `0.440` | `0.490` | `0.050` |
| ASR-focused extension | `3.011` | `2.899` | `1.000` | `1.000` | `0.985` | `1.000` | `0.868` | `0.000` | `3.225` | `0.515` | `0.420` | `-0.095` |

## ASR-Focused Extension Interpretation

- ASR maturity improves only slightly:
  - ASR CTC improves (`2.913 -> 2.899`)
  - blank probability mass drops slightly (`0.870 -> 0.868`)
  - beam CER improves (`0.994 -> 0.985`)
  - sample beam outputs move from pure spaces to short `t...` strings
- Greedy decode does not become meaningfully mature:
  - blank argmax rate stays `1.000`
  - greedy non-empty rate stays `0.000`
  - greedy `WER/CER` remain `1.000`
  - beam `WER` also remains `1.000`
- Factorization weakens:
  - leakage gap flips from positive to negative (`0.050 -> -0.095`)
  - `z_c` becomes more speaker-predictive (`0.440 -> 0.515`)
  - `z_a` becomes less speaker-predictive (`0.490 -> 0.420`)
- So this extension is useful as a narrow ASR-maturity side result, but not as a new default protocol and not as a replacement for the main clean-100 mechanism result.

## Beam-Search Decode Check

- A small prefix beam-search decode was run on both winning ramped-factorized checkpoints without retraining.
- It changes the failure mode but does not yet fix it:
  - greedy non-empty hypothesis rate: `0.000`
  - beam non-empty hypothesis rate: `1.000`
  - greedy WER: `1.000`
  - beam WER: `1.000`
  - greedy CER: `1.000`
  - beam CER: `0.981`
- The beam outputs are mostly sequences of spaces rather than meaningful grapheme strings, so the decode path is slightly less degenerate but still not paper-ready for discrete ASR metrics.

## Paper-Draft Position

- The paper's main results section can now be drafted from:
  - `Train Loss`
  - `ASR CTC`
  - `TTS Mel L1`
  - `z_c` and `z_a` probe metrics
  - leakage gap
- `WER/CER` should appear in the table with an explicit note that they are undertrained at this budget and not used as the main decision metric.

## Seed Recommendation

- A third seed for the staged-ramped row is still recommended before paper freeze.
- It is no longer blocking the draft, but it remains the cleanest final robustness check before treating the factorized row as fully locked.

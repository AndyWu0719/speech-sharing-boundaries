# Phase A Reset Plan

## Source Of Truth

- Active design: [docs/plans/2026-03-12-espnet2-phasea-reset-design.md](/data0/determined/users/andywu/workplace/docs/plans/2026-03-12-espnet2-phasea-reset-design.md)
- Active docs: [README.md](/data0/determined/users/andywu/workplace/README.md), [docs/research_plan.md](/data0/determined/users/andywu/workplace/docs/research_plan.md), [docs/technical_design.md](/data0/determined/users/andywu/workplace/docs/technical_design.md), [docs/implementation_runbook.md](/data0/determined/users/andywu/workplace/docs/implementation_runbook.md), [docs/ablation_matrix.md](/data0/determined/users/andywu/workplace/docs/ablation_matrix.md)

## Phase A

- Build usable single-task baselines first: `asr_only`, `tts_only`
- Push `unified_shared_trunk` to the same held-out usable regime
- Use explicit train/eval splits, checkpointed readouts, and saved artifacts by default

## Phase B

- Reopen `unified_factorized` and optional `unified_full_share`
- Reopen `grl_scale`, injection position, and staged/ramped schedules only after Phase A success

## Archive Policy

- Historical proxy-first and stronger-validation material now lives under `docs/exploratory/`, `scripts/exploratory/`, and `outputs/exploratory/`
- Those materials are preserved for reproducibility, not active planning

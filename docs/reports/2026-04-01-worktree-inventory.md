# Worktree Inventory And Cleanup

## Purpose

This file records the intended retained worktrees for Stage A and the exploratory worktrees that were removed after their outputs were superseded.

## Retained Worktrees

These are the worktrees that should be treated as canonical after Stage A:

| worktree | role |
| --- | --- |
| `canonical-sharing-300m-main` | historical root and legacy branch surface |
| `full_share_baseline_460h` | old full-share Stage A training root |
| `full_share_baseline_eval` | old full-share Stage A eval root and ledger source |
| `factorized_exp_100k` | old factorized Stage A training root |
| `factorized_eval_100k` | old factorized Stage A eval root and ledger source |
| `single_task_family_baselines` | matched single-task family baseline lineage |
| `unified_200k_cosine_exec` | active Stage A code/results worktree |

## Removed Exploratory Worktrees

These were exploratory or superseded worktrees and were removed from `git worktree list`:

- `factorized_asr_family_100k`
- `factorized_asr_family_staged_100k`
- `factorized_baseline_impl`
- `factorized_design`
- `factorized_staged_100k`
- `factorized_tts_family_100k`
- `factorized_tts_family_staged_100k`
- `family_staged_recipe`
- `full_shared_asr_family_100k`
- `full_shared_asr_family_staged_100k`
- `full_shared_staged_100k`
- `full_shared_tts_family_100k`
- `full_shared_tts_family_staged_100k`

## Default Policy To Restore Before A Clean Phase A Commit

The active code should reflect project defaults, even if server-side experiment scripts temporarily used other GPU allocations.

Canonical defaults:

- default training and evaluation use `GPU2/3`
- 2-GPU is the default workflow
- W&B is the default logging mode
- helper use of `GPU0/1` is optional and should be override-only

Server expediency that should not be treated as canonical:

- 4-GPU training/eval launch defaults
- hard-coded use of `GPU0/1` for final eval helpers
- `logging.mode=disabled` as the implicit default

## GitHub Submission Strategy For Stage A

The recommended Phase A submission source is:

- `unified_200k_cosine_exec`

Reason:

- it contains the active matched mechanism rows
- it contains the 200k cosine trainer/eval infrastructure
- it contains the `shared_trunk` and `private_tts_tail_control` additions
- it is the only worktree where the full Stage A mechanism matrix is assembled

The historical Stage A worktrees should be treated as result/archive sources, not as the code branch to publish.

## Conflict Expectations

Low conflict:

- docs copied from archive worktrees into the active worktree
- result ledgers
- experiment configs that do not overlap with active matched rows

High conflict:

- old unified model registries and task registries from the root branch
- legacy `u2/u3/u_full` model surfaces in `canonical-sharing-300m-main`
- any attempt to merge active `unified_200k_cosine_exec` back into the root branch wholesale without pruning legacy rows first

## Recommended Phase A Git Procedure

1. Treat `unified_200k_cosine_exec` as the source-of-truth code branch.
2. Keep old result worktrees only as archive references until all Stage A tables are frozen.
3. Before commit:
   - clean launcher defaults back to canonical project defaults
   - ensure failed evals write `status=failed`
   - ensure every primary Stage A row has script-level `200k full final eval` support
   - rerun any stale final evals that were left as `running`
4. Commit from `unified_200k_cosine_exec`.
5. If needed, open a fresh integration branch from `canonical-sharing-300m-main` and cherry-pick or merge only the active Stage A files from `unified_200k_cosine_exec`.

## Why Not Commit Directly From Multiple Worktrees

Different worktrees here are not independent products. They are alternate branch checkouts over the same repository history.

So the right model is:

- choose one worktree as the Phase A code source
- harvest results and docs from the others
- do one clean commit lineage from the chosen source

Not:

- trying to "submit several worktrees together"

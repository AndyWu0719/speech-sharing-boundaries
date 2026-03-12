# Bootstrap Round 1 Design

Round 1 is treated as three non-overlapping buckets derived directly from `PLAN.md`.

1. Research framing outputs
   - `docs/research_plan.md`
   - `docs/ablation_matrix.md`
2. Architecture and scaffold outputs
   - repo shell, Hydra root config, frozen batch contracts, tokenizer contract, entrypoints, launch scripts, and contract tests
3. Evaluation and probes outputs
   - ASR metrics, TTS metrics, probe utilities, runbook, and probe tests

The scaffold intentionally stops at contract validation. It must be runnable enough to compose configs, exercise dry-run entrypoints, and verify shared interfaces without pretending that baseline or unified models exist yet.

The key invariant is that later phases can add implementations without changing the frozen contracts introduced here:

- Hydra top-level groups remain `task`, `data`, `model`, `trainer`, `logging`, `runtime`, and `experiment`
- batch dataclass field names remain frozen
- lowercase grapheme normalization remains the shared text frontend
- runtime defaults remain `torchrun` on GPUs `2,3`
- the TTS target remains `24 kHz / 80-bin mel`

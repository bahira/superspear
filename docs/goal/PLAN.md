# GOAL: farm the 21 new-domain tasks and report the best finds

Objective: the registry grew from 90 to 111 tasks (21 new tasks over 20 new domains,
commit `3be12a7`). Farm them with several seeded discovers, aggregate the best
formula per task, and hand back a report of the best finds. No ledger write, no push.

## Milestones

| # | Milestone | Done criterion | Quick win |
|---|-----------|----------------|-----------|
| 1 | Plan + farm harness | this file + `scripts/farm-batch.ts` runs one task | ✅ yes |
| 2 | Farm batch A (closed-form / graphics / stats) | 4 seeds done, per-task best recorded | ✅ `REPORTS/farm-A.md` |
| 3 | Farm batch B (LLM systems / bio / econ) | 4 seeds done, per-task best recorded | ✅ `REPORTS/farm-B.md` |
| 4 | Farm batch C (DSP / robotics / geo / crypto / science) | 4 seeds done, per-task best recorded | ✅ `REPORTS/farm-C.md` |
| 5 | Report | `docs/goal/REPORT.md` ranks the best finds with MSE, formula, seed | ✅ |
| 6 | Verify + local commit | `tsc --noEmit` passes, nothing pushed | ✅ |

## Method

- Harness: `scripts/farm-batch.ts --tasks=… --seeds=1,2,3,4 --out=REPORTS/farm-…`
  reuses the real entry point `runGroundedLoop` (never reimplements the loop) and keeps
  the best formula per task across seeds.
- Three batches run in parallel background processes (CPU-bound, so no subagents: they
  would only add context overhead and compete for the same cores).
- Determinism: explicit seeds; datasets are built through `withDataset`, so every seed
  sees the same data.
- A "find" is a task whose best MSE is finite; a "hit" is MSE ≤ 1e-8. Numbers come from
  the run, never from the text.
- Deadline: the loop caps a run at 45 s, so `budget` is set high and time is the limit.

## Notes

- GitHub issue mirroring was deliberately skipped: the repo already tracks this work
  (`docs/TOP100.md`, the domain files) and 5 more issues would only add noise to a
  66-issue backlog. The ledger lives here instead.
- The ledger is NOT written: these are exploratory champions. Promoting one is a
  separate, reviewed action.

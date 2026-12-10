# GOAL: finish what is left (dashboard, site, ledger promotion)

Objective: close the loose ends of the last sessions without breaking anything:
the Pulse dashboard still misses mobile polish and repo coverage, the site never
got its "fresh finds" showcase, and the two best discoveries (`kv_bytes_token`,
`arrhenius_lnk`) are still not in the ledger. The goal is to finish all of that
with verified numbers, and to stop before any push (a push needs explicit
approval and is not part of this goal).

## Milestones

| # | Milestone | Done criterion | Status |
|---|-----------|----------------|--------|
| 1 | Dashboard polish | mobile CSS pass + repo polling rotates over time; verified in the browser | ✅ done |
| 2 | Site: fresh finds | `docs/index.html` showcases the best finds with use cases; numbers match the runs | ✅ done |
| 3 | Stability check | 5 seeds on `kv_bytes_token` + `arrhenius_lnk`, median + spread reported | ✅ done (4/5 hits each, medians 4.72e-29 / 1.01e-29) |
| 4 | Ledger promotion | champion (+ fast if it survives the audit) written for the tasks that are stable | ✅ done (KV: no fast, it cost the same; Arrhenius: fast L2 at cost 6) |
| 5 | Audit + tests | `audit-champions --strict`, `audit-scaffolds --strict`, `tsc`, test suite green | ✅ done locally (wall-clock benches not reported) |
| 6 | Report + commit | `docs/goal/FINISH.md` written, everything committed locally, nothing pushed | ✅ done |

## Method

- Quick wins first (1, 2) while the CPU-bound bench (3) runs in the background.
- No subagents: milestones 1-2 are single-file edits (swarm would only add
  overhead), 3 is CPU-bound, 4-5 depend on 3. Documented instead of swarmed.
- Promotion rule: only a task whose 5-seed median is still excellent is
  promoted. A best-of-seeds champion is not a stable fact.
- Every promoted number is recomputed from the stored AST (the text rounds
  constants to 6 decimals) before it enters the ledger.
- The fast slot is promoted only if it has an AST that is cheaper than the
  champion and re-scores to the stored metric.
- Nothing is pushed: 3 commits already wait on `main`.

## Tracking

- One GitHub tracking issue mirrors this table (issue #comment on milestone
  completion) instead of six separate issues: the backlog already counts 66
  open issues and the goal does not need more noise.
- Ledger of progress in this file.

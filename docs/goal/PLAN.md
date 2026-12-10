# GOAL: do everything that is missing and that can be done

Objective: after the previous goal (dashboard, site, ledger promotion) the project
still has open backlog items that can be closed without pushing anything: the
quickstart is not 2 minutes, the repo root is cluttered with tracked scratch
files, the npm package README does not document its WASM environment or its API,
the numbers in README/site/PAPER/llms.txt have never been reconciled, and there
is no changelog nor copy-paste MCP config. This goal closes those points with
verified numbers, mirrors the work on the existing GitHub issues, and stops
before any push or publish (both need explicit approval).

## Milestones

| # | Milestone | Done criterion | Quick win | Status |
|---|-----------|----------------|-----------|--------|
| 1 | Quickstart 2 min | `README.md` has a copy-paste quickstart that runs with zero infra: install, one call, expected output | ✅ | ✅ done |
| 2 | Repo hygiene | tracked scratch files at the root (`repro2.ts`, `sprite*.png`) moved to a tidy folder after checking every reference; no build/test breaks (`spear-hall-of-fame.json` stays: 36 code references) | ✅ | ✅ done |
| 3 | Package docs | `packages/spear-kernels/README.md` documents the WASM environment and the exported API (from `index.d.ts`) | ✅ | ✅ done |
| 4 | Doc consistency | every count (kernels, tasks, registry) in README / site / PAPER / llms.txt compared to the ledger/registry source of truth; mismatches listed and fixed or filed | | ✅ done |
| 5 | MCP copy-paste config | README shows a ready MCP config block for Claude/Cursor/agents | ✅ | ✅ done |
| 6 | Changelog + CI overview | `CHANGELOG.md` (from the real history) and a short CI job list in the README | ✅ | ✅ done |
| 7 | Report + local commit | `docs/goal/REPORT.md` written, milestones ticked, one local commit, nothing pushed | | ✅ done |

## Method

- Quick wins first (1, 2, 3, 5, 6); milestone 4 is a wide read-only audit and runs
  as a parallel subagent writing to `docs/goal/docs-consistency.md`.
- Nothing is deleted: scratch files are moved, not removed (git keeps them anyway).
- No push, no npm publish, no PR: explicit approval only.
- Existing GitHub issues are reused (#76 quickstart + hygiene, #74 doc
  reconciliation, #69 package README): progress is commented there instead of
  creating duplicate issues.

## Tracking

- Issues: #76 (milestones 1, 2, 6), #69 (milestone 3), #74 (milestone 4).
- Ledger of progress in this file.

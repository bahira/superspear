# GOAL report: do everything that is missing and that can be done

Tracking issues: #76 (quickstart + hygiene), #69 (package README), #74 (doc
numbers). Plan: `docs/goal/PLAN.md`. Nothing is pushed, published or opened as a PR.

## Milestones

| # | Milestone | Status | What was verified | Residual risk |
|---|-----------|--------|-------------------|---------------|
| 1 | Quickstart 2 min | ✅ done | `README.md`: `npm install spear-kernels` + one call, values printed from a real run (silu(2) = 1.7615941559557646, sigmoid fast(3) = 0.9249918871181166, gaussian_cdf speedup 1.4782608695652173). | None: no infra needed. |
| 2 | Repo hygiene | ✅ done | `repro2.ts` → `scripts/repro-erf-mish.ts` (fixed to ESM, ran: ERF OK / MISH OK); `spear-hall-of-fame.json` was NOT moved after the first try (36 code references) and is back at the root; `sprite*.png` → `img2threejs/` with the 6 absolute paths in its JSON specs updated. `tsc` 0 errors, package smoke 444/444, wasm parity 92/92, site-data-fresh 92/92. | The `img2threejs` JSONs are data, not build inputs; nothing runs them in CI. |
| 3 | Package docs | ✅ done | `packages/spear-kernels/README.md`: WASM environment (imports, runtimes, C/PyTorch targets) + API table from `index.d.ts`. WASM example re-run: 1.7615941559557646, identical to the JS backend. | README prose is not covered by a test. |
| 4 | Doc consistency | ✅ done | Audited by a subagent (`docs/goal/docs-consistency.md`), every count re-verified by me from the ledger / registry / package: 111 tasks, 92 kernels, 61 MSE < 1e-30 (44 zero), 75 ≤ 1e-12, 78 ≤ 1e-8, 56 fast slots (54 strictly cheaper), 36 faster than exact. Fixed in README, RESEARCH-REFERENCE (headline table, badge, fast-slot line, bench line), `docs/index.html` (meta, og, 3 stats), `docs/llms.txt`. Browser check: data-count 92 / 56 / 75, 0 console error. | `PAPER.md`, `LAUNCH_POST.md`, `RELEASE_NOTES.md` still show their historical snapshot numbers (they are dated documents, not current claims) — left for issue #75. Version drift remains: package.json 1.10.3, package 1.11.0 (published), Cargo 0.1.0, release notes v1.0.0. |
| 5 | MCP copy-paste config | ✅ done | `README.md` and `RESEARCH-REFERENCE.md` now show a clone + `npm ci` + `mcpServers` JSON block (forward slashes on Windows). | Not executed against a real MCP client in this session. |
| 6 | Changelog + CI overview | ✅ done | `CHANGELOG.md` written from `git log` (only tag `v1.0.0`; unreleased section lists the real commits); README lists the 3 CI jobs and what they run (`ci.yml`). | The "v1.10.3" section groups release-line work without per-commit dates (no tags to anchor it). |
| 7 | Report + local commit | ✅ done | This file + `PLAN.md` ticks + one local commit. | No push. |

## Socratic review of the subagent's audit

- *What exactly did you verify?* Counts from the ledger, the registry, the package, the site data and `laws.json`; line numbers for each claim.
- *What would falsify this?* A wrong ledger count or a task count that differs from `buildTasks()`.
- *Resolution:* I re-ran every count independently (92 ledger files, 92 package ids, 111 `buildTasks()` ids, `laws.json` taskCount 111, 61/44/75/78/56/54/36 from the bundle keys `metric` and `fast`). All match the report; I trusted none of them blindly.

## What was not done, on purpose

- No push, no npm publish, no PR (explicit approval only).
- `PAPER.md` / `LAUNCH_POST.md` / `RELEASE_NOTES.md` numbers not rewritten: they are historical documents and the paper has its own open issue (#75).
- Version numbers not bumped: that is a release decision (#67).

## Residual risk

- The counts are a snapshot of today's ledger; any new promotion makes them stale again (CI `test-site-data-fresh` only covers `docs/kernel-data.js`).
- `img2threejs/*.json` now reference `img2threejs/sprite-front.png` relatively; a consumer resolving paths from the repo root would need the prefix.

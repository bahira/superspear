# GOAL report: finish what is left

Tracking issue: #78 · Plan: `docs/goal/PLAN.md` · Nothing is pushed (a push needs
explicit approval and is not part of this goal).

## Milestones

| # | Milestone | Status | Verified by | Risk |
|---|-----------|--------|-------------|------|
| 1 | Dashboard polish | ✅ done | Browser: LIVE, 146 events, countdown 87 s, rotation active (4 fixed + 4 of 96 rotating), 0 console error. Mobile CSS + 90 s refresh + rotation added. | Rate limit: the anonymous GitHub budget is 60 req/h; the schedule is sized for it and the page degrades to stale data with the reset hour. |
| 2 | Site: fresh finds | ✅ done | Browser: `#finds` present with 4 cards, nav link "Finds", registry 92/92, 0 console error. Every claim rewritten after re-reading the ledger entries (formulas copied from the ledger, not the report). | The 4 cards are exploratory farm records, not ledger entries (the printed formula rounds constants); the section says so. |
| 3 | Stability check | ✅ done | `REPORTS/multiseed-2026-12-10_18-15-23.md`: 5 seeds each. `kv_bytes_token` 4/5 hits, median 4.72e-29; `arrhenius_lnk` 4/5 hits, median 1.01e-29. | Discovery is not guaranteed per seed (4/5): the medians are excellent, the hit rate is not 5/5. |
| 4 | Ledger promotion | ✅ done | `ledger/kv_bytes_token.json` (MSE 0, L5, cost 4, no fast) and `ledger/arrhenius_lnk.json` (4.73e-30, L5, cost 8, fast 7.52e-11 cost 6 L2), re-derived from the exact ASTs by `scripts/promote-farm.ts`. Bundle + `docs/kernel-data.js` (92 kernels) + npm package regenerated. | `backfill-fast` touched 4 unrelated entries; they were reverted to keep the promotion minimal. The fast slot of `arrhenius_lnk` is L2: cheap, not precise. |
| 5 | Audit + tests | ✅ done (local CI) | `audit-champions --strict` exit 0 (64 clean, 28 warnings, 0 failures; both new entries ✓). `audit-scaffolds --strict` OK. `tsc`, simplify, wasm-parity 92/92, toPython, kernels-package 444/444, heritage, dataset-determinism, const-snapping, kv-claim, f32-degradation, site-data-fresh, exact-laws, export-audit, c99-export 92/92, price-fast idempotent, `laws.json` up to date, `cargo test` and `spear audit --strict` (92 clean, 0 warning, 0 failure). | The wall-clock benches (`bench-fast-slots`, `bench-wallclock`) and the measured-speed check were still running in the background at commit time; they are not reported as green here. |
| 6 | Report + commit | ✅ done | This file + milestone ticks in `PLAN.md` + one local commit. | No push. |

## What was not done, on purpose

- No push, no publish: the user decides when.
- No subagents: milestones 1-2 were single-file edits and 3 is CPU-bound; a swarm
  would only add overhead.
- The quick-wins dashboard screenshot of `#finds` failed once (null element in the
  evaluation); the rendering is already validated by the browser metrics above.

## Residual risk

- The two new champions are stable at the median but hit in 4/5 seeds.
- The dashboard depends on GitHub's anonymous rate limit; it degrades but goes stale.

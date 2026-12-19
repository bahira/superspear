# TOP100 / discovery-backlog quick-win survey

Date: 2026-12-19 · Tree: `C:\Users\Yuri\Documents\superspear` @ `6d502d6`
(+ uncommitted `docs/goal/PLAN.md`, untracked `docs/goal/inventory.md`).
Read-only survey: no source file, ledger entry or existing document was modified. The only
command executed was the read-only MCP smoke test.

Method: read `docs/TOP100.md` and `docs/DISCOVERY-BACKLOG.md` in full, then grepped the code
path named by every effort-S candidate to confirm the item is still open (the 2026-12-09
status line in TOP100 is stale: CI has since covered several items it lists as open).
Ranking criteria: (a) effort S or trivial M, (b) no new task domain and no farm run,
(c) gated by an existing script or a small new test.

## Ranked shortlist

| rank | item | evidence it is still open | effort | gating test |
|---|---|---|---|---|
| 1 | TOP100 #23 - wire the MCP smoke test into CI | `scripts/test-mcp.js` exists; grep `mcp` in `.github/` = 0; `ci.yml:9-197` has no MCP step; `src/mcp/server.ts:52` version `1.3.0` vs `1.11.3` | S | `scripts/test-mcp.js` |
| 2 | Backlog §3.1 remainder - expose `minSlack`/`maxSlack` in ledger + package meta | `factories.ts:387-402,444` computes it; no `secondary` in `scripts/`; `promote-farm.ts:89-104` drops it; `gen-kernels-package.ts:138-139,279` has no cert field | S | `scripts/test-certified-tasks.ts` (+ `test-kernels-package.ts`) |
| 3 | TOP100 #48 - robustness suite for exports | no corruption/missing-shard test: grep `robust\|corrupt` in `scripts/` only hits one-off ledger tools and a robust sigma | S | new small test beside `export-audit` (`ci.yml:133-134`) |
| 4 | TOP100 #42 - signed per-export manifest | `export-c99.ts:52-58,92-99` manifest = id/file/slot/variables/source only; `test-c99-export.ts:51` reads kernels only | S | `scripts/test-c99-export.ts` |
| 5 | TOP100 #21 - repro scripts `bench_repro.ps1` / `.sh` | `glob **/bench_repro*` = 0 files | S | the scripts themselves (call existing benches) |
| 6 | TOP100 #64 - composition sweeps for multi-variable kernels | `composition-audit.ts:101-102` skips multi-var as n/a | M | `scripts/composition-audit.ts` (must first be made to fail on anomalies) |
| 7 | TOP100 #43 - Freivalds verifier | only mentioned in docs (`TOP100.md:56`, `CODEX-INTEGRATION.md:50`), no code | S | new small test + exact reference |
| 8 | TOP100 #1 - hinge basis for fast slots | no `hinge` op in `src/lib/spear`; `ledger/sigmoid.json` fast slot is the rational `0.619014·x/(1.369594+\|x\|)+0.5` | S | `scripts/bench-fast-slots.ts` + `audit-champions --strict` |
| 9 | TOP100 #51 - declare training-domain-only use in ledger/meta | `composition-audit.ts:128-132` already declares it in the report, but the ledger and package `meta` carry no domain | S | `scripts/composition-audit.ts` / `test-kernels-package.ts` |
| 10 | TOP100 #47 - stdin JSON Lines worker protocol | grep `stdin` in `spear-rs/src` = 0 matches | S | `cargo test` |
| 11 | TOP100 #14 - ship the MCP server via npm | root `package.json` has no `bin`; only `packages/spear-kernels` exists | S | local `node scripts/test-mcp.js` + a bin smoke test (publish needs approval) |

Docs-only S items (#10 bands-only policy, #11 RESULTS.md discipline, #44 "what doesn't
work" table, #94 kv_cache exclusion, #95 debug-script cleanup) are not ranked: no
existing script or honest small test gates them, only review. #14 is ranked last because
its end value (npm publish) is an irreversible action needing explicit approval.

## Top 5 in detail

### 1. TOP100 #23 - Wire the MCP smoke test into CI

Exact text (`TOP100.md:36`): "**Wire the MCP smoke test into CI** - it exists but CI has
zero MCP step, and versions drift (server 1.3.0, repo 1.10.3, npm 1.11.0) - issue #77 - effort S"

Where the code lives:
- `scripts/test-mcp.js:1-47` - the smoke test: spawns `src/mcp/server.ts` over stdio,
  sends `initialize` + `tools/list`, exits 0 when the tool list arrives, exits 1 after a
  15 s timeout (line 46).
- `.github/workflows/ci.yml:9-197` - the `verify` job. Grep for `mcp` under `.github/`
  returns no match: nothing runs the test.
- `src/mcp/server.ts:52` - `version: "1.3.0"`, while `package.json:3` and
  `packages/spear-kernels/package.json:3` are `1.11.3`. That is the drift the item names.

Verified locally (read-only): `node scripts/test-mcp.js` exits 0 and prints
`SERVER: spear-kernels 1.3.0` (twice - the line buffer is not cleared after parsing, a
cosmetic quirk) and `TOOLS: discover, list_kernels, get_kernel, evaluate_kernel, run_benchmark`.

Done would look like: one `verify` step `node scripts/test-mcp.js`, plus (optional) one
assertion that the server version equals the root package version, or that the server reads
it from a single source.

Gating test: `scripts/test-mcp.js` itself.

### 2. DISCOVERY-BACKLOG §3.1 remainder - expose the certified envelope

Exact text (`DISCOVERY-BACKLOG.md:59-60`): "Reste : exposer le certificat (`minSlack`,
`maxSlack`) dans le ledger et le `meta` du package."

Where the code lives:
- `src/lib/spear/tasks/factories.ts:387-402` computes `{min, max}` signed slack per sample;
  line 444 returns `secondary: s.min` from `evaluate`.
- Nothing persists it: grep `secondary` in `scripts/` = 0 matches;
  `scripts/promote-farm.ts:89-104` builds the ledger entry without a cert field;
  `ledger/exp_win_hi.json` keys are only
  taskId/title/direction/metric/level/formula/seed/iteration/speed/tree/source.
- `scripts/gen-kernels-package.ts:138-139` emits only `metric` in `meta`; the documented
  `KernelMeta` (line 279) is metric/level/formulaCost/exactCost/speedupVsExact/vsIterative.

Done would look like: `cert: {minSlack, maxSlack}` on the three certified entries
(`exp_win_hi`, `sqrt_lo`, `log_win`) and in the package `meta`, with a test asserting
`minSlack >= 0`, `metric === maxSlack` for a feasible formula and package value === ledger value.

Gating test: `scripts/test-certified-tasks.ts:23-31` (extend) and `scripts/test-kernels-package.ts`.

### 3. TOP100 #48 - Robustness suite for exports

Exact text (`TOP100.md:64`): "**Robustness suite for exports** - corrupted files and
missing shards, modelled on robustness_safetensors.py / merge_robustness.py - XENO-TOP50 #41 / issue #59 - effort S"

Where the code lives: no such test. Grep `robust|corrupt|missing shard` over `scripts/`
only hits `fix-ledger-encoding.ts:3`, `clean-ledger.ts:1` and `bench-wallclock.ts:223`
(robust sigma). The exporters are tested on the happy path only (`scripts/export-audit.ts`,
`scripts/test-c99-export.ts`).

Done would look like: a small test that feeds (a) corrupted ledger JSON, (b) a manifest entry
whose `.c` file is missing, (c) an invalid parameter list / identifier / output collision to
the paths already written in `scripts/export-c99.ts:73-86`, asserting a clear non-zero error
and no partial manifest.

Gating test: the new test, wired beside `export-audit` in `ci.yml:133-134`;
`scripts/test-c99-export.ts:110` already exits 1 on parity failures as the pattern.

### 4. TOP100 #42 - Signed per-export manifest

Exact text (`TOP100.md:55`): "**Signed per-export manifest** - ledger ID, AST hash,
backend, compiler flags, target, numeric contract and corpus hash; hashes prove identity,
not correctness - XENO-TOP50 #42 / issue #60, CODEX-INTEGRATION section 5 - effort S"

Where the code lives: `scripts/export-c99.ts:52-58` (manifest entry = id/file/slot/variables/source)
and `:92-99` (header = standard/scalar/slot/count/skipped/kernels). No AST hash, backend,
flags, target, numeric contract or corpus hash. `scripts/test-c99-export.ts:51` parses only `kernels`.

Done would look like: the manifest gains `astHash` (sha256 of the serialized AST),
`backend: "c99"`, compiler flags, target, the per-kernel numeric contract from
`scripts/parity-shared.ts`, and a ledger corpus hash; `test-c99-export` recomputes each AST
hash from `ledger/<id>.json` and fails on mismatch (a tampered manifest is the negative test).

Gating test: `scripts/test-c99-export.ts` (`ci.yml:150-151`).

### 5. TOP100 #21 - Repro scripts

Exact text (`TOP100.md:34`): "**Repro scripts bench_repro.ps1 / .sh** - check the command
and protocol into the repo so every key bench can be replayed - XENO-TOP50 #37 / issue #32 - effort S"

Where the code lives: no `bench_repro*` file exists (glob). The benches to replay exist:
`scripts/bench-wallclock.ts`, `scripts/bench-fast-slots.ts`, `scripts/bench-multiseed.ts`.

Done would look like: `bench_repro.ps1` and `bench_repro.sh` running the same commands with
the same protocol (gcc present, no LTO, median of reps), failing fast, referenced from the
README/REPORTS.

Gating test: run the scripts on a clean checkout; they call the existing benches, whose
tables are the evidence.

## Already done - cross off

These TOP100 items are already satisfied in the current tree (the 2026-12-09 status line
predates several CI changes):

| item | evidence |
|---|---|
| #9 median benchmark harness | `bench-wallclock.ts:37` "median over this many timed reps"; `bench-fast-slots.ts:5,191` median of 9x40 |
| #12 per-variable independent parity probes | `test-wasm-parity.ts:29` "each variable is scaled independently" |
| #13 npm package drift guard | `ci.yml:45-48` regen + `git diff --exit-code`, `ci.yml:53-54` versions agree |
| #15 fix the paper contradiction | no `1840` in `paper/main.tex`; `PAPER.md:97-101` states the x1840 Monte-Carlo and that the champion's real ratio is x1.48 |
| #17 execute C99 exports in CI | `ci.yml:150-151` `test-c99-export.ts` |
| #18 measured-speed gate for fast slots | `ci.yml:157-158` `bench-fast-slots.ts`; `audit-champions.ts:262-269` `speedup-not-real` is a fail |
| #19 disclose f32 error beside exact kernels | `REPORTS/f32-degradation.md:1-9` lists every champion's f32 deviation; `ci.yml:124-125` runs the generator (caveat: the report itself is not freshness-checked) |
| #22 fix the package README WASM env | `ci.yml:45-48` (README regenerated) + `ci.yml:58-59` `test-kernels-package.ts` |
| #24 publish fast-slot error multipliers | `REPORTS/fast-slots-bench.md:9-11` has the `error x` column |
| #49 2-minute quickstart + repo hygiene | `docs/goal/REPORT.md:10-11`: quickstart shipped, sprites moved; leftover `Copie`/`.zip` files are gitignored (`.gitignore`), remaining tracked root junk: `gelu-swap-results.json`, `kv-real-results.json`, `wasm-smoke.test.ts` |
| #50 probe-f32 as a permanent inter-backend audit | `ci.yml:124-125`; `probe-f32.ts:1-4` is now a real per-node f64/f32 differential evaluator |
| #74 wire torch parity into CI | `ci.yml:237-258` operators job |
| #96 keep autosteer documented and off | `loop.ts:156` `SPEAR_AUTOSTEER === "1"` (default off); `REPORTS/DISCOVER_AUTOSTEER.md` exists |

## Partially done - not crossable yet

| item | what is done | what remains |
|---|---|---|
| #16 reconcile numbers across docs | README/site/RESEARCH-REFERENCE fixed (`docs/goal/docs-consistency.md`) | `PAPER.md`, `LAUNCH_POST.md`, `RELEASE_NOTES.md` left as historical (`docs/goal/REPORT.md:27`); no docs-vs-docs CI audit |
| #20 re-validate 19 OOD champions | `audit-champions.ts:301-306` reports them | `ood-violation` is a warn, not a domain gate |
| #51 training-domain-only declaration | `composition-audit.ts:128-132` auto-declares clamp-kernel caveats in the report | not in ledger, package meta or task docs |
| #52 bessel_j0 cost-model over-promise | published speedup is now measured x0.369 sourced from measurement (`ledger/bessel_j0.json`) | the cost model still predicts x0.597 vs x0.369 (agreement 0.62 -> `audit-champions.ts:270-278` warns) |
| #57 machine-readable validation manifest | `export-c99.ts` writes a manifest (id/file/slot/variables/source) | no AST/domain fixtures, no hashes |

## Excluded by scope

- Farm/search items (#2, #3, #4, #34, #35, #38, #45, #54, #63, #80) and the DISCOVERY
  P0/P1 tasks: need runs or new task domains.
- Non-trivial M/L items (#25-33, #39-40, #58-62, #65-73, #75-91, #97-100): bigger than a
  quick win, even when they do not need a farm.
- XENO-side / other-codebase items (#41, #46, #92, #93, #98, #99): not in this repo's code.
- External actions (#56 post the launch).

# Doc consistency audit

Read-only audit of the headline numbers across the documentation, checked against
the repository itself (2026-12-10, working tree `C:\Users\Yuri\Documents\superspear`).

Some documents describe a frozen research snapshot ("the documented research snapshot
reports …") rather than the current tree. They are still listed as MISMATCH when the
number no longer equals the current source of truth, because that is the consistency
question; the note column says when a document is explicitly historical.

## Source-of-truth counts (with the exact command used)

All commands run from the repo root. PowerShell for file counts, Node for JSON/JS data.

### 1. Ledger entries (kernel records)

```powershell
(Get-ChildItem ledger -Filter *.json -File | Measure-Object).Count
# 93
```

`ledger/` holds 93 JSON files, but one is the Hall of Fame. Excluding it:

```js
node -e "const fs=require('fs');const files=fs.readdirSync('ledger').filter(f=>f.endsWith('.json')&&f!=='spear-hall-of-fame.json');console.log('records',files.length)"
# records 92
node -e "const h=require('./ledger/spear-hall-of-fame.json');console.log(Object.keys(h).length)"
# 92
```

**Kernel records = 92; Hall-of-Fame entries = 92.**

### 2. Registry tasks (TaskDefs)

`src/lib/spear/tasks/index.ts` builds the registry from 27 domain modules
(`SOURCES.flatMap((m) => m.defs())`). Executed with the repo's own `tsx`:

```powershell
node_modules/.bin/tsx -e "import { buildTasks } from './src/lib/spear/tasks/index.ts'; const t = buildTasks(); console.log('TASKS', t.length); console.log('UNIQUE', new Set(t.map(x=>x.id)).size)"
# TASKS 111
# UNIQUE 111
```

Corroborated by the generated Rust data:

```js
node -e "const d=require('./spear-rs/data/laws.json');console.log('taskCount',d.taskCount,'tasks',d.tasks.length)"
# taskCount 111 tasks 111
```

**Registered tasks = 111 (111 unique ids).**

### 3. Published package kernels

```js
node -e "console.log(require('./packages/spear-kernels/index.cjs').kernelIds.length)"
# 92
```

**Published kernels = 92.**

### 4. Site data entries

`docs/kernel-data.js` assigns to `window.SPEAR_KERNELS`, so `window` must be stubbed:

```js
node -e "global.window={}; require('./docs/kernel-data.js'); console.log(window.SPEAR_KERNELS.length)"
# 92
```

**Site entries = 92.**

### 5. Rust laws

```js
node -e "const d=require('./spear-rs/data/laws.json');console.log(Object.keys(d),d.tasks.length)"
# [ 'note', 'taskCount', 'withLaw', 'withDomain', 'tasks' ] 111
```

**`spear-rs/data/laws.json` = 111 tasks (taskCount 111, withLaw 84, withDomain 44).**
It agrees with the registry count (111).

### 6. Derived ledger statistics (used for the solve/fast-slot claims)

```js
node -e "const fs=require('fs');const files=fs.readdirSync('ledger').filter(f=>f.endsWith('.json')&&f!=='spear-hall-of-fame.json');const recs=files.map(f=>({f,...JSON.parse(fs.readFileSync('ledger/'+f,'utf8'))}));const vals=recs.map(r=>r.metric);console.log('exact zero',vals.filter(v=>v===0).length);console.log('MSE<1e-30',vals.filter(v=>v<1e-30).length);console.log('MSE<=1e-12',vals.filter(v=>v<=1e-12).length);console.log('MSE<=1e-8',vals.filter(v=>v<=1e-8).length);const fast=recs.filter(r=>r.fast);console.log('fast slots',fast.length);console.log('fast strictly cheaper',fast.filter(r=>r.speed&&typeof r.speed.formulaCost==='number'&&r.fast.formulaCost<r.speed.formulaCost).length);console.log('fast without champion cost',fast.filter(r=>!(r.speed&&typeof r.speed.formulaCost==='number')).map(r=>r.f))"
```

Output:

```
exact zero 44
MSE<1e-30 61
MSE<=1e-12 75
MSE<=1e-8 78
fast slots 56
fast strictly cheaper 54
fast without champion cost [ 'implied_vol.json', 'pendulum_hybrid.json' ]
```

**Exact zero = 44; MSE < 1e-30 = 61; MSE ≤ 1e-12 = 75; MSE ≤ 1e-8 = 78;
validated fast slots = 56 (54 strictly cheaper; 2 have no champion cost to compare).**

Cost-model speed check for the "faster than exact reference" claim:

```js
node -e "...console.log('champion cost-model faster than exact',recs.filter(r=>r.speed&&r.speed.speedup>1).length)"
# champion cost-model faster than exact 36
```

**Champions cheaper than their exact reference (cost model) = 36.**

## Mismatches

| file:line | claim | real | verdict |
|---|---|---|---|
| README.md:89 | "90 registered tasks" | 111 | MISMATCH |
| README.md:89 | "60 exact solves (MSE < 1e-30" | 61 | MISMATCH |
| README.md:89 | "43 at exactly zero" | 44 | MISMATCH |
| RESEARCH-REFERENCE.md:3 | badge "kernels-90" | 92 | MISMATCH |
| RESEARCH-REFERENCE.md:49 | "Registered tasks **90**" | 111 | MISMATCH |
| RESEARCH-REFERENCE.md:50 | "Exact solves (MSE < 1e-30) **60** (43 at exactly zero)" | 61 (44 at zero) | MISMATCH |
| RESEARCH-REFERENCE.md:51 | "Validated fast slots (level ≥ 2) **55**" | 56 | MISMATCH |
| RESEARCH-REFERENCE.md:57 | "last release line (v1.11.0)" | root package.json is 1.10.3; npm package is 1.11.0 | MISMATCH (version drift) |
| RESEARCH-REFERENCE.md:65 | "Validated fast slots read 65 → **55**" | 56 | MISMATCH |
| RESEARCH-REFERENCE.md:65 | "**31 records** carry `speedupSource: \"measured\"`" | 0 records carry that field; 72 records carry `speed.measured` | MISMATCH (extra finding) |
| RESEARCH-REFERENCE.md:259 | "**55 of 90 tasks** keep a validated fast slot" | 56 of 92 ledger records | MISMATCH |
| RESEARCH-REFERENCE.md:259 | "(53 strictly cheaper than their champion)" | 54 strictly cheaper | MISMATCH |
| docs/index.html:9 | "live registry of 90 parity-audited kernels" | 92 | MISMATCH |
| docs/index.html:9 | "73 solved to MSE ≤ 1e-12" | 75 | MISMATCH |
| docs/index.html:9 | "43 at exactly zero" | 44 | MISMATCH |
| docs/index.html:11 | "90 evolved math kernels" | 92 | MISMATCH |
| docs/index.html:11 | "73 at MSE ≤ 1e-12" | 75 | MISMATCH |
| docs/index.html:270 | stat counter "90" evolved kernels | 92 | MISMATCH |
| docs/index.html:271 | stat counter "55" fast slots "(53 strictly cheaper)" | 56 (54 strictly cheaper) | MISMATCH |
| docs/index.html:272 | stat counter "73" MSE ≤ 1e-12 "(43 at exactly zero)" | 75 (44) | MISMATCH |
| docs/llms.txt:7 | npm package "(90 kernels, 55 fast slots)" | 92 kernels, 56 fast slots | MISMATCH |
| docs/llms.txt:22 | "90 registered tasks" | 111 | MISMATCH |
| docs/llms.txt:22 | "60 solved to MSE < 1e-30" | 61 | MISMATCH |
| docs/llms.txt:22 | "43 at exactly zero" | 44 | MISMATCH |
| docs/llms.txt:22 | "73 ≤ 1e-12" | 75 | MISMATCH |
| docs/llms.txt:22 | "76 ≤ 1e-8" | 78 | MISMATCH |
| docs/llms.txt:23 | "55 fast slots" | 56 | MISMATCH |
| PAPER.md:14 | "Across a 90-task benchmark registry" | 111 | MISMATCH |
| PAPER.md:16 | "SPEAR produced 43 exact solutions" | 44 at exactly zero (61 at MSE < 1e-30) | MISMATCH |
| PAPER.md:48 | "1e-3 for 8 documented kernels" | `PARITY_BUDGET` in scripts/parity-shared.ts has 9 entries at 1e-3 | MISMATCH (extra finding) |
| LAUNCH_POST.md:5 | "**90-task registry**" | 111 | MISMATCH |
| LAUNCH_POST.md:5 | "**76 exact solutions** (MSE ≤ 1e-8" | 78 | MISMATCH |
| LAUNCH_POST.md:5 | "43 at exactly 0" | 44 | MISMATCH |
| LAUNCH_POST.md:14 | npm package "(`spear-kernels`, 47 kernels" | 92 | MISMATCH |
| RELEASE_NOTES.md:7 | "**48-task benchmark registry**" | 111 | MISMATCH (historical v1.0.0 note) |
| RELEASE_NOTES.md:8 | "**14 exact solutions** … including 7 records at *exactly* 0" | 44 at exactly zero | MISMATCH (historical v1.0.0 note) |
| RELEASE_NOTES.md:9 | "**18 kernels faster** than their exact reference kernel" | 36 | MISMATCH (historical v1.0.0 note) |
| RELEASE_NOTES.md:18 | "**47 production kernels**" | 92 | MISMATCH (historical v1.0.0 note) |

`packages/spear-kernels/README.md` contains no claim about kernel/task/ledger counts
(only backend facts such as "Node ≥ 16" and the ±1e-4 / ±1e4 protected-division rails),
so it has no row.

## Matching claims

| file:line | claim | real | verdict |
|---|---|---|---|
| README.md:30 | `kernelIds.length; // 92 published kernels` | 92 | MATCH |
| docs/index.html:335 | "registry grew from 90 to 111 tasks across 20 new fields" | 111 tasks; README lists the same 20 domains | MATCH |
| docs/llms.txt:23 | "36 kernels faster than their exact reference law" | 36 (cost model, `speed.speedup > 1`) | MATCH |
| PAPER.md:17 | "36 kernels faster than their exact references in an ALU/SFU cost model" | 36 | MATCH |
| LAUNCH_POST.md:5 | "**36 kernels are cheaper than their exact reference**" | 36 | MATCH |
| RESEARCH-REFERENCE.md:54 | "9 documented kernels at 1e-3" | 9 entries at 1e-3 in `PARITY_BUDGET` | MATCH |
| LAUNCH_POST.md:10 | "1e-3 for 9 documented kernels" | 9 | MATCH |

## Version drift

| file:line | version |
|---|---|
| package.json:3 | `1.10.3` |
| packages/spear-kernels/package.json:3 | `1.11.0` |
| spear-rs/Cargo.toml:3 | `0.1.0` |
| RELEASE_NOTES.md:1 | `v1.0.0` (the only version in the file) |
| RESEARCH-REFERENCE.md:57 | `v1.11.0` ("last release line") |
| LAUNCH_POST.md:1 | `v1.0.0` |
| docs/index.html, docs/llms.txt | no version string |

Four different version numbers coexist: root `1.10.3`, npm package `1.11.0`,
Rust crate `0.1.0`, release notes / launch post `v1.0.0`. The root `package.json`
is `"private": true`, but the RESEARCH-REFERENCE "last release line v1.11.0" matches
only `packages/spear-kernels`, not the root package.

## What I did not check

- Per-record accuracy and speed numbers in the Hall-of-Fame tables (MSE values,
  ×N speedups, seed numbers) — only the aggregate counts were audited.
- Whether each ledger record is still reproducible from its seed.
- Wall-clock benchmarks; the "36 faster" figure is the cost-model count only.
- KV-cache, XENO/Hugging Face size figures (113.65 GB → 75.38 GB, 80.31 % retention)
  and other one-off measurements that are not counts of the five sources of truth.
- The full text of PAPER.md beyond the first 200 lines, and the rest of
  RESEARCH-REFERENCE.md beyond the headline section and the fast-slot section.
- `docs/kernels.js` / `docs/spear-wasm.js` (other generated site assets) were not
  counted; only `docs/kernel-data.js` was audited as requested.

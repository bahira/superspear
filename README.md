# SPEAR - symbolic regression that exports numerical kernels

[![CI](https://github.com/bahira/superspear/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/superspear/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![kernels](https://img.shields.io/badge/kernels-92-brightgreen.svg)](packages/spear-kernels)
[![fast slots](https://img.shields.io/badge/fast%20slots-56-brightgreen.svg)](packages/spear-kernels)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

![SPEAR: evolve a closed form, audit every backend, ship it from one ledger](docs/readme-hero.svg)

SPEAR is an open-source symbolic regression engine. It searches for closed-form
mathematical expressions with seeded genetic programming and Pareto selection, then
exports them as WebAssembly, C99/CUDA C and PyTorch kernels. Every result is tracked
in a versioned ledger that records accuracy against computational cost.

The published package ships 92 kernels. Use it when you want a fast, inspectable
approximation of a function you can read, rather than a black-box fit.

## Quick start

```sh
npm install spear-kernels
```

```js
import { kernels, kernelIds } from "spear-kernels";

kernelIds.length;                        // 92 published kernels
kernels.silu.precise.eval(2);            // 1.7615941559557646
kernels.sigmoid.fast?.eval(3);           // fast slot, when one exists
kernels.gaussian_cdf.meta.speedupVsExact;
kernels.gelu.precise.c;                  // C source (CUDA __device__)
kernels.gelu.precise.py;                 // PyTorch source
```

Every kernel exposes `precise.{js,eval,c,py,wasmBase64}`, an optional `fast` variant,
and a `meta` block. A full WebAssembly example is in
[`packages/spear-kernels/README.md`](packages/spear-kernels/README.md#webassembly-backend).

## Dashboard

Every benchmark number below comes from the ledger ([`ledger/`](ledger)) and is
summarised in [`RESEARCH-REFERENCE.md`](RESEARCH-REFERENCE.md); the package version
is the one in [`packages/spear-kernels/package.json`](packages/spear-kernels/package.json).

| Metric | Value |
|---|---|
| Benchmark tasks registered | **114** |
| Audited kernels in the ledger | **92** |
| Solved to MSE < 1e-30 | **61** |
| Solved at exactly zero MSE | **44** |
| Solved to MSE ≤ 1e-12 / ≤ 1e-8 | **75** / **78** |
| Validated fast slots | **56** |
| Kernels faster than their exact reference (ALU/SFU cost model) | **36** |
| Published package | `spear-kernels` 1.11.3, zero runtime dependencies |

Accuracy is measured on the benchmark domains in the ledger. Extrapolation outside
them is not guaranteed.

## What is verified

| Claim | How it is checked |
|---|---|
| Kernel accuracy | Per-task ledger with seeded replay; 114 tasks registered, 92 audited as kernels |
| Cross-runtime parity | WASM↔JS, C99↔WASM, and JS/WASM/C/PyTorch operator parity in CI |
| C export is portable | MISRA-C export compiled with gcc, then compared against WASM output |
| Rust runtime matches | `cargo test --release` VM and cost parity |
| Results are reproducible | Documented seeds and replay instructions |

Division is protected on every backend, exactly like the engine: denominators are
floored at ±1e-4 (sign-preserving) and results are clamped to ±1e4. The discovered
formulas rely on those rails; do not swap in a bare `/`.

## Repository

| Path | What lives there |
|---|---|
| [`src/lib/spear/`](src/lib/spear) | The engine: GP search, cost model, AST → WASM / MISRA-C / PyTorch codegen |
| [`ledger/`](ledger) | One JSON per audited kernel: AST, metric, cost, speed, provenance |
| [`packages/spear-kernels/`](packages/spear-kernels) | The published npm package, generated from the ledger |
| [`spear-rs/`](spear-rs) | Rust runtime: executes, emits and benchmarks the ledger formulas |
| [`c99/`](c99) | Standalone C99 translation units exported from the ledger |
| [`validation/`](validation) | Python checks on real model internals (KV-cache policies, GELU swap) |
| [`integrations/`](integrations) | 3DSPEAR shader kit, PySR comparison harness, quantum baselines |
| [`scripts/`](scripts) | Discovery, audits, exports and package generation |
| [`docs/`](docs), [`paper/`](paper) | Site pages, reference docs and the paper source |

## Limits

- Accuracy is measured on the benchmark domains in the ledger. Extrapolation outside
  them is not guaranteed.
- Fast approximations trade accuracy for speed; the `meta` block states the trade.
- Operation-count estimates, wall-clock timings and comparisons against iterative
  algorithms are separate measurements and should be read separately.
- Results are benchmark-specific, not a claim of general symbolic discovery.

## Links

- [Project site](https://bahira.github.io/superspear/)
- [PULSE v2 Live Observatory Dashboard](https://bahira.github.io/superspear/dashboard.html)
- [npm package](https://www.npmjs.com/package/spear-kernels)
- [Full research reference](RESEARCH-REFERENCE.md)
- [Paper source](PAPER.md)
- [Changelog](CHANGELOG.md)

## License

MIT.

## Ecosystem

Part of a four-repo pipeline (superspear -> SpearVM -> brainlab -> experiments). See [SYNERGIES.md](SYNERGIES.md); siblings: [SpearVM](https://github.com/bahira/SpearVM), [brainlab](https://github.com/bahira/brainlab), [experiments](https://github.com/bahira/experiments), [superspear](https://github.com/bahira/superspear).

<div align="center">

# `SPEAR` (`superspear`)

**Seeded Genetic-Programming Symbolic Regression That Exports Verified WASM, MISRA-C99/CUDA & PyTorch Kernels**

[![CI](https://github.com/bahira/superspear/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/superspear/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels)
[![kernels](https://img.shields.io/badge/kernels-143-brightgreen.svg)](packages/spear-kernels)
[![fast slots](https://img.shields.io/badge/fast%20slots-91-brightgreen.svg)](packages/spear-kernels)
[![GitHub Pages](https://img.shields.io/badge/PULSE%20v2-Live%20Observatory-22c55e?logo=github)](https://bahira.github.io/superspear/dashboard.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[PULSE v2 Dashboard (`bahira.github.io/superspear`)](https://bahira.github.io/superspear/dashboard.html)** · **[Quickstart](#quick-start)** · **[Architecture](#architecture)** · **[Dashboard Ledger](#dashboard)** · **[SPEAR vs PySR](#standard-sr-head-to-head-spear-vs-pysr-62)** · **[Honest Limits](#honest-limits)**

![SPEAR: evolve a closed form, audit every backend, ship it from one ledger](docs/readme-hero.svg)

</div>

---

SPEAR is an open-source symbolic regression engine. It searches for closed-form mathematical expressions with seeded genetic programming and Pareto selection, then exports them as WebAssembly, C99/CUDA C, and PyTorch kernels. Every result is tracked in a versioned ledger recording accuracy against computational cost.

The published package (`spear-kernels` `1.12.0`) ships **`143` audited kernels** (`91` validated fast slots). Use it when you want a fast, inspectable approximation of a function you can read rather than a black-box fit.

## Architecture

```mermaid
flowchart LR
    GP["src/lib/spear/<br/>Seeded GP + Pareto Selection"] --> LED["ledger/<br/>143 Audited JSON Kernels"]
    LED --> PKG["spear-kernels 1.12.0<br/>JS · WASM · MISRA-C99 · CUDA · PyTorch"]
    LED --> RS["spear-rs/<br/>Rust VM & Cost Parity"]
    LED --> XL["xeno-lang (@spear_fast)<br/>& SpearVM Fast Slots"]
    LED --> UI["PULSE v2 Observatory<br/>bahira.github.io/superspear"]
```

## Quick Start

```sh
npm install spear-kernels
```

```js
import { kernels, kernelIds } from "spear-kernels";

kernelIds.length;                        // 143 published kernels
kernels.silu.precise.eval(2);            // 1.7615941559557646
kernels.sigmoid.fast?.eval(3);           // fast slot, when one exists
kernels.gaussian_cdf.meta.speedupVsExact;
kernels.gelu.precise.c;                  // C source (CUDA __device__)
kernels.gelu.precise.py;                 // PyTorch source
```

Every kernel exposes `precise.{js,eval,c,py,wasmBase64}`, an optional `fast` variant, and a `meta` block. Full WebAssembly example: [`packages/spear-kernels/README.md`](packages/spear-kernels/README.md#webassembly-backend).

### Drive It from an LLM (MCP, No Server to Host)

From a clone of this repo, add the stdio MCP server to any MCP client (Claude Desktop, Cursor, Windsurf, …):

```json
{ "mcpServers": { "spear": { "command": "npx", "args": ["tsx", "<repo>/src/mcp/server.ts"] } } }
```

Exposes fifteen tools: `discover` (supports `profile: "memory_bound"` Roofline + column pruning, `backend: "auto" | "ts" | "rust"` multi-thread `spear-rs` evolution, and `verifySpeed` C99 wall-clock reranking), `discover_codec` (packed 4/8-bit algebraic dequantizer & closed-loop DPCM predictor), `fuse_kernels` (multi-output CSE DAG single-pass C99 fusion), `discover_policy` (multi-budget eviction/routing policy), `discover_bf16` (exhaustive BF16 verification + C99 RNE kernel), `discover_index` (learned CDF index with exact error window), `discover_bound` (interval-arithmetic certified B&B envelope), `discover_grad` (Sobolev H¹ forward+backward CSE fusion), `discover_control` (closed-loop adaptive control & speculative draft law), `discover_ode` (RK4 ODE rollout & conserved invariant), `emit_fast` (interval-proven rail elision for C99 AVX2/NEON, 0-import WASM32 SIMD128 `f32x4`, CUDA, Triton, and WGSL; GPU runtime execution tagged `unverified`), `list_kernels`, `get_kernel`, `evaluate_kernel`, `run_benchmark`. Once `spear-mcp` is published, `{ "command": "npx", "args": ["-y", "spear-mcp"] }` is the whole config. Postgres is **only** needed by the local web dashboard; everything here runs without it.

## Dashboard

Every number comes from [`ledger/`](ledger) and is summarised in [`RESEARCH-REFERENCE.md`](RESEARCH-REFERENCE.md); package version matches [`packages/spear-kernels/package.json`](packages/spear-kernels/package.json).

| Metric | Value |
| :--- | :--- |
| Benchmark tasks registered | **143** |
| Audited kernels in the ledger (`ledger/`) | **143** (all published in `spear-kernels` 1.12.0) |
| Solved to MSE < 1e-30 | **68** |
| Solved at exactly zero MSE | **46** |
| Solved to MSE ≤ 1e-12 / ≤ 1e-8 | **84** / **88** |
| Validated fast slots | **91** |
| Kernels faster than their exact reference (ALU/SFU cost model) | **45** |
| Published package | `spear-kernels` 1.12.0, zero runtime dependencies |

## What Is Verified

| Claim | How It Is Checked |
| :--- | :--- |
| Kernel accuracy | Per-task ledger with seeded replay; 143 tasks registered, 143 audited as kernels |
| Cross-runtime parity | WASM↔JS, C99↔WASM, and JS/WASM/C/PyTorch operator parity in CI |
| C export is portable | MISRA-C export compiled with `gcc`, compared against WASM output |
| Rust runtime matches | `cargo test --release` VM and cost parity |
| Memory-bound axes (Roofline, codecs, CSE fusion, multi-budget policy) | `test-memory-bound.ts` & `bench-memory-bound.ts` in CI (`memory-bound-proof` job + artifact; DRAM `1.26x` 4-bit dequant, `1.39x` col-drop, `13.88x` SE(3) CSE fusion on Xeon 6975P-C) |
| Certified & dynamic discovery axes (BF16, learned index, interval bounds, H¹ grad, control, ODE/invariant) | `test-discovery-axes.ts` & `bench-discovery-axes.ts` in CI (`discovery-axes-proof` job + artifact) |
| Results are reproducible | Documented seeds and replay instructions |

Division is protected on every backend: denominators are floored at `±1e-4` (sign-preserving) and results clamped to `±1e4`. Discovered formulas rely on those rails; do not swap in a bare `/`.

## Repository Layout

| Path | What Lives There |
| :--- | :--- |
| [`src/lib/spear/`](src/lib/spear) | Engine: GP search, cost model, AST → WASM / MISRA-C / PyTorch codegen |
| [`ledger/`](ledger) | One JSON per audited kernel: AST, metric, cost, speed, provenance |
| [`packages/spear-kernels/`](packages/spear-kernels) | Published npm package, generated from the ledger |
| [`spear-rs/`](spear-rs) | Rust runtime: executes, emits, and benchmarks ledger formulas |
| [`c99/`](c99) | Standalone C99 translation units exported from the ledger |
| [`validation/`](validation) | Python checks on real model internals (KV-cache policies, GELU swap) |
| [`integrations/`](integrations) | 3DSPEAR shader kit, PySR comparison harness, quantum baselines |
| [`scripts/`](scripts) | Discovery, audits, exports, and package generation |
| [`docs/`](docs), [`paper/`](paper) | Site pages, reference docs, and paper source |

## Standard SR Head-to-Head: SPEAR vs PySR (`#62`)

14 canonical tasks (Nguyen-1/5/7/9, Vladislavleva-1/2/6/7, Korns-1/4, Feynman I.8.14, I.27.6, I.29.16, II.11.28) × 5 seeds, budgets `500–16000` evals, success = held-out test `NMSE <= 1e-3` ([report](REPORTS/standard-sr-head-to-head.md) · [protocol](integrations/pysr-comparison/standard/README.md)):

- **Final tier (`16000` evals) success rate:** SPEAR strictly higher on **5** tasks (`korns_4` `1.00 vs 0.40`, `nguyen_5` `1.00 vs 0.20`, `nguyen_9` `0.80 vs 0.40`, `vlad_6` `1.00 vs 0.40`, `feynman_II_11_28` `1.00 vs 0.80`); PySR higher on **1** (`nguyen_1` `1.00 vs 0.60`); ties on **8** (`korns_1` and `nguyen_7` at `1.00`; 6 tasks at `0.00` for both).
- **Caveats:** PySR `max_evals` includes constant-optimization evals (`should_optimize_constants=True`), whereas SPEAR uses Keijzer affine scaling on train (`pdiv` protected vs PySR unprotected `/`). Wall-clock includes Julia JIT per run (`2–10 s/run` SPEAR vs `1–4 s/run` PySR).

## Honest Limits

- Accuracy is measured on the benchmark domains in the ledger. Extrapolation outside them is not guaranteed.
- Fast approximations trade accuracy for speed; the `meta` block states the trade.
- Operation-count estimates, wall-clock timings, and comparisons against iterative algorithms are separate measurements and should be read separately.
- Results are benchmark-specific, not a claim of general symbolic discovery.

## Links

- [Project site](https://bahira.github.io/superspear/) · [PULSE v2 Live Observatory](https://bahira.github.io/superspear/dashboard.html) · [npm `spear-kernels`](https://www.npmjs.com/package/spear-kernels) · [Research reference](RESEARCH-REFERENCE.md) · [Paper](PAPER.md) · [Changelog](CHANGELOG.md)

## XENO 20-Site Ecosystem Observatory

Part of the four-repo pipeline (`superspear` → `SpearVM` → `brainlab` → `experiments`; see [SYNERGIES.md](SYNERGIES.md)) and the 20-site Observatory:

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v1.6.0` (`@packed`, `@warp_reduce`, `@kulisch`, `--cuda-graph`, `wasm32`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`MIT`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `91` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`MIT`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`MIT`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |

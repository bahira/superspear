<div align="center">

# `SPEAR` (`superspear`)

**Seeded Genetic-Programming Symbolic Regression That Exports Verified WASM, MISRA-C99/CUDA & PyTorch Kernels**

[![CI](https://github.com/bahira/superspear/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/superspear/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels)
[![kernels](https://img.shields.io/badge/kernels-143-brightgreen.svg)](packages/spear-kernels)
[![fast slots](https://img.shields.io/badge/fast%20slots-79-brightgreen.svg)](packages/spear-kernels)
[![GitHub Pages](https://img.shields.io/badge/PULSE%20v2-Live%20Observatory-22c55e?logo=github)](https://bahira.github.io/superspear/dashboard.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[PULSE v2 Dashboard (`bahira.github.io/superspear`)](https://bahira.github.io/superspear/dashboard.html)** · **[Master Infographic](#master-infographic)** · **[Quickstart](#quick-start)** · **[Architecture](#architecture)** · **[Dashboard Ledger](#dashboard)** · **[Next-Level Perf](#next-level-performance-stack)** · **[Top 10 Use Cases](#top-10-production-use-cases)** · **[24h Services](#commercial-services--24h-packs)** · **[SPEAR vs PySR](#standard-sr-head-to-head-spear-vs-pysr-62)** · **[Honest Limits](#honest-limits)**

![SPEAR: evolve a closed form, audit every backend, ship it from one ledger](docs/readme-hero.svg)

</div>

---

SPEAR is an open-source symbolic regression engine. It searches for closed-form mathematical expressions with seeded genetic programming and Pareto selection, then exports them as WebAssembly, C99/CUDA C, and PyTorch kernels. Every result is tracked in a versioned ledger recording accuracy against computational cost.

The published package (`spear-kernels` `1.12.1`) ships **`143` audited kernels** (`79` validated fast slots). Use it when you want a fast, inspectable approximation of a function you can read rather than a black-box fit.

## Master Infographic

![SPEAR Official Master Infographic — pipeline, CI benchmarks, Top 10 use cases, and 24h offers](docs/spear-infographic.svg)

Interactive version: **[bahira.github.io/superspear/#infographic](https://bahira.github.io/superspear/#infographic)** · Full-size vector: [`docs/spear-infographic.svg`](docs/spear-infographic.svg). Verbatim CI numbers from runs [`51874415433`](https://github.com/bahira/superspear/actions/runs/51874415433) (EPYC 9V45), [`51879476409`](https://github.com/bahira/superspear/actions/runs/51879476409) (Xeon 8573C), and [`51883642478`](https://github.com/bahira/superspear/actions/runs/51883642478) (`7/7` jobs green). Honest limits: `-ffast-math` + `libmvec` AVX2 at `128 MiB` narrows C99 gains to `1.13x–1.63x` (RAM bandwidth); GPU emitters are static-only (`gpu_runtime=unverified`).

## Architecture

```mermaid
flowchart LR
    GP["src/lib/spear/<br/>Seeded GP · RPN VM / Fused JIT · Fast NSGA-II"] --> LED["ledger/<br/>143 Audited JSON Kernels"]
    LED --> PKG["spear-kernels 1.12.0 & emit_fast<br/>WASM32 SIMD128 · AVX2/NEON C99 · CUDA/Triton/WGSL · PyTorch"]
    LED --> RS["spear-rs/<br/>Multi-Thread Evolve · VM & Cost Parity"]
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

Exposes eighteen tools: `discover` (supports `profile: "memory_bound"` Roofline + column pruning, `backend: "auto" | "ts" | "rust"` multi-thread `spear-rs` evolution, and `verifySpeed` C99 wall-clock reranking), `speed_audit` (one-call speed audit of any kernel: full cost profile across 8 deployment domains, nearest champions + fast slots, one bottleneck verdict and ordered recommendations), `discover_codec` (packed 4/8-bit algebraic dequantizer & closed-loop DPCM predictor), `fuse_kernels` (multi-output CSE DAG single-pass C99 fusion), `discover_policy` (multi-budget eviction/routing policy), `discover_bf16` (exhaustive BF16 verification + C99 RNE kernel), `discover_index` (learned CDF index with exact error window), `discover_bound` (interval-arithmetic certified B&B envelope), `discover_grad` (Sobolev H¹ forward+backward CSE fusion), `discover_control` (closed-loop adaptive control & speculative draft law), `discover_ode` (RK4 ODE rollout & conserved invariant), `emit_fast` (interval-proven rail elision for C99 AVX2/NEON, 0-import WASM32 SIMD128 `f32x4`, CUDA incl. `cuda_gb10`/`cuda_bf16`/`cuda_fused`/`cuda_dequant4`, Triton incl. `triton_gb10`, and WGSL; GPU runtime execution tagged `unverified`), `list_kernels`, `get_kernel`, `evaluate_kernel`, `run_benchmark`, `run_benchmark_status`, `run_benchmark_cancel`. The bundled server runs with plain Node: `{ "command": "node", "args": ["<repo>/packages/spear-mcp/dist/server.mjs"] }`. The npm name `spear-mcp` currently resolves to a `0.0.0-stage` placeholder on the maintainer account; the `1.12.1` publish is staged and awaits approval on npmjs.com - once approved, `{ "command": "npx", "args": ["-y", "spear-mcp"] }` is the whole config. Postgres is **only** needed by the local web dashboard; everything here runs without it.

## Dashboard

Every number comes from [`ledger/`](ledger) and is summarised in [`RESEARCH-REFERENCE.md`](RESEARCH-REFERENCE.md); package version matches [`packages/spear-kernels/package.json`](packages/spear-kernels/package.json).

| Metric | Value |
| :--- | :--- |
| Benchmark tasks registered | **143** |
| Audited kernels in the ledger (`ledger/`) | **143** (all published in `spear-kernels` 1.12.0) |
| Solved to MSE < 1e-30 | **68** |
| Solved at exactly zero MSE | **46** |
| Solved to MSE ≤ 1e-12 / ≤ 1e-8 | **84** / **88** |
| Validated fast slots | **79** |
| Kernels faster than their exact reference (ALU/SFU cost model) | **45** |
| Published package | `spear-kernels` 1.12.1, zero runtime dependencies |

## What Is Verified

| Claim | How It Is Checked |
| :--- | :--- |
| Kernel accuracy | Per-task ledger with seeded replay; 143 tasks registered, 143 audited as kernels |
| Cross-runtime parity | WASM↔JS, C99↔WASM, and JS/WASM/C/PyTorch operator parity in CI |
| C export is portable | MISRA-C export compiled with `gcc`, compared against WASM output |
| Rust runtime matches | `cargo test --release` VM and cost parity |
| Memory-bound axes (Roofline, codecs, CSE fusion, multi-budget policy) | `test-memory-bound.ts` & `bench-memory-bound.ts` in CI (`memory-bound-proof` job + artifact; ratios are reported as **bands per hardware and cache level**, never single points - latest local sweep: SE(3) CSE fusion ×41-×70, 4-bit dequant ×0.31-×1.15, column-drop ×1.20-×1.28; the same manifold spans more than 2x session to session) |
| Certified & dynamic discovery axes (BF16, learned index, interval bounds, H¹ grad, control, ODE/invariant) | `test-discovery-axes.ts` & `bench-discovery-axes.ts` in CI (`discovery-axes-proof` job + artifact) |
| Next-level performance stack (TS RPN/JIT, Rust multi-thread evolve, rail-elided C99 SIMD, 0-import WASM32 SIMD128, GPU static lint) | `test-perf-engine.ts --require-rust` & `bench-perf-next-level.ts` in CI (`perf-next-level-proof` job, run [`51874415433`](https://github.com/bahira/superspear/actions/runs/51874415433) / artifact `17883227160` on AMD EPYC 9V45; `40.06x` 4T Rust evolve, `6.62x–14.32x` IEEE / `1.13x–2.34x` `-ffast-math` C99, `3.91x` in-place / `2.99x` w/ copy WASM32 SIMD128; GPU runtime `unverified`) |
| Top 10 production use cases (drift guard, C99 `-std=c99 -Wall -Werror` + MCU `-Wpedantic`, 0-import WASM32 SIMD128 pack, JS JIT) | `test-usecases-top10.ts --require-rust` in CI (`usecases-top10-proof` job, run [`51879476409`](https://github.com/bahira/superspear/actions/runs/51879476409) on Xeon 8573C: `5.35x` Learned CDF Index `0` mismatches, `66.12%` B&B fast-reject `0` FN, `3.93x` in-place / `3.11x` w/ copy WASM32 SIMD128) |
| 24h Monetization Kit & 24-Kernel WASM Pro Pack | `scripts/test-monetization-kit.ts` in CI (run [`51883642478`](https://github.com/bahira/superspear/actions/runs/51883642478), `7/7` jobs green: 24-kernel `docs/spear-wasm-pro-pack.js`, `packages/spear-wasm-pro/`, `spear-sprint.ts`, `spear-calibrate.ts`, `src/mcp/http-server.ts` + `Dockerfile.mcp`) |
| DGX Spark (`GB10 sm_121`) CUDA/Triton codegen & harness | `scripts/test-cuda-gb10-codegen.ts` in CI (run [`51893377231`](https://github.com/bahira/superspear/actions/runs/51893377231), `7/7` jobs green): `GB10_SPARK_PROFILE`, `float4`/`bf16x2` RNE/fused/4-bit CUDA, Triton CSE/`@triton.autotune`, `cuda/dgx_spark_bench.sh` (`<= 256 MiB` guard), `scripts/eval-gb10-receipt.py` (**`gpu_runtime=unverified`**) |
| Results are reproducible | Documented seeds and replay instructions |

Division is protected on every backend: denominators are floored at `±1e-4` (sign-preserving) and results clamped to `±1e4`. Discovered formulas rely on those rails; do not swap in a bare `/`.

## Next-Level Performance Stack

![SPEAR Next-Level Performance Pipeline and CI-verified speedups](docs/perf-architecture.svg)

End-to-end speed upgrades across search, evaluation, and code generation:

- **3-tier TS evaluator ([`fast-eval.ts`](src/lib/spear/fast-eval.ts)):** zero-alloc `evalTreeInto` single-shot GP scratch path, flat RPN bytecode VM, and lazy CSP-safe fused-loop JS JIT (`143/143` champion parity, `maxDiff=0`), plus typed-array NSGA-II and hardened `noinline` C99 wall-clock reranker (`workingSetBytes`, `safePdivKeys` + `safeSqrtKeys`).
- **Multi-thread Rust search ([`spear-rs/src/evolve.rs`](spear-rs/src/evolve.rs) + [`rust-bridge.ts`](src/lib/spear/rust-bridge.ts)):** zero-new-crate `std::thread::scope` evolution with `simplify` + `canonical_key` Pareto front deduplication.
- **Rail-elided SIMD & 0-import WASM ([`fast-codegen.ts`](src/lib/spear/fast-codegen.ts), [`wasm-simd.ts`](src/lib/spear/wasm-simd.ts)):** interval-proven rail elision (`analyzeSafeRails`), CSE+FMA AVX2/NEON C99 with `!defined(__FAST_MATH__)` fallthrough (letting GCC emit `vrsqrtps`), 0-import WASM32 SIMD128 `f32x4` vs in-WASM `scalarOnly` `f32`, and static CUDA/Triton/WGSL emitters (`gpu_runtime=unverified`).

Apples-to-apples CI results — run [`51874415433`](https://github.com/bahira/superspear/actions/runs/51874415433), artifact `17883227160` (`AMD EPYC 9V45 96-Core Processor`, 4 vCPU, L1d `96 KiB`, L2 `2 MiB`, L3 `32 MiB`):

| Layer / Benchmark | Baseline | Optimized | Speedup |
| :--- | :--- | :--- | :--- |
| **TS single-shot GP** (`2400` trees, `rows=400`, `diff=0`) | `22.9 ms` (tree) | `9.7 ms` (`evalNodeFast`) | **`2.36x`** |
| **TS batch** `aces_fit` (`N=4096, 300 reps`) | `59.3 ms` | `9.9 ms` RPN / `3.1 ms` JIT | **`6.01x`** / **`19.08x`** |
| **TS batch** `uncharted2_tonemap` (`N=4096, 300 reps`) | `115.0 ms` | `11.3 ms` RPN / `3.5 ms` JIT | **`10.21x`** / **`33.27x`** |
| **TS batch** `gelu` / `rope_rot` (`N=4096, 300 reps`) | `76.6 ms` / `82.5 ms` | RPN / fused JIT | **`5.57x` / `6.39x`** · **`4.94x` / `5.57x`** |
| **Evolution** (`rows=400, pop=120, gens=60`, 3-run TS avg) | `344.1 ms` TS legacy (`248.1 ms` TS fast) | `18.3 ms` 1T (`unique=7/7`) / `8.6 ms` 4T (`inner 3.5 ms`, `r²=0.99815`, `unique=4/4`) | **`18.79x`** (1T) / **`40.06x`** vs legacy · **`28.89x`** vs fast (4T) |
| **WASM32 0-import** (`N=65539, 300 reps`, `diffScal=0`, `maxErr64=5.99e-7`) | `39.9 ms` (`scalarOnly` `f32`, `148 B`, `2.028 ns/el`) | `10.2 ms` in-place (`0.519 ns/el`) / `13.3 ms` w/ JS copy (`0.678 ns/el`), `307 B` | **`3.91x`** in-place / **`2.99x`** w/ copy |

C99 separate-TU `noinline` (`restrict`, `rails=2/2`, shared `expf`, fair `bf16_libm` with RNE BF16↔F32):

| Flags / Working Set (f32 R+W) | `f32` | `bf16` | `fwd+bwd` |
| :--- | :--- | :--- | :--- |
| **IEEE `-O3 -march=native`** · `L1 16K (0.1 MiB)` | `1.754 → 0.247 ns` (**`7.11x`**) | `2.479 → 0.183 ns` (**`13.54x`**) | `2.046 → 0.271 ns` (**`7.54x`**) |
| **IEEE** · `L3 1M (8.0 MiB)` | `1.644 → 0.243 ns` (**`6.75x`**) | `2.597 → 0.181 ns` (**`14.32x`**) | `1.915 → 0.265 ns` (**`7.21x`**) |
| **IEEE** · `LRG 16M (128.0 MiB)` | `1.641 → 0.248 ns` (**`6.62x`**) | `2.565 → 0.183 ns` (**`13.99x`**) | `2.153 → 0.298 ns` (**`7.23x`**) |
| **`-ffast-math -O3 -march=native`** (`libmvec` AVX2) · `L1 16K` | `0.289 → 0.123 ns` (**`2.34x`**) | `0.372 → 0.276 ns` (**`1.35x`**) | `0.317 → 0.219 ns` (**`1.45x`**) |
| **`-ffast-math`** · `L3 1M` | `0.268 → 0.120 ns` (**`2.24x`**) | `0.369 → 0.270 ns` (**`1.36x`**) | `0.290 → 0.214 ns` (**`1.36x`**) |
| **`-ffast-math`** · `LRG 16M (128.0 MiB)` | `0.289 → 0.177 ns` (**`1.63x`**) | `0.364 → 0.268 ns` (**`1.36x`**) | `0.330 → 0.291 ns` (**`1.13x`**) |

Reproduce locally:

```sh
npx tsx scripts/test-perf-engine.ts --require-rust
npx tsx scripts/bench-perf-next-level.ts
```

## Top 10 Production Use Cases

![SPEAR Top 10 Validated Production Use Cases](docs/top10-usecases.svg)

All 10 validated use cases are implemented in [`src/lib/spear/usecases.ts`](src/lib/spear/usecases.ts) and deterministically materialized by [`scripts/gen-usecases.ts`](scripts/gen-usecases.ts) into header-only C99 ([`include/spear_usecases.h`](include/spear_usecases.h)) and a 0-import browser/Node WASM32 SIMD128 ES module ([`docs/spear-wasm-simd-pack.js`](docs/spear-wasm-simd-pack.js)):

| # | Use Case | Deliverable | Key CI-Verified Gain |
| :--- | :--- | :--- | :--- |
| 1 | JIT Autotuner & `@spear_fast` (`xeno-lang`) | [`src/lib/spear/usecases.ts`](src/lib/spear/usecases.ts) (`autotuneKernel`, `emitXlFastSnippet`) | **`40.06x`** 4T Rust evolve (`8.6 ms` wall) |
| 2 | Deterministic BF16 / FP32 CPU inference | [`include/usecases/spear_fast_kernels.h`](include/usecases/spear_fast_kernels.h) | **`6.62x–14.32x`** IEEE (`1.36x–1.63x` `-ffast-math` 128 MiB) |
| 3 | 0-import WASM32 SIMD128 browser pack | [`docs/spear-wasm-simd-pack.js`](docs/spear-wasm-simd-pack.js) (5 kernels, `0` imports) + Pro [`docs/spear-wasm-pro-pack.js`](docs/spear-wasm-pro-pack.js) (24 kernels) | **`3.91x–3.93x`** in-place / **`2.99x–3.11x`** w/ copy (`EPYC 9V45` / `Xeon 8573C`) |
| 4 | Learned CDF index (exact window) | [`include/usecases/spear_learned_index.h`](include/usecases/spear_learned_index.h) | **`2.47x`** (`EPYC 9V45`) / **`5.35x`** (`Xeon 8573C`) on 4M DRAM keys, **`0`** mismatches |
| 5 | SE(3) CSE mono-pass fusion (`Vaektor`/JEPA) | [`include/usecases/spear_se3_fused.h`](include/usecases/spear_se3_fused.h) | **`27.49x`**, `24B→16B` traffic, finite at `θ=0` |
| 6 | LUT-free 4-bit dequant & 8-bit DPCM codec | [`include/usecases/spear_codec_4bit.h`](include/usecases/spear_codec_4bit.h) | **`8x`** RAM vs FP32, **`+5.25 dB`** SQNR vs uniform |
| 7 | Sobolev H¹ forward+backward CSE fusion | [`include/usecases/spear_autograd_h1.h`](include/usecases/spear_autograd_h1.h) | **`7.21x–10.14x`** IEEE, `r²=0.9989 / 0.9968` |
| 8 | Certified B&B fast-reject filter | [`include/usecases/spear_certified_filter.h`](include/usecases/spear_certified_filter.h) | **`46.9%–66.12%`** pruned (`EPYC` / `Xeon`), **`0`** false negatives |
| 9 | Adaptive draft law & 2-col KV eviction | [`include/usecases/spear_kv_draft_policy.h`](include/usecases/spear_kv_draft_policy.h) | **`+9.14%`** draft t/s, `noise_col` dropped |
| 10 | `O(1)` MCU firmware & real-time JS JIT | [`include/usecases/spear_mcu_solvers.h`](include/usecases/spear_mcu_solvers.h) + `createRealtimeJitKernel()` | **`-Wpedantic`** WCET-safe · **`19–33x`** JS JIT |

Regenerate and verify:

```sh
npx tsx scripts/gen-usecases.ts --check
npx tsx scripts/test-usecases-top10.ts --require-rust
```

## Commercial Services & 24h Packs

MIT code stays free forever (see [`LICENSE`](LICENSE)); ready-to-order packages and bespoke engineering live in [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) and [`docs/LAUNCH-KIT-24H.md`](docs/LAUNCH-KIT-24H.md):

| Offer | Price | Deliverable / Tooling |
| :--- | :--- | :--- |
| **24h Custom Kernel Sprint** (C99 / BF16 / MCU) | **`€490`** | [`scripts/spear-sprint.ts`](scripts/spear-sprint.ts) → `-std=c99 -Wall -Werror` (`-Wpedantic` w/ `--mcu`), parity report, before/after bench |
| **Pro 24-Kernel 0-Import WASM32 SIMD128 Pack** | **`€39`** | [`docs/spear-wasm-pro-pack.js`](docs/spear-wasm-pro-pack.js) + [`packages/spear-wasm-pro/`](packages/spear-wasm-pro) (`AudioWorkletProcessor`, TS defs) |
| **Dataset Calibration** (`index` / `codec` / `filter`) | **`€300+`** | [`scripts/spear-calibrate.ts`](scripts/spear-calibrate.ts) → calibrated header + `0`-mismatch / `0`-FN report |
| **Hosted / Self-Hosted HTTP MCP Server** | **`€19/mo`** | [`src/mcp/http-server.ts`](src/mcp/http-server.ts) + [`Dockerfile.mcp`](Dockerfile.mcp) (Bearer keys, quotas, AST-sandboxed) |

Order / inquiries: **[ko-fi.com/bahira](https://ko-fi.com/bahira)** · `romain@levier-ia.fr`.

## Repository Layout

| Path | What Lives There |
| :--- | :--- |
| [`src/lib/spear/`](src/lib/spear) | Engine: GP search, cost model, `fast-eval` (RPN VM/JIT, NSGA-II, C99 reranker), `fast-codegen` (rail elision, AVX2/NEON/CUDA/Triton/WGSL), `wasm-simd`, `rust-bridge`, AST → WASM / MISRA-C / PyTorch |
| [`ledger/`](ledger) | One JSON per audited kernel: AST, metric, cost, speed, provenance |
| [`packages/spear-kernels/`](packages/spear-kernels) | Published npm package, generated from the ledger |
| [`packages/spear-wasm-pro/`](packages/spear-wasm-pro) | 24-kernel 0-import WASM32 SIMD128 Pro pack, `AudioWorkletProcessor`, TS defs |
| [`include/usecases/`](include/usecases) | 9 standalone C99 headers + umbrella `include/spear_usecases.h` (Top 10 use cases) |
| [`spear-rs/`](spear-rs) | Rust runtime: multi-thread `evolve`, executes, emits, and benchmarks ledger formulas |
| [`c99/`](c99) | Standalone C99 translation units exported from the ledger |
| [`validation/`](validation) | Python checks on real model internals (KV-cache policies, GELU swap) |
| [`integrations/`](integrations) | 3DSPEAR shader kit, PySR comparison harness, quantum baselines |
| [`scripts/`](scripts) | Discovery, audits, exports, perf benchmarks, and package generation |
| [`docs/`](docs), [`paper/`](paper) | Site pages, reference docs, and paper source |

## Standard SR Head-to-Head: SPEAR vs PySR (`#62`)

14 canonical tasks (Nguyen-1/5/7/9, Vladislavleva-1/2/6/7, Korns-1/4, Feynman I.8.14, I.27.6, I.29.16, II.11.28) × 5 seeds, budgets `500–16000` evals, success = held-out test `NMSE <= 1e-3` ([report](REPORTS/standard-sr-head-to-head.md) · [protocol](integrations/pysr-comparison/standard/README.md)):

- **Final tier (`16000` evals) success rate:** SPEAR strictly higher on **5** tasks (`korns_4` `1.00 vs 0.40`, `nguyen_5` `1.00 vs 0.20`, `nguyen_9` `0.80 vs 0.40`, `vlad_6` `1.00 vs 0.40`, `feynman_II_11_28` `1.00 vs 0.80`); PySR higher on **1** (`nguyen_1` `1.00 vs 0.60`); ties on **8** (`korns_1` and `nguyen_7` at `1.00`; 6 tasks at `0.00` for both).
- **Caveats:** PySR `max_evals` includes constant-optimization evals (`should_optimize_constants=True`), whereas SPEAR uses Keijzer affine scaling on train (`pdiv` protected vs PySR unprotected `/`). Wall-clock includes Julia JIT per run (`2–10 s/run` SPEAR vs `1–4 s/run` PySR).

## Honest Limits

- Accuracy is measured on the benchmark domains in the ledger. Extrapolation outside them is not guaranteed.
- Fast approximations trade accuracy for speed; the `meta` block states the trade.
- Operation-count estimates, wall-clock timings, and comparisons against iterative algorithms are separate measurements and should be read separately.
- Under `-ffast-math` with `libmvec` AVX2 (`_ZGVdN8v_expf`), large streaming sweeps (`128.0 MiB` R+W) narrow to `1.13x–1.63x` on AMD EPYC 9V45 due to memory bandwidth; the large C99 speedups (`6.62x–14.32x`) apply under strict IEEE builds where scalar `libm` dominates.
- CUDA (`416 B`), Triton (`512 B`, `py_compile_ok`), and WGSL (`426 B`) emitters are static-verified only; GPU runtime execution is tagged `unverified`.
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
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `79` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`MIT`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`MIT`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |

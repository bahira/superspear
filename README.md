# SPEAR Lab

**Symbolic Pareto Evolutionary Algorithm for Research**

[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20Research-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

SPEAR is an open-source symbolic regression engine that searches for interpretable mathematical expressions and exports numerical kernels to WebAssembly, C99 and Python/PyTorch. Its research workflow emphasizes reproducible seeds, numerical accuracy and explicit performance trade-offs.

[Project website](https://bahira.github.io/superspear/) · [npm package](https://www.npmjs.com/package/spear-kernels) · [Full research reference](RESEARCH-REFERENCE.md)

## What it does

- Evolves mathematical expressions using seeded genetic programming and Pareto optimization.
- Tracks accuracy and computational cost in a versioned per-task ledger.
- Exports kernels with cross-runtime numerical checks.
- Provides a Rust implementation and an MCP interface for agent integration.
- Pairs with the [XENO engine](https://github.com/bahira/xeno-2765) for bit-exact BF16 lossless weight compression. The [Qwen4-35B-A3B-XENO](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO) release is live on Hugging Face: 113.65 GB → 75.38 GB (66.32% storage, 72.47–72.54% live RAM), sha256/memcmp verified per tensor.

## Quick start

Two minutes, no infra, no database:

```sh
npm install spear-kernels
```

```js
import { kernels, kernelIds } from "spear-kernels";

kernelIds.length; // 92 published kernels
kernels.silu.precise.eval(2); // 1.7615941559557646
kernels.sigmoid.fast?.eval(3); // 0.9249918871181166 (fast slot, if any)
kernels.gaussian_cdf.meta.speedupVsExact; // 1.4782608695652173
```

Every kernel has `precise.{js,eval,c,py,wasmBase64}` (plus an optional `fast`
variant) and `meta`. The WASM backend needs an `env` object with the math
imports; a full runnable example is in the
[package README](packages/spear-kernels/README.md#webassembly-backend).

Want SPEAR inside your agent (Claude, Cursor, Windsurf)? Add this MCP server:

```json
{
 "mcpServers": {
 "spear-kernels": {
 "command": "npx",
 "args": ["tsx", "C:/path/to/superspear/src/mcp/server.ts"]
 }
 }
}
```

(clone the repo and `npm ci` first; see the [MCP setup](RESEARCH-REFERENCE.md#-mcp-server--use-spear-from-claude-cursor--any-llm-agent).)

For source development, dashboard setup and detailed validation commands, see the [full research reference](RESEARCH-REFERENCE.md#getting-started).

## Continuous integration

Every push and pull request runs `.github/workflows/ci.yml` on ubuntu-latest, in three jobs:

- **verify**: typecheck, then the engine audits and parity checks (simplify rules, WASM↔JS parity on every ledger champion, `toPython` export, npm package up to date + smoke test, scaffold audit, heritage loop, ledger I/O idempotency, champion audit, dataset determinism, constant snapping, KV-cache claim, float32 degradation disclosure, site data freshness, reference laws, MISRA-C export + gcc build + C↔WASM parity, C99 exporter, fast-slot and wall-clock benches, measured-speed block format).
- **spear-rs**: `cargo test --release` (VM parity, cost parity, emitted f64/f32 compiled by rustc) and the independent cost audit.
- **operators**: JS/WASM/C/PyTorch operator parity (`scripts/test-operators.ts`).

## Architecture

```mermaid
flowchart LR
 A[Target data or formula] --> B[Seeded symbolic search]
 B --> C[Pareto selection]
 C --> D[Versioned kernel ledger]
 D --> E[WASM / C / Python exports]
 D --> F[Rust runtime]
 E --> G[Numerical and performance audits]
 F --> G
```

## Research evidence

| Area | Evidence |
| --- | --- |
| Symbolic discovery | [Research campaigns and Hall of Fame](RESEARCH-REFERENCE.md#-hall-of-fame) |
| Kernel validation | [C export and parity methodology](RESEARCH-REFERENCE.md#the-misra-c-export-pipeline) |
| Reproducibility | [Seeded replay instructions](RESEARCH-REFERENCE.md#reproducibility) |
| Native performance | [Rust benchmarks](spear-rs/BENCH.md) |
| Agent integration | [MCP setup](RESEARCH-REFERENCE.md#-mcp-server--use-spear-from-claude-cursor--any-llm-agent) |

The registry holds 111 tasks (domains: diffusion, RL, MoE, quantization, serving, text, stats, DSP, robotics, geospatial, crypto, biology, chemistry, astronomy, weather, energy, music, UI, economics, games). The ledger has audited 92 of them as kernels: 61 solved to MSE < 1e-30 (44 at exactly zero), 75 ≤ 1e-12 and 78 ≤ 1e-8, with 56 validated fast slots. These are benchmark-specific results, not guarantees of generalization. Operation-count estimates, measured wall-clock timings and comparisons against iterative algorithms must be interpreted separately.

## Limitations

- Accuracy is evaluated on specified benchmark domains; extrapolation is not guaranteed.
- Fast approximations trade accuracy for computational cost.
- Speedups depend on the baseline, hardware, implementation and workload.
- Export lint and sampled parity checks do not constitute formal safety certification.

See the [complete methodology and limitations](RESEARCH-REFERENCE.md#honesty-notes) before using kernels in production or safety-critical systems.

## Project layout

| Path | Purpose |
| --- | --- |
| `ledger/` | Versioned kernel records |
| `src/lib/spear/` | Search engine, task definitions and code generation |
| `src/mcp/` | MCP stdio server |
| `scripts/` | Research, export and validation scripts |
| `spear-rs/` | Rust runtime, emitter and benchmarks |
| `docs/` | Project website |

## Enterprise Support & Custom Kernel Engineering

Need custom symbolic approximations, MISRA-C compliant exports, or high-throughput SIMD/WASM/Rust kernel engineering tailored to your latency and precision budget?

- **Custom Kernel Discovery & Tuning:** Domain-specific polynomial/rational approximations calibrated for ARM Cortex-M/A, x86-64 (AVX2/AVX-512), RISC-V, or WebAssembly.
- **Cross-Runtime Parity & Audit Suites:** Deterministic, zero-heap-allocation C99 / MISRA-C exports backed by bounded-ULP verification suites.
- **Inference & Compression Consulting:** End-to-end latency optimization and lossless BF16 weight compression integration ([XENO](https://github.com/bahira/xeno-2765)).

**Inquiries & Consulting:** Reach out via [GitHub Issues](https://github.com/bahira/superspear/issues) or support ongoing open-source research on [Ko-fi](https://ko-fi.com/bahira).

## License

[MIT](LICENSE). See the [research reference](RESEARCH-REFERENCE.md) for provenance and funding information.

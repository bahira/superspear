# Changelog

All notable changes to the SPEAR engine, the ledger and the site. Generated
from the real git history (`git log`), not from intent. The npm package
`spear-kernels` is at `packages/spear-kernels`; its version is the one in
`package.json`.

The research-side numbers (tasks, exact solves, fast slots) live in
[RESEARCH-REFERENCE.md](RESEARCH-REFERENCE.md#headline-numbers) and are audited
in CI; this file only lists what changed.

## Unreleased (since `spear-kernels-v1.12.0`; `package.json` is at 1.12.0)

- fix(`ledger`, `mcp`, `parity`): exposed `cuda_fused` and `cuda_dequant4` (plus optional `formulas` array) in MCP `emit_fast` (`src/mcp/server.ts`, `src/mcp/http-server.ts`, bundled `packages/spear-mcp/dist/server.mjs`, `gpu_runtime=unverified`); upgraded `scripts/probe-c-parity.ts` to independent per-variable `sampleGrid` probing with `budgetFor`/`parityError` and non-zero exit on divergence (closing `#71`); culled 12 verified-useless/slower `bound=false` fast slots (`fresnel_schlick`, `smootherstep`, `elliptic_k`, `fog_exp2`, `airmass`, `bias_slope`, `lorentz`, `arrhenius_lnk`, `rope_rot`, `pendulum_hybrid`, `bs_d1_sigma`, `biquad_lp_b0`) after multi-run `bench-fast-slots.ts` measurement (`91 → 79` fast slots, `88 → 76` strictly cheaper; `79/79` pass `--gate` locally).
- feat(`cuda`, `triton`, `mcp`, `ci`): added DGX Spark (`NVIDIA GB10 sm_121`) suite (`5956f33`, `CI 51893377231` `7/7` green; `gpu_runtime=unverified`) — `GB10_SPARK_PROFILE` (`bandwidthGBs: 273`), `vec4`/`__launch_bounds__`/`__ldg`/`fastMath` CUDA emitter, `toBf16x2CudaKernel` (`uint4` 8× BF16 RNE), `toFusedCudaKernel` (multi-output CSE), `toPackedDequantCuda` (register-only `uchar4`), Triton CSE/`@triton.autotune`/`bf16`, MCP `emit_fast` targets (`cuda_gb10`, `cuda_bf16`, `triton_gb10`), VRAM-guarded `cuda/spear_gb10_bench.cu` + `cuda/dgx_spark_bench.sh`, `scripts/eval-gb10-receipt.py`, and CI `scripts/test-cuda-gb10-codegen.ts`.
- perf(`search`, `discovery`, `kepler_solver`): merged PR #84 — `EvolveConfig.stopAtFitness` / `stallGenerations` objective-mode stopping + canonical-key GP fitness memoization (`src/lib/spear/engine.ts`); `discoverInvariant` `maxDepth` option (`src/lib/spear/calculus-dynamics.ts`); closed-form Danby+Halley fast slot for `kepler_solver` (`5025 → 816`, `×2.37` wall-clock, `90 → 91` fast slots / `87 → 88` strictly cheaper); opt-in `bench-fast-slots --gate`; rate-based `test-heritage` invariant.
- docs(`readme`, `pages`): published official vector master infographic (`docs/spear-infographic.svg`), added GitHub Pages `#infographic` section with honest limits, harmonized EPYC 9V45 (`51874415433`) / Xeon 8573C (`51879476409`) / `51883642478` CI numbers across `README.md` and `docs/index.html`, and indexed the SVG in `docs/llms.txt`.
- feat(`monetization`, `wasm`, `mcp`, `docs`, `ci`): shipped 24h monetization kit — 24-kernel 0-import WASM32 SIMD128 Pro pack (`src/lib/spear/monetization.ts`, `scripts/gen-wasm-pro-pack.ts` w/ `--check`/`--zip`, `docs/spear-wasm-pro-pack.js`, `packages/spear-wasm-pro/{index.d.ts,audioworklet-processor.js,README.md}`), 24h custom kernel sprint & MCU conversion CLI (`scripts/spear-sprint.ts`), dataset calibration CLI (`scripts/spear-calibrate.ts` for `index`/`codec`/`filter`), self-hostable Node 22 HTTP JSON-RPC 2.0 MCP server with Bearer auth & quotas (`src/mcp/http-server.ts`, `Dockerfile.mcp`), `LICENSE-COMMERCIAL.md`, `docs/LAUNCH-KIT-24H.md`, GitHub Pages `#services` + 24-kernel live bench, and `scripts/test-monetization-kit.ts` wired into CI `verify`.
- feat(`usecases`, `wasm`, `docs`, `ci`): implemented all 10 validated production use cases in `src/lib/spear/usecases.ts` with deterministic generator `scripts/gen-usecases.ts` (`--check`), header-only C99 suite (`include/usecases/*.h`, umbrella `include/spear_usecases.h`, `-std=c99 -Wall -Werror` + MCU `-Wpedantic`), 0-import 5-kernel browser/Node WASM32 SIMD128 pack (`docs/spear-wasm-simd-pack.js`), interactive live benchmark on GitHub Pages (`#usecases`), exact-numbers vector SVGs (`docs/perf-architecture.svg`, `docs/top10-usecases.svg`, refreshed `docs/readme-hero.svg`), end-to-end harness `scripts/test-usecases-top10.ts`, and parallel CI job `usecases-top10-proof`.
- perf(`engine`, `codegen`, `rust`, `mcp`, `ci`): next-level end-to-end performance stack — zero-alloc direct AST `evalTreeInto` (fixing single-shot GP scratch reuse), flat RPN bytecode VM + lazy CSP-safe fused-loop JS JIT tier (`maxDiff = 0` on all 143 champions), typed-array NSGA-II, throughput/critical-path hardware cost model, and hardened `noinline` C99 wall-clock reranker (`src/lib/spear/fast-eval.ts`); interval-proven rail elision (`analyzeSafeRails`) wired into `toBf16C`, `toFusedStreamC`, `discoverForwardBackward`, CSE+FMA+hoisted-constant AVX2/NEON C99 (`toFastC99Stream`, falling through under `-ffast-math` for `vrsqrtps`), 0-import WASM32 SIMD128 `f32x4` with `scalarOnly` batch baseline (`src/lib/spear/wasm-simd.ts`), and unified CUDA/Triton/WGSL emitters (`src/lib/spear/fast-codegen.ts`, GPU runtime tagged `unverified`); zero-new-crate multi-thread `std::thread::scope` Rust `spear-rs evolve` with `simplify` + `canonical_key` Pareto deduplication (`spear-rs/src/evolve.rs`) + TS hybrid bridge (`src/lib/spear/rust-bridge.ts`); MCP `discover` `backend` / `verifySpeed` options and 15th tool `emit_fast` (re-bundled `packages/spear-mcp/dist/server.mjs`); apples-to-apples `scripts/test-perf-engine.ts`, multi-regime `scripts/bench-perf-next-level.ts`, and parallel CI `perf-next-level-proof` job + artifact.
- feat(`discovery`, `mcp`): added `src/lib/spear/certified-discovery.ts` (exhaustive BF16 kernel discovery `discoverBf16` + exact-RNE C99 `toBf16C`, learned index `discoverLearnedIndex` + exact-window C99 `toLearnedIndexC`, outward-rounded interval-arithmetic Branch-and-Bound envelopes `evalInterval`/`discoverCertifiedBound`) and `src/lib/spear/calculus-dynamics.ts` (exact 23-op symbolic differentiation `differentiateNode` + Sobolev H¹ forward/backward CSE fusion `discoverForwardBackward`, closed-loop multi-regime adaptive control `discoverControlLaw`, RK4 ODE rollout discovery `discoverOde`/`toRk4OdeC`, and conserved invariant discovery `discoverInvariant`). Wired 6 new MCP tools (`discover_bf16`, `discover_index`, `discover_bound`, `discover_grad`, `discover_control`, `discover_ode` — 14 total, re-bundled `packages/spear-mcp/dist/server.mjs`), added `scripts/test-discovery-axes.ts`, `scripts/bench-discovery-axes.ts`, and CI `discovery-axes-proof` job + artifact.
- feat(`memory`, `mcp`): added `src/lib/spear/memory.ts` with Roofline cost model + column/LUT elimination (`estimateRooflineCost`, `discoverMemoryAware`), packed 4/8-bit algebraic Lloyd-Max dequantizer (`discoverDequantizer`, `toPackedDequantC`), closed-loop DPCM residual predictor (`discoverPredictor`, `toResidualCodecC`), multi-output CSE DAG streaming C99 fusion (`extractCseDag`, `toFusedStreamC`), and multi-budget memory policy discovery (`discoverMemoryPolicy`). Exposed `profile: "memory_bound"` on MCP `discover` and added MCP tools `discover_codec`, `fuse_kernels`, `discover_policy` (re-bundled `packages/spear-mcp/dist/server.mjs`), `--memory` flag on `scripts/discover.ts`, `scripts/test-memory-bound.ts` (wired into CI), and `scripts/bench-memory-bound.ts`.
- fix(`parseFormula`, `discover`): fixed `abs(...)` parsing, all-whitespace skipping, `prev = "#"` after `)`/`²`/`³`, broken `(-E)` early-return negation on compound expressions like `(-x + 1)`, EOF guard, and `^` precedence above `*`/`/` in `src/lib/spear/engine.ts`; switched MCP `discover` (`src/mcp/server.ts` + regenerated `packages/spear-mcp/dist/server.mjs`) and `scripts/discover.ts` to Keijzer affine scaling + variance-normalized `NMSE + 0.05 * nLinf` fitness with post-evolution materialization and `refineConstants` (preventing constant collapse on low-amplitude targets). Added `scripts/test-parse-and-discover.ts` to CI.
- benchmark: three one-sided (certified-envelope) tasks - `exp_win_hi`,
  `sqrt_lo`, `log_win` - built by the new `buildCertifiedTask` factory. The
  metric prices any crossing above every feasible formula, then ranks by
  worst-case slack. Registry: 114 tasks; `spear-rs/data/laws.json` regenerated.
- site: hide the fantasy entry points, optimise the fantasy film, add the
  `bubbles` page.
- ledger: promote `kv_bytes_token` (MSE 0, L5, cost 4) and `arrhenius_lnk`
  (4.73e-30, L5, fast L2 at cost 6) from their exact ASTs.
- site: fresh-finds showcase on the landing page; Pulse dashboard with
  rotation, mobile layout, filters, search, shortcuts and sparklines.
- site: the Pulse dashboard follows every action on the repos, not just own
  pushes.
- docs: quickstart, CI overview, package API, MCP config; root scratch files
  moved to `scripts/`, `ledger/` and `img2threejs/`.

## v1.10.3

- Rust runtime: champion emitter (scalar + fused slice), bench across all
  tasks, independent cost audit.
- Operators: numbered op-by-op unit tests with JS/WASM/C/PyTorch parity.
- Fast slots: farm + Padé/Taylor substitution; shaped-node metric fix.
- `toPython`: protected-division fix (was emitting an invalid C ternary).

## v1.0.0

- First public release: the SPEAR engine, 22 operators with a full cost
  model, the hall-of-fame ledger, WASM/C99/Python exports, the MCP server and
  the site.

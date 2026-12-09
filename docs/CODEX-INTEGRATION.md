# SuperSpear — Codex integration plan

**Purpose:** turn the XENO / XPv4 / GROUNDED-SPEAR / VRAM ideas into testable compiler and search capabilities. This document is an engineering plan, not a claim that the external v4.0 measurements have been reproduced in this repository.

## Product direction

SuperSpear should discover a kernel together with its *execution contract*: domain, numerical class, error budget, target profile, resource budget, and evidence. A formula is not deployable merely because its training metric is low.

The target pipeline is:

`task → candidate AST → simplify → prove/check domain rails → Pareto rank → lower → compile → differential test → benchmark → signed manifest`

## Five high-value combinations

### 1. XPv4 bounds × SPEAR candidate screening

Add a conservative interval-bound layer for expression trees and input boxes. Propagate intervals with outward rounding; use the resulting lower/upper score bounds to reject candidates that cannot beat the incumbent. Unknown, singular, discontinuous, or non-finite cases must return **unknown / keep candidate**, never an unsafe prune.

- Initial scope: scalar AST evaluation over finite rectangular domains.
- Later: ball/L2 bounds for vector workloads and block indexes.
- Gate: zero false negatives against exhaustive evaluation on deterministic and adversarial corpora.
- Do not claim sublinear complexity where the bound is loose; report the opened fraction.

### 2. XENO exact arithmetic × deterministic evaluation

Introduce an optional exact lane for integer and fixed-point subproblems (Q-format operations, bounded accumulators, modular checks). Keep IEEE floating-point as a separate semantic mode. Never silently reinterpret arbitrary FP32 bit patterns as an order-preserving numeric encoding.

- Start with checked integer helpers and exhaustive edge-case tests.
- Add accumulator-width proofs before SIMD lowering.
- Gate: scalar reference == optimized result, including overflow boundaries and signed-zero / NaN policy where relevant.

### 3. GROUNDED-SPEAR × Pareto search

Expand the current error/size Pareto view into a deployment Pareto vector:
`(error, instruction-cost, latency, code-size, register-pressure, memory-traffic)`.
Keep feasibility constraints separate from objectives: domain validity, finite outputs, error ceiling, and target compatibility. Promote a Fast Slot only when measured latency improves beyond noise and its error contract passes.

This extends the existing NSGA-II and measured Fast Slot audit; it must not replace real measurements with an ALU-cost estimate.

### 4. VRAM invariants × target-aware lowering

Add backend profiles (scalar C99, AVX2, WebAssembly SIMD, GPU/Triton as future targets). A backend may choose a different implementation only if its declared numerical class is preserved:

- **Exact:** bitwise equality under an explicitly defined environment.
- **Bounded:** `max_abs_error <= epsilon` and optionally relative / ULP limits.
- **Approximate:** never promoted without a task-specific error budget and OOD tests.

Amdahl accounting must use measured end-to-end fractions. Report kernel-only and end-to-end speedups separately.

### 5. Freivalds-style checks × reproducible artifacts

For suitable integer matrix kernels, add randomized modular spot checks as a fast independent verifier, with a stated probabilistic miss bound and an exact reference test suite. This is not a universal proof and does not replace differential tests.

Every export should carry a manifest with source ledger ID, AST hash, backend, compiler flags, target, numerical contract, test corpus hash, and benchmark metadata. Hashes establish artifact identity, not correctness by themselves.

## Compiler architecture

1. **Canonical IR:** stable AST serialization and content hash; explicit operator arity and semantic version.
2. **Analysis:** variable/domain analysis, interval propagation, singularity detection, operation counts, and target cost estimates.
3. **Optimization:** semantics-preserving simplification first; approximate rewrites live in a separate pass and must carry an error certificate.
4. **Lowering:** one shared semantic specification, multiple emitters (C99 first; AVX2/WASM SIMD later).
5. **Gatekeeper:** reject invalid domains, unbounded errors, code bloat, unsupported operations, and unverified speed claims.
6. **Evidence:** machine-readable audit output; no benchmark headline without raw samples, baseline, compiler, flags, and hardware.

## Immediate implementation sequence

- [x] Add a standalone C99 exporter that reuses the existing MISRA-C lowering.
- [ ] Make exporter output a CI-tested artifact (typecheck, lint, GCC compile).
- [ ] Add deterministic AST/domain test fixtures and a machine-readable validation manifest.
- [ ] Prototype conservative interval analysis for `add/sub/mul/pdiv/sqrt/log/exp`; unknown means no pruning.
- [ ] Add a deployment Pareto report that combines measured speed, numerical error, and code size.
- [ ] Only then prototype AVX2 lowering for a small algebraic subset and compare against scalar C99.

## Falsification rules

- A failed or unsupported proof is **unknown**, not success.
- A fast candidate that is slower than its champion is not a fast candidate.
- A benchmark without a reproducible baseline is descriptive, not a speedup claim.
- A numerical tolerance must be declared per task and target; never widen it globally to make CI green.
- External Codex v4.0 measurements remain *reported claims* until their source, harness, data, and target can be independently reproduced.

# SPEAR: Symbolic Pareto Evolutionary Algorithm for Research —
## Evolution-Discovered Kernels with Triple-Backend Parity Audits

*Working draft v1. Claims policy: ratios are either **cost-model** (deterministic, recomputable from `spear-hall-of-fame.json`) or **wall-clock** (single-session measurements on named hardware - read them as bands, never as stable points; the same workload has moved >2x between sessions, so every wall-clock figure is tagged and reproducible with the bench named next to it).*

---

## Abstract

We present SPEAR, a symbolic regression engine that discovers closed-form
mathematical laws from data via multi-objective genetic programming, then
compiles every discovery to three execution backends (JavaScript/WebAssembly,
strict MISRA-C:2012 C99, and PyTorch) under a machine-checked parity audit.
Across a 143-task benchmark registry (143 audited kernels in the ledger)
spanning neural-network activations,
shader primitives, special functions, physics laws and control policies,
SPEAR produced 46 exact solutions (machine-precision MSE), 45 kernels faster
than their exact references in an ALU/SFU cost model, and one documented
replacement of an iterative numerical solver - where no closed form exists -
at ×32.6 (damped pendulum vs Euler-Cromer; the only such record the ledger
still backs). We contribute a
taxonomy of four difficulty regimes for symbolic search, a scaffold-seeding
methodology validated on adversarial optimality tests, and an honest failure
case where an expert hand-fit (Narkowicz ACES) resists evolution at any
tested depth.

## 1. Introduction

Production software re-implements the same small mathematical kernels
millions of times per second: activation functions, interpolation curves,
color transfers, wave evaluators, normalization factors. When these kernels
rely on transcendental functions (`exp`, `erf`, `acos`), cost explodes on
transcendental-poor hardware. Hand-derived algebraic replacements exist for a
lucky few (fast inverse sqrt, Padé approximants); deriving new ones is slow
expert work. SPEAR automates this derivation *and* the verification burden
that normally blocks adoption: every discovered formula ships with
bit-faithful JS/WASM/C implementations proven equivalent to the evaluator.

## 2. Methods

### 2.1 Search
Multi-objective NSGA-II over expression trees; objectives are accuracy
(MSE on train split) and formula cost counted in ALU/SFU units
(`mul/add = 1`, `div = 4`, transcendental = 20). Milestones are calibrated
against the measured noise floor of each dataset rather than absolute
thresholds.

### 2.2 Verification pipeline
Every champion passes: (a) static MISRA-C:2012 lint, (b) gcc compilation and
execution, (c) numeric parity C↔WASM↔JS within 1e-4 relative by default (1e-3 for 9
documented kernels), enforced by a
protected-division codegen that reproduces the evaluator's denominator floor
(±1e-4) and output clamp (±1e4) bit-faithfully. A permanent CI job replays a
parity sweep across all ledger champions on every push.

### 2.3 Deployment shape
Each task stores two validated forms: the **precise** champion (lowest error)
and a **fast** variant (cheapest form passing level-2 validation), giving
deployers an explicit accuracy/latency operating point.

## 3. The four difficulty regimes

Empirically, tasks separate into regimes with distinct attack strategies:

| Regime | Definition | Example | Outcome |
|---|---|---|---|
| R1 — served law | exact form expressible with served primitives | RoPE rotation, EMA factor | exact recovery (L5) |
| R2 — classic approximant | a known human form exists | atan → Padé [3/2] | rediscovery at 500 iterations |
| R3 — unintuitive substitution | cheaper algebra exists, non-obvious | cosh → `√x²·cos(x²)`, blackbody rational | ×1.4–1.8 faster at L4–L5 |
| R4 — hidden human trick | optimal form relies on an insight | Huber `max(x²/2, |x|−½)`, smoothstep polynomial | passes only after scaffold seeding |

Case study (R3→R4 bridge): seeding the *shape* of Huber's max-trick without
its constants converted a stuck L2 candidate into an L5 solution (MSE
3.0e-7) within two subsequent 500-iteration runs. Counter-case: Narkowicz's
ACES hand-fit survived 8,000 iterations against a seeded rational scaffold —
expert hand-fits remain defensible.

## 4. Results

### 4.1 Exact solutions (44; selection)
RoPE rotation, gaussian kernel (e^(−x²/2) recovered exactly), atan unit
domain (Padé [3/2] rediscovered), EMA smoothing factor, sigmoid, Lorentz
factor, Lambert W₀, 2-link IK elbow (1.1e-13), symmetric 3×3 λmax (3.3e-11,
full Cardano trisection recovered through the atan identity).

### 4.2 Faster than the reference (selection)

Historical session figures - bands, not points; reproduce with the benches,
never quote alone: logsumexp2 ×2.47 measured (×8.57 modelled), GELU ×6.57
modelled, KdV soliton ×6.94 measured, inverted-pendulum hybrid ×3.76, IDM
car-following ×3.33, SiLU ×2.43. Wall-clock cross-checks on WASM confirm
direction and rough magnitude only (KdV ×1.96 on the clock). The current
ledger re-measures several of these near ×1.0 - a point claim is not a
result: the ledger holds today's cost-model ratios, the benches today's clock.

### 4.3 Iterative solver replacement

We report solver comparisons ONLY for tasks that genuinely have no closed form,
since that is the premise that makes the comparison meaningful. One record is
still backed by the ledger: damped pendulum vs Euler-Cromer (60 steps) at
×32.6. Earlier drafts also quoted 2-link IK vs Newton-DLS (×6.2) and symmetric
3×3 eigendecomposition vs Jacobi (×1.7); those records no longer carry a
`vsIterative` entry and are therefore withdrawn rather than repeated.

Earlier drafts of this work also priced tasks such as the Gaussian CDF against
1000-draw Monte-Carlo (×1840) and Kerr deflection against RK4 geodesic
integration (×185). We now consider those figures invalid and have withdrawn
them. Both tasks have a closed-form reference kernel that any real
implementation calls, so the solver is a strawman; measured against the actual
reference the Gaussian CDF champion is ×1.48, not ×1840. The comparisons were
also not like-for-like in accuracy: 1000-draw Monte-Carlo attains MSE ≈ 9e-5
while the champion reaches 1e-34, so the cost ratio spanned kernels differing
by ~29 orders of magnitude in error. Retained in the ledger as
`speed.vsSolverContext`, never as a speed claim.

### 4.4 Edge measurements

Single-session wall-clock measurements on a CPU-only machine (band, not point):
WASM-compiled discovered forms replace production activation kernels at ×2.12
(SiLU) and ×2.32 (GELU) per element; a full FFN block (d=2048, ffn=5632) runs
10.2% faster end-to-end despite naive per-element host↔wasm invocation. The
same figures appear in the limitations below - they are one measurement, and
the next session may move them by a factor of two.

## 5. Limitations

1. RESOLVED: KV-cache eviction validated on real distilgpt2 attention traces
   (72 layer-prompt samples): the discovered 5-unit policy retains 80.31% of
   future attention mass vs 80.20% for H2O and 80.07% for StreamingLLM
   (oracle upper bound: 90.85%). The margin is narrow but positive, achieved
   with 3 features and no attention-score sorting.
2. MEASURED — honest negative: swapping distilgpt2's fused GELU for the
   discovered form RAISES perplexity by 0.56 and LOWERS throughput by 9.2%
   on CPU. Native fused kernels beat multi-op algebraics inside frameworks;
   the cost-model gains transfer only where transcendentals are truly
   expensive (raw WASM: ×2.12 measured; MCUs). Frameworks are the wrong
   battlefield — this is a deployment-boundary result, not a search failure.
3. MEASURED — ONNX Runtime completes the three-backend deployment map:
   graph surgery replaced all six distilgpt2 Gelu nodes with the discovered
   chain (perplexity delta +0.39, deterministic), but the isolated kernel
   bench shows ORT's fused erf-GELU at 10.2 ns/elem vs 20.3 ns/elem for the
   algebraic chain (×0.50). End-to-end throughput is noise-dominated on the
   test hardware. Three backends measured: speedups materialize ONLY where
   no fast native transcendental exists (raw WASM ×2.12; not in frameworks).
4. Bessel-family tasks (J₀/J₁) resist current depths; series scaffolds
4. The cost model counts ALU/SFU units; wall-clock gains on SFU-rich GPUs
   will be smaller than modeled.
5. One expert hand-fit resisted all budgets tried; we claim complementarity
   with, not superiority over, expert derivation.

## 6. Reproducibility

Every record carries its seed, iteration count, serialized AST, cost
breakdown, and both operating points. `npm ci && npx tsx scripts/test-wasm-parity.ts`
replays the full parity audit; `npx tsx scripts/run-farm.ts <seed> <budget> <workers>`
replays discovery. MIT licensed.

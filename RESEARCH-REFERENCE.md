# SPEAR Lab — Symbolic Pareto Evolutionary Algorithm for Research

[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels) [![CI](https://img.shields.io/github/actions/workflow/bahira/superspear/ci.yml/badge.svg)](https://github.com/bahira/superspear/actions) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE) [![Kernels](https://img.shields.io/badge/kernels-143-brightgreen)](./ledger) [![Parity](https://img.shields.io/badge/WASM%E2%86%94C%20parity-100%25-green)](#the-misra-c-export-pipeline)

**Project page**: [bahira.github.io/superspear](https://bahira.github.io/superspear/) — static landing served from [`docs/`](./docs).
**Source**: [github.com/bahira/superspear](https://github.com/bahira/superspear) — MIT, full history, reproducible seeds.

**SPEAR** is an open-source symbolic-regression engine that evolves **closed-form mathematical laws** from data, then compiles them to **parity-audited WebAssembly + strict MISRA-C:2012 C99 + Python/torch** — every record replayable from its seed. No neural nets, no black boxes: what comes out is a formula you can read, audit, and deploy on a microcontroller.

> **Claims policy**: speed ratios below are of two kinds - *cost-model* ratios
> (deterministic, recomputable from the ledger) and *wall-clock* measurements
> (single-session, hardware-dependent: the same workload has spanned more than
> 2x between sessions). Treat every wall-clock figure as a band and reproduce it
> with the named bench before quoting it; the README carries the current bands.

```bash
npm install spear-kernels
```

## Table of contents

- [Hall of Fame](#-hall-of-fame)
  - [Campaign 2026-08 — systematic wall assault](#campaign-2026-08--systematic-wall-assault)
  - [Record progression](#record-progression--what-generic-primitives-unlocked)
  - [Physical laws recovered exactly](#physical-laws-recovered-exactly)
  - [Astrophysics & relativistic physics](#astrophysics--relativistic-physics)
  - [LLM / image kernels replaced by pure algebra](#llm--image-kernels-replaced-by-pure-algebra)
  - [Third wave — companions, tonemap & physics glue](#-third-wave--companions-tonemap--physics-glue-1000-iter-gen-1--3000-iter-depth)
  - [Round 2 — explicit seeds & massive budgets](#-round-2--explicit-seeds--massive-budgets)
  - [Wave 4 — never-benchmarked operations](#-wave-4--never-benchmarked-operations)
  - [Wave 5 — PBR trio completed](#-wave-5--pbr-trio-completed--hardened-references)
  - [Wave 7 — everyday-science kernels](#-wave-7--everyday-science-kernels-all-records-gen-1)
  - [Wave 8 — quantum computing operations](#-wave-8--quantum-computing-operations)
  - [Wave 7b — scaffold-exact breakthroughs](#-wave-7b--scaffold-exact-breakthroughs)
  - [Quantum speedup front](#-quantum-speedup-front--replacing-iterative-solvers-in-quantum-computing)
  - [Ultra-common operations registry](#-ultra-common-operations-registry-new)
  - [Second wave — special functions & glue](#-second-wave--special-functions--glue-1000-iteration-first-generation)
  - [Iterative solvers — the honest big multipliers](#-vs-iterative-solvers--the-honest-big-multipliers)
  - [Two operating points per law](#-two-operating-points-per-law-precise-and-fast)
- [Decision-making (KV-cache)](#decision-making-kv-cache)
- [The MISRA-C export pipeline](#the-misra-c-export-pipeline)
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Rust port (spear-rs)](#rust-port-spear-rs)
- [MCP Server](#-mcp-server--use-spear-from-claude-cursor--any-llm-agent)
- [Reproducibility](#reproducibility)
- [Project layout](#project-layout)
- [Honesty notes](#honesty-notes)
- [Provenance](#provenance)

## Headline numbers

| Metric | Value |
|---|---|
| Registered tasks | **143** (143 audited kernels in the ledger) |
| Exact solves (MSE < 1e-30) | **61** (44 at exactly zero) |
| Validated fast slots (level ≥ 2) | **56** |
| Max vs-iterative speedup | **×33** (damped pendulum vs Euler-Cromer) |
| MISRA-C lint pass | **100 %** |
| WASM↔C parity (rel.) | **≤ 1e-3** (1e-4 default; 9 documented kernels at 1e-3) |
| Reproducibility | deterministic (one seed ⇒ same data, same formula) |

**What shipped in the last release line (v1.11.0):** fast-slot coverage 42 → 63 (farm + Padé/Taylor substitution), `root-cause fix` on the fast-slot archive (shaped-node metric, was shipping fast-metric-drift records), `gauss_shader` recalibrated, numbered op-by-op unit tests (`scripts/test-operators.ts` — JS/WASM/C/torch parity, 20/20), `toPython` protected-division fix (was emitting invalid C ternary), audit abs-floor on cancellation-limited metrics.

**Since (wall-assault campaign, PR #2):** 21 records re-derived — `implied_vol` L2 2.11e-4 (×15), `blackbody_g`/`_b` now L5 (×420 / ×650), `bessel_j0`/`_j2`/`_i0e` ×9/×18/×14, `probit_quantile` ×12 — plus 4 new scaffolds (two-regime blackbody G/B, gated Bessel J₀ + carrier, cross-task Bessel J₂ recurrence) and 3 walls proven to be noise floors.

**Fast-slot archaeology, round 2:** coverage went 61 → **65**, and the reason matters more than the number. `scripts/backfill-fast.ts` resurrects cheap forms from git history — but it compared **stored** costs, and an old revision (`e44f29b`) had priced a direct primitive call at 1 unit, so `erf(x)` looked 7× cheaper than a validated algebraic fast slot. One post-chain run therefore overwrote **7 good fast slots with the exact law** and `audit-champions --strict` went red. The script now re-derives cost, metric, level *and* text from the AST it is about to install, and refuses any candidate that is not strictly less accurate than the champion (a cheaper rewrite of the champion belongs in the champion slot, not in `fast`). Audit is back to **0 failures**.

A second mechanism then *added* coverage: `fill-fast-slots.ts` can now donate a one-variable fast slot to any sister task with the same subtree shape. `swiglu_fused = u·silu(g)` inherits silu's 3-unit relu slot and lands at **4 units instead of the 23** a local Padé on `exp` costs; that kernel compiles to **1,39 ns/element** in Rust (`spear emit-bench swiglu_fused`).

**Measured speed becomes authoritative (round 3):** `write-measured-speed.ts` never actually ran on Windows — it spawned the `npx` shim without a shell and died with ENOENT before touching the ledger; fixed, and `repair-ledger.ts` now lets every resolvable wall-clock measurement override the cost-model prediction. **31 records** carry `speedupSource: "measured"`, and CI fails any record whose published number contradicts its own measurement. The honest price of that pass: **ten fast slots deleted** — `bessel_j0` (×0.37: on this box its champion is *slower than its exact law*), `fast_exp_alu` (×0.92), `gaussian_kernel` (×0.96), `fog_exp2` (×0.96), `asin_hard` (×0.96), `a_weighting` (×0.97), `european_call`, `gauss_shader`, `lambert_w`, `rc_circuit` — every one measured no faster than the thing it replaced. Validated fast slots read 65 → **55**, and the direction is the point: a "fast" slot that measures slower is not an approximation choice, it is a deceleration the ledger was advertising as a win.

---

## 🏆 Hall of Fame

Best discoveries across all seeds (full ledger: [`ledger/*.json`](./ledger) — one file per task; [`spear-hall-of-fame.json`](./spear-hall-of-fame.json) is the generated bundle).

### Campaign 2026-08 — systematic wall assault

Five breakthroughs from three grounded-loop rounds. The pattern that worked: tasks whose exact laws are fully expressible in **already-served ops** but whose skeletons were missing from every seed pool fell in one pass each once scaffolded (`grover_amplitude`, `logit_ml`, `qfi_dephasing`, `amp_damp_fid`).

| Task | Before | After | How |
|---|---|---|---|
| **grover_amplitude** | 1.1e-1, L0 | **8.3e-32, L2** | `asin` served + variable-aware `(2k+1)·θ` scaffold |
| **logit_ml** | 1.7e-2, L0 | **EXACT, L5 @25u** | `ln(x/(1−x))` is three served ops — seeded, fell instantly |
| **amp_damp_fid** | 2.1e-2, L2 | **EXACT, L5 @90u** | true ~30u-form basin unreachable by slimming, reached by scaffold |
| **qfi_dephasing** | 1.47, L0 | **1.7e-31, L2 @28u** | `N²t²·e^(−N²γt)` skeleton seeded |
| **kepler_solver** | 2.6e-2 | **6.1e-3 (−76 %)** | heritage loop, deep pass |

Honest walls still standing: `pendulum_hybrid`. `implied_vol` used to be one of them ("Newton inversion has no servable skeleton") — it fell to L2 2.11e-4 (holdout 2.10e-4, ×15 vs v1.11) by scaffolding a single unfolded Newton correction; `kepler` and `european_call` are now proven to sit on their noise floor (structure recovered, budget spent = 0). Every record replayable from its seed.

**⚡ Speed column**: `cost(exact reference kernel) / cost(discovered formula)` in GPU ALU/SFU units (`mul/add` = 1, `div` = 4, `sqrt` = 2, `exp/sin/cos/log` ≈ 20).

### Record progression — what generic primitives unlocked

Two humble building blocks added to the seed pools — reciprocal powers (`1/x`, `1/x²`) and the rsqrt family (`c/√(c₂ ± d·x²)`) — plus a parallel farm runner produced the largest single-run jump of the project:

| Task | Before | After | Gain |
|---|---|---|---|
| **Kerr light deflection** (weak field) | 5.4e-5 | **1.4e-7** | ~380× |
| **Kerr deflection with spin a≠0** | 2.9e-5 | **1.4e-7** | ~200× |
| **Lennard-Jones potential** | 9.0e-2 | **4.4e-4** | ~200× |
| **KdV soliton** | 9.6e-1 | **7.4e-3** | ~130× |
| **Deep-RL actor distillation** | 2.3e-4 | **1.6e-4** | +32 % |
| **Damped pendulum** | level 0, 8.9e-2 | **level 2, 7.0e-2** | first real milestone |

Lesson learned (twice now): discovery quality depends less on budget than on which algebraic bricks are available at warm-up.

### Physical laws recovered exactly

| Task | Record (MSE) | ⚡ Speed | Discovered formula | Seed |
|---|---|---|---|---|
| **Lorentz factor γ(β)** | **0 (exact)** | ×0.89 | `1/√(1 − b²)` — full relativistic law | 4242 |
| **Free fall** | **1.9e-4** | ×0.67 | `4.906·t²` → **g = 9.812 m·s⁻²** | 3333 |
| **Kepler's third law** | 4.7e-2 | — | `1.0009·a·√\ a\ ` — the 3/2 exponent, recovered | 555666 |
| **RC circuit** | **7.3e-5** | — | `-0.998·min(exp(−t), 2) + 0.997` ≈ `1 − e^(−t/τ)` | 777888 |
| **Damped pendulum** | **6.8e-4** | ×33 vs Euler-Cromer | clamped-carrier beat: `max(cos t, 0.68)·cos(2.787t)` | 930101 |
| **Lambert W₀** | 0 (exact) | — | `x·relu(exp(x))` | 12345 |
| **Optical-flow gradient** | 0 (exact) | ×1.00 | `b − a` | 8888 |
| **Bilinear upsampling weight** | 0 (exact) | ×0.50 | `1 − u` | 12345 |
| **LayerNorm rsqrt** | 0 (exact) | — | `x/√\ x³\ ` = `1/√x` | 12345 |

### Astrophysics & relativistic physics

| Task | Record | ⚡ Speed | Discovered formula | Seed |
|---|---|---|---|---|
| **Kerr light deflection** (weak field) | **1.4e-7** | ×1.31 | rational form recovered near-exactly | 777 |
| **Kerr deflection with spin a≠0** (Lense-Thirring) | **7.5e-10** | ×1.17 | rational double-pole in `(b−0.196)` | 930202 |
| **KdV soliton** | **1.7e-3** | ×7.57 | `max(√ 6.66−max(3.17,x) , 0.60)` — cheap piecewise crest | 930202 |

### LLM / image kernels replaced by pure algebra

| Task | Record | ⚡ Speed | Discovered formula | Baseline beaten |
|---|---|---|---|---|
| **Diffusion β(t)** | **1.8e-6** | ×1.04 | `−0.496·cos(3.162t) + 0.501` | cosine schedule |
| **Gaussian blur kernel** | **5.4e-34 — EXACT** | — | `√ exp(−x²) ` = e^(−x²/2) | `exp(−x²/2σ²)` |
| **SiLU/Swish** | 7.8e-4 | **×2.43** | `x·(0.501 + 0.587·x/(0.815 + √(1+x²)))` | HardSwish, ReLU |
| **GELU** | 5.3e-4 | **×6.57** | `x·min(1.002, relu(0.308x + 0.501))` | GELU-tanh |
| **Sigmoid** | 0 (exact)* | ×1.26 | `1 − 1/(1 + e⁻ˣ)` | Hard-sigmoid TFLite |
| **Gaussian CDF Φ(x)** | **1.6e-5, L3** | ×1.79 | clamped rational `x/max(1.56, 0.34+ x )` | HardSwish |
| **Softplus ln(1+eˣ)** | **1.9e-5, L2** | ×0.95 | piecewise-rational approximant | smooth ReLU kernels |
| **Deep-RL actor distillation** | 1.6e-4 | **×2.83** | `(x + 0.145x³)/(0.556 + 0.75x²)` — Padé [3/2] | tanh network |

\* the sigmoid task allows `exp` as a primitive — the point is cost comparison, not algebraic purity.

### 🌊 Third wave — companions, tonemap & physics glue (1000-iter gen-1 + 3000-iter depth)

| Task | Use | Record | Cost | vs exact |
|---|---|---|---|---|
| **blackbody_r** ⭐ | PBR light color temperature | **3.6e-6, L4** — clamped rational | 14 (vs ~25) | **×1.79 FASTER** |
| **huber_loss** (depth) | robust training loss | **3.4e-5, L3** @3000 — ×7.4 gain, but exact 5-unit max-trick still hidden | 13 | ×0.38 |
| **aces_fit** | tonemap — optimality test #4 | 2.4e-5, L3 | 53 vs Narkowicz's 8 | **human hand-fit wins round 1** |
| **bessel_j1** | FM · antisymmetric membrane modes | **5.2e-6, L4** — ×108,000 once reference series was fixed | 48 | ×1.25 |
| **logsumexp2** | differentiable max (RL losses) | 1.0e-2, L2 | — | — |
| **bessel_j0** (depth) | vibrations · beams | **2.6e-4, L2** — was a poisoned-data wall, ×60 after fix | 13 | ×1.43 |

### 🎯 Round 2 — explicit seeds & massive budgets

Seeding the *shape of the trick* changed everything on the optimality tests:

| Task | Round 1 | Round 2 | What happened |
|---|---|---|---|
| **huber_loss** (max-seeds, then hammering) | 3.4e-5, no trick visible | **3.0e-7, L5** — champion now literally contains `max(x²/(x+1.29), |x|−0.494)` | seeing the scaffold → using the scaffold |
| **bessel_j0** (series-head seed, 3000) | 9.0e-2 | **2.7e-2** ×3.3 | series head mutated into exp/sin composite |
| **bessel_j1** (odd-series seed, 3000) | 1.86 | **0.56** ×3.3 | same leap |
| **aces_fit** (rational seed, 8000) | 2.4e-5 @53u | 1.2e-5 @13u — still ×0.62 | **Narkowicz keeps the crown**; the hand-fit is genuinely excellent |

### 🧪 Wave 4 — never-benchmarked operations

| Task | Use | Record | Cost | vs exact |
|---|---|---|---|---|
| **probit_quantile** ⭐ | quantile kernel (VaR · z-scores · probit regression) | **1.9e-5, L3** gen-1 — novel √√log+x² hybrid at Acklam-cost parity | 29 | ×0.97 |
| **pmt_finance** ⭐ | loan payment per unit | **4.4e-7, L2** — **atan(n) hybrid replaces e^(n·ln(1+r))**, ×1.38 faster than textbook | 34 | **×1.38** |
| logsumexp2 (SPEAR² self-hunt) | beating our own ×8.57 record | record held | 7 | ×8.57 |

The pmt discovery is the kind of surprise that justifies the whole method: nobody writes loan-payment kernels with arctangent, yet evolution found one that is cheaper than the textbook exponential form and exact-grade accurate.

### 🌈 Wave 5 — PBR trio completed & hardened references

| Task | Use | Record | Cost |
|---|---|---|---|
| **blackbody_g** | green channel vs temperature | **3.09e-7, L5** — ln/power dual-regime composite (×420 vs v1.11) | 72 |
| **blackbody_b** | blue channel — hard-zero then ln growth | **3.55e-7, L5** — hard-zero + ln-branch + 255 cap (×650 vs v1.11) | 31 |

With `blackbody_r` (L4), the full PBR color-temperature trio is discovered and registry-complete. Methodology note: the probit reference was rebuilt on bisection over our own A&S erf after a hand-transcribed Acklam proved unreliable — poisoned-reference bugs are caught by refusing to accept walls.

### 🌊 Wave 7 — everyday-science kernels (all records gen-1)

| Task | Domain | Record | Cost |
|---|---|---|---|
| **stefan_boltzmann** | thermal radiation PBR | **2.1e-26 EXACT** @ 5u (optimal 3u) — optimality test #5 | 5 |
| **mm1_queue_wait** | systems/SRE queueing | **6.1e-33 EXACT** — true form `−((l/m)/(l−m))` found | 10 (optimal 6) |
| **michaelis_menten** | biochemistry/pharma | 6.9e-10, near-exact rational | 15 |
| **temperature_softmax** ⭐ | LLM sampling temperature | 4.2e-4 via NOVEL `atan(e^(Δ/T))` Gudermannian shape | 46 |
| **doppler_effect** | audio/radar sirens | **9.3e-10 EXACT** via perturbed scaffold | 9 |

### ⚛️ Wave 8 — quantum computing operations

| Task | Domain | Record | Cost |
|---|---|---|---|
| **concurrence_pure** ✅ | entanglement measure | **EXACT (MSE=0, L5) at 5 units** — better than hand-written estimate | 5 |
| **chsh_correlation** ✅ | Bell inequality · Nobel Physics 2022 | **2.1e-32 EXACT** — full CHSH expression recovered via scaffold | 92 |
| **grover_amplitude** ✅ | quadratic speedup law | **EXACT (MSE=0, L5) @50u** — `asin` served + `(2k+1)·θ` scaffold | 50 |

The concurrence solve is remarkable: the engine found the optimal 5-unit form (`2·|ad−bc|`) — *cheaper than the hand-written estimate*. The CHSH expression (Nobel-grade Bell test) was recovered to machine precision via explicit-form scaffold seeding.

### ⚗️ Wave 7b — scaffold-exact breakthroughs

| Task | Domain | Record | Method |
|---|---|---|---|
| **temperature_softmax** ✅ | LLM sampling temperature | **7.4e-47 EXACT** | σ(Δ/T) scaffold → full convergence |
| **hill** ✅ | pharmacology dose-response | **TRUE ZERO** at 9 units | c³/(1+c³) scaffold → exact recovery |

### 🔮 Quantum speedup front — replacing iterative solvers in quantum computing

| Task | Replaces | Record | vs Solver |
|---|---|---|---|
| **qfi_dephasing** ✅ | BFGS optimization over measurement bases | **EXACT (1.5e-32, L5) @28u** | **×15 vs BFGS** |
| **amp_damp_fid** ✅ | Kraus operator evaluation for QEC | **EXACT (MSE=0, L5) @90u** | ×0.19 (needs slimming) |
| **loschmidt_rate** | Exact diagonalization of TFIM modes | 2.4e-11, L2 @69u | **×14 vs full diag** |
| **grover_amplitude** ✅ | asin-based Grover phase computation | **EXACT (MSE=0, L5) @50u** | — |

### ⚙️ Ultra-common operations registry (new)

Five everyday kernel/program primitives added, first-generation results at 500 iterations:

| Task | Use | Record | Cost | vs exact |
|---|---|---|---|---|
| **atan_unit** | core of every atan2 | **6.6e-9, L5** — rediscovered the classic Padé `[x+0.195x³]/[1+0.52x²]` | 12 | ×1.67 |
| **ema_smooth** | frame-rate-independent smoothing | **1.6e-11, L5** near-exact | 12 | ×1.92 |
| **smoothstep** ✅ | THE shader interpolation — optimality test #2 **PASSED PERFECTLY** | **3.3e-7, L5 at exactly 5 units** — `x²(x−1.5)` is the true polynomial | 5 | ×1.00 |
| **srgb_gamma** | linear→display transfer | 1.9e-6, L4 via nested sqrt/sin composite | 34 | ×0.65 |
| **tanh_sat** ⭐ | audio soft-clip + NN gating | **4.6e-6, L4** — ×158 jump once the right shape surfaced | 12 | ×0.65 |

### 🧬 Second wave — special functions & glue (1000-iteration first generation)

| Task | Use | Record | Cost | vs exact |
|---|---|---|---|---|
| **cosh_curve** ⭐ | catenaries · audio ring-mod | **2.6e-8, L5** — `sqrt(x²)·cos(x²)` composite | 32 (vs 44) | **×1.38 FASTER** |
| **srgb_decode** | display→linear | 2.5e-7, **L5** — min/log composite | 26 | ×0.85 |
| **logit_ml** | probs↔logits classifier glue | 9.4e-4, L2 (cost 66 — needs slimming passes) | 66 | ×0.41 |
| **erf_prob** | probability kernels · GELU-exact grade | 8.4e-4, L2 — sin+linear hybrid | 30 | ×0.87 |
| **huber_loss** ✅ | robust training loss — optimality test #3 **PASSED** | **3.0e-7, L5** via max-scaffold seed | 12 | ×0.42 |
| **bessel_j0** | FM sidebands · vibrations · beams | 9.4e-2, L0 — hardest open problem in the registry | 47 | ×0.85 |

Concurrency fix along the way: `run-farm.ts` now takes a `.farm-lock` single-writer guard — two simultaneous farms were last-writer-wins overwriting each other's records.

Honest bench verdict on THIS machine: WASM per-pixel timing shows the student-t k3 at ×0.89 vs native `Math.exp` — **not faster here**. The menu targets backends where transcendental evaluation is expensive or absent (low-end GLSL profiles, quantized pipelines); measure before shipping.

### ⚡ vs iterative solvers — the honest big multipliers

For several tasks the *standard* way to compute the answer is not another closed form but an **iterative numerical solver**. Counting the solver's full bill (every iteration, in ALU/SFU units) against our O(1) formula gives large — and legitimate — accelerations:

| Task | Discovered formula cost | Iterative baseline | Speedup |
|---|---|---|---|
| **Damped pendulum terminal state** | 46 units | Euler-Cromer integration, 60 steps (1,500) | **×33** |

Earlier drafts also priced the Gaussian CDF against Monte-Carlo (×5111), Kerr deflection against RK4 geodesics (×160) and the damped oscillator against RKF45 (×200). Those figures are withdrawn: these tasks have closed-form reference kernels, so the solver is a strawman and the accuracy is not like-for-like ([`PAPER.md` §4.3](./PAPER.md)). They remain in the ledger as `speed.vsSolverContext`, never as speed claims.

Arithmetic is documented in [`src/lib/spear/benchmarks.ts`](./src/lib/spear/benchmarks.ts) (`ITERATIVE_BASELINES`). These are cost-model units, cross-checked by wall-clock benchmarks in the export audit.

### 🎚️ Two operating points per law: `precise` and `fast`

One formula per task hides the accuracy/latency trade-off that real deployments live by. The ledger keeps **two validated forms per task**: the *precise* champion (lowest error ever found) and the *fast* variant (cheapest form that still passes the engine's level-2 validation gate). **91 of 143 ledger kernels** keep a validated fast slot (88 strictly cheaper than their champion); the rest have champions already at minimal algebraic cost (nothing cheaper passes the validation gate).

Biggest fast-slot wins (cost = precise → fast, in ALU/SFU units):

| Task | Precise | Fast | Cost cut |
|---|---|---|---|
| **Rayleigh phase** | exact, 24 units | 4.5e-4, 0 units — pure algebra | **×∞** |
| **European call** | 2.3e-1, 62 units | 3.3e-1, 2 units | **×31** |
| **logsumexp2** | exact, 67 units | 3.0e-2, 3 units | **×22** |
| **Mish** | exact, 62 units | 5.7e-3, 3 units | **×21** |
| **atan unit** | exact, 20 units | 9.4e-4, 1 unit | **×20** |
| **softplus** | exact, 41 units | 2.9e-2, 3 units — `relu` ramp | ×14 |
| **cosh curve** | exact, 43 units | 3.8e-3, 3 units | ×14 |

Displaced champions are never lost: when a more accurate form takes over, the old one is demoted to the fast slot, [`scripts/backfill-fast.ts`](./scripts/backfill-fast.ts) resurrects historical forms from git archaeology, and every ledger refresh prunes any "fast" variant that is no longer actually cheaper than its champion.

**Note on protected division:** the engine's `pdiv` clamps denominators below 1e-4 and outputs beyond ±1e4. The Gaussian CDF champion *exploits these rails as free saturation* — its tiny divisor (3.4e-5) turns the division into a hard plateau, exactly the shape of Φ. The algebraic optimizer (`div-by-const → mul-by-reciprocal`, −3 units per site) therefore only rewrites divisors above the protection floor, and every rewrite passes a metric-parity gate before entering the ledger.

## Decision-making (KV-cache)

| Task | Record | Discovered rule | Baselines beaten |
|---|---|---|---|
| **KV-cache eviction** | **70.0 %** future attention mass retained | `4.5·S + A + R` — additive triad, sink-dominated | H2O, StreamingLLM, SnapKV, sliding window, random |

A tri-dimensional rule (Sinks + accumulated Attention + Recency) discovered by evolution in **4 iterations** — the same triad the literature took years to identify.

## The MISRA-C export pipeline

Every discovered formula is exported as strict C99 and audited automatically ([`scripts/export-audit.ts`](./scripts/export-audit.ts)):

1. **Static MISRA lint** — zero dynamic allocation (`malloc = 0`), branchless (`fminf`/`fmaxf` saturations instead of `if/else`), fixed-width types (`float32_t`), no loops, FMA-friendly Horner shapes (`powf` forbidden);
2. **Real compilation** — gcc `-std=c99 -Wall -Wextra -pedantic -O2`, per task;
3. **Numeric parity C ↔ WASM** — both backends evaluated on identical sweeps, relative difference reported;
4. **Wall-clock benchmark** — discovered formula vs exact reference law, *both* compiled to WebAssembly, timed over 200k evaluations.

Latest full-audit run: **MISRA ✓ on every task · gcc ✓ · parity within the documented per-kernel budget (1e-4 relative by default, 1e-3 for 9 kernels)**. Measured speedups include softplus ×4.11–5.13 and Kerr ×1.93 — alongside honest ×0.5 entries where the evolved formula is heavier than the law itself.

The audit caught a real latent bug along the way: multi-variable WASM modules silently returned NaN because the JS wrapper passed an array where positional f64 parameters were expected. Fixed; the parity check now guards every future emission.

## How it works

```
data → population of algebraic trees → NSGA-II (accuracy ↔ parsimony)
  ↑                                            ↓
  └── UCB budget allocation ← stagnation ← Pareto rank-0
```

The engine (`src/lib/spear/`) combines:

- **Multi-objective GP**: non-dominated sorting + crowding distance, growing parsimony pressure;
- **End-to-end seeded RNG**: datasets, evolution and noise are reproducible from one integer (`setSeed` + injected uniform source);
- **Operator set**: `add sub mul pdiv relu abs neg sq sqrt cube max min exp sin cos log atan asin tanh acos erf` — transcendental ops priced honestly (≈ 20 ALU/SFU units vs 1 for `mul`);
- **Multi-start warm-up**: primitive shapes (rationals, Padé [3/2], exponential decay, inverse powers, rsqrt family) tuned by coordinate descent before evolution starts;
- **Cultural bootstrapping**: champion ASTs are stored in the ledger and re-injected as warm-up bricks for *other* tasks (variable-renamed, size-capped, never the task's own answer);
- **UCB budget allocation** across tasks: exploit what improves, explore what stagnates;
- **Anti-stagnation**: constant polishing, structural mutations, shape re-injection;
- **Honest scoring**: selection on train split, reporting on an unseen holdout;
- **OOD robustness gate** (constrained NSGA-II): every candidate scored on an extrapolation band outside its training support (`[lo−span/2, lo] ∪ [hi, hi+span/2]`); a feasible individual dominates an infeasible one;
- **Dual population A/B**: exploration (aggressive crossover/mutation) and heritage (past champions + composite motifs, local-search only) exchange elites every few generations;
- **`asin` primitive** served across all backends (JS/WASM/C/torch, cost 20) — closes the one documented inverse-trig gap;
- **Algebraic simplification**: constant folding, nested-constant collapsing — kills degenerate records and sped the search up ~3×;
- **Verified exports**: every formula emitted to **Python (torch)**, **CUDA C**, **strict MISRA-C99**, **WebAssembly**, with op-by-op parity checks;
- **Light/full snapshots**: periodic UI snapshots stay cheap; codegen + WASM compile + speed benchmarks run once on the final snapshot.

## Getting started

```bash
npm install
# Postgres required (DATABASE_URL in .env)
npm run dev          # → http://localhost:3000
```

The dashboard offers the **Grounded Loop** (all tasks, budget 30–2000 iterations), per-preset labs (activations, KV-cache, custom CSV regression), and Postgres-persisted run history including breakthroughs.

### Headless scripts

```bash
# Live run: grounded loop + merge records into the hall of fame
npx tsx scripts/hall-of-fame.ts <seed> <budget> [deadlineMs]

# Rebuild the ledger from existing run logs
npx tsx scripts/hall-of-fame.ts

# MISRA lint + gcc compile + C↔WASM parity + wall-clock benchmarks
npx tsx scripts/export-audit.ts [seed]

# Parallel farm: N worker processes on disjoint task slices (uses all cores)
npx tsx scripts/run-farm.ts [seed] [budget] [workers]

# Recompute cost/speed multipliers for every ledger entry carrying an AST
npx tsx scripts/refresh-speeds.ts

# Algebraic optimization pass over ledger trees (parity-gated)
npx tsx scripts/optimize-ledger.ts
npx tsx scripts/test-simplify.ts

# Resurrect cheap validated forms from git history into the `fast` slot
npx tsx scripts/backfill-fast.ts

# Give every champion without a fast slot the best honest algebraic approximant
# (Padé/Taylor substitution + constant refinement, validation-gated)
npx tsx scripts/fill-fast-slots.ts

# Refresh wall-clock measurements, then make them authoritative: repair-ledger
# flips speedupSource to "measured" where the hardware has answered and drops
# any fast slot that measures slower than what it replaces. Run in this order.
npx tsx scripts/write-measured-speed.ts
npx tsx scripts/repair-ledger.ts

# Numbered op-by-op unit tests: JS/WASM/C/torch parity, OP_COST, rails
npx tsx scripts/test-operators.ts

# Live mode runs the full publication chain automatically:
#   merge → backfill-fast → price-fast → gen-site-data  (skip: SPEAR_NO_POSTCHAIN=1)

# Primitive-landing audit — when a NodeOp lands, find tasks carrying obsolete
# "hard mode" premises (the grover_amplitude pattern) + open-wall candidates.
npx tsx scripts/audit-scaffolds.ts            # report
npx tsx scripts/audit-scaffolds.ts --update   # snapshot current primitives after auditing

# One-shot discovery: any target formula → evolved kernel + exports
npx tsx scripts/discover.ts "x^(1/2.2)" 0 1 --alu     # pure-ALU hunt
npx tsx scripts/discover.ts "sin(x) * exp(-x / 3)" -2 8

# Transcendental-free evolution across the whole registry — hunts hyper-cheap
# validated forms (fast slots) with a reduced search space:
SPEAR_ALU_ONLY=1 npx tsx scripts/run-farm.ts <seed> <budget> <workers> [ids]

# Operator-arm telemetry for the UCB bandits (breeding operators)
SPEAR_BANDIT_DEBUG=1 npx tsx scripts/hall-of-fame.ts <seed> <budget>

# Op-by-op WASM parity smoke test
npx tsx wasm-smoke.test.ts
```

The farm splits the task registry across worker processes via a `SPEAR_TASKS` filter and merges records into the ledger — a full sweep completes well inside the single-process deadline while using every core.

## 🔌 MCP Server — use SPEAR from Claude, Cursor & any LLM agent

SPEAR ships with a [Model Context Protocol](https://modelcontextprotocol.io) server exposing the engine as 15 tools:

| Tool | What it does |
|---|---|
| `discover` | Evolve a kernel for a target formula (optional `profile: "memory_bound"`, `backend: "auto" \| "ts" \| "rust"` multi-thread `spear-rs` engine, `verifySpeed` C99 wall-clock reranker) → optimized form + WASM/C/PyTorch exports |
| `discover_codec` | Discover a packed 4/8-bit algebraic dequantizer (Lloyd-Max curve) or closed-loop DPCM residual predictor → emits strict C99 streaming encode/decode |
| `fuse_kernels` | Fuse multiple formulas into a single-pass C99 streaming kernel with topological CSE DAG and optional `sum`/`max` reduction |
| `discover_policy` | Evolve a memory-eviction or precision-routing scoring formula jointly across multiple byte budgets with metadata feature pruning |
| `discover_bf16` | Exhaustively verify a kernel across every finite BF16 pattern in `[lo, hi]` → exact max ULP + strict C99 RNE kernel |
| `discover_index` | Discover a learned CDF predicting sorted key positions with exact worst-case error window + C99 `lower_bound` |
| `discover_bound` | Evolve a Branch-and-Bound upper/lower envelope certified sound via outward-rounded interval arithmetic |
| `discover_grad` | Co-discover `f(x)` and exact symbolic `f'(x)` under Sobolev H¹ loss → single-pass CSE-fused C99 kernel |
| `discover_control` | Evolve a closed-loop adaptive control/schedule law (`speculative_draft` or `damped_pd`) with OOD stability verification |
| `discover_ode` | Discover an autonomous ODE (`du/dt = f(u)`) via RK4 rollout (+ C99 integrator) or a conserved invariant `H(vars)` |
| `emit_fast` | Emit rail-elided kernels for C99 AVX2/NEON SIMD, 0-import WASM32 SIMD128 `f32x4`, CUDA, Triton, and WGSL (`gpu_runtime: "unverified"`) |
| `list_kernels` | Browse all registry entries with records, speedups, exact-solve status |
| `get_kernel` | Full details: precise/fast formulas, MISRA-C export, Python export, cost breakdown |
| `evaluate_kernel` | Evaluate a kernel at specific input values (precise or fast slot) |
| `run_benchmark` | Launch discovery passes on selected tasks |

### Setup (Claude Desktop / Cursor / Windsurf)

Clone the repo once, install dependencies, then point your client at the server
file (any absolute path works):

```sh
git clone https://github.com/bahira/superspear && cd superspear && npm ci
```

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

On Windows use forward slashes in the path (`C:/Users/you/superspear/...`);
backslashes must be escaped in JSON.

Once connected, just ask your agent:
> *"Discover a fast approximation of sin(x)·exp(-x/3) on [-2,8]"*

→ The agent calls `discover`, SPEAR evolves a kernel in seconds, and returns the verified formula with parity-checked WASM/C exports.

## Rust port (spear-rs)

[`spear-rs/`](spear-rs/) is a Rust port of the *execution* side of the engine: it reads
the ledger, re-executes every champion with the exact same numerical rails, emits
drop-in Rust kernels, and benchmarks them. The genetic search stays in TypeScript —
Rust executes and measures, it does not search.

```bash
cd spear-rs && cargo build --release
.\target\release\spear.exe list                     # ledger overview
.\target\release\spear.exe emit silu --fast         # drop-in Rust kernel (relu, 3 ALU units)
.\target\release\spear.exe audit --strict           # recompute costs from the ASTs
.\target\release\spear.exe bench --md BENCH.md      # ns/element across every ledger kernel
.\target\release\spear.exe emit-bench               # compile the emitted kernels with rustc -O and time them
```

Headline: SiLU champion 122 ns/elem → **4,6 ns/elem** for the fast slot when compiled
(`×23` against the interpreter), and the emitted kernels land in the same range as the
ledger's independent gcc measurements (2,73 ns TS vs 4,6 ns here; GELU fast 3,1 vs
2,6). `cargo test` proves parity — including invoking `rustc` on the emitted code and
comparing its output to the interpreter. Full methodology, tables and limits:
[`spear-rs/README.md`](spear-rs/README.md) and [`spear-rs/BENCH.md`](spear-rs/BENCH.md).

## Reproducibility

Every Hall of Fame record is replayable:

```bash
npx tsx scripts/hall-of-fame.ts 777888 500   # → rediscovers the RC record (7.3e-5)
```

Same seed ⇒ same data, same formulas, same metrics. The ledger tracks **which seed, at which iteration**, each record was found.

## Project layout

```
ledger/               # source of truth — one JSON per task (granular edits/diffs)
spear-hall-of-fame.json   # GENERATED bundle rebuilt on every write — read API
src/lib/spear/
  engine.ts           # AST, seeded RNG, simplify, NSGA-II, GP operators, codegen
  ledger.ts           # ledger I/O — the single write door (per-task files + bundle)
  benchmarks.ts       # compatibility facade → tasks/
  tasks/
    types.ts          # TaskDef contract
    shared.ts         # helpers, EXACT_LAWS, data builders, KV world
    factories.ts      # buildActivationTask / buildRegressionTask
    domains/*.ts      # ONE FILE PER DOMAIN — add a task here
    index.ts          # registry assembly + SPEAR_TASKS filter
  loop.ts             # grounded loop: UCB, warm-up, anti-stagnation, snapshots
  presets.ts          # single-task labs (activation, KV-cache, custom CSV)
  wasm.ts             # AST → WebAssembly compiler (hand-rolled encoder)
  wasm-simd.ts        # 0-import WASM32 SIMD128 f32x4 compiler (+ scalarOnly baseline)
  fast-eval.ts        # evalTreeInto, RPN bytecode VM, fused-loop JIT, NSGA-II, C99 reranker
  fast-codegen.ts     # interval-proven rail elision, AVX2/NEON C99, CUDA/Triton/WGSL emitters
  rust-bridge.ts      # hybrid bridge to multi-thread spear-rs evolve
  memory.ts           # Roofline model, packed codecs, CSE DAG fusion, policy discovery
  certified-discovery.ts # BF16 exhaustive verify, learned index, interval B&B envelopes
  calculus-dynamics.ts   # Sobolev H¹ fwd+bwd fusion, control laws, RK4 ODE & invariants
  math-utils.ts       # mse, linf, erf, gaussian primitives
src/app/              # Next.js dashboard + API routes (Postgres/Drizzle)
src/mcp/              # MCP stdio server (15 tools)
scripts/              # hall-of-fame ledger, export audit, parallel farm, perf suites
spear-rs/             # Rust port: ledger reader, faithful kernels, emitter, evolve, bench
  src/ir.rs           # the 22 NodeOps + OP_COST + ledger JSON deserializer
  src/eval.rs         # rails-faithful eval (scalar recursion + postfix VM)
  src/emit.rs         # Champion AST -> drop-in Rust kernel (scalar + fused slice)
  src/evolve.rs       # multi-thread std::thread::scope evolution with Pareto dedup
  src/measure.rs      # probe grid, error vs law, ns/elem timing, cost audit
  src/bin/spear.rs    # CLI: list/show/emit/eval/verify/audit/bench/emit-bench/evolve
  data/laws.json      # generating laws + domains exported from the live TaskDefs
  tests/parity.rs     # VM==recursion, cost parity, emitted code compiled by rustc
```

## Next-level performance (CI-verified)

Apples-to-apples benchmarks from CI run [`51874415433`](https://github.com/bahira/superspear/actions/runs/51874415433) (`perf-next-level-proof`, artifact `17883227160`) on `AMD EPYC 9V45 96-Core Processor` (4 vCPU, L1d `96 KiB`, L2 `2 MiB`, L3 `32 MiB`):

- **TS 3-tier evaluator (`143/143` parity, `maxDiff=0`):** single-shot GP (`2400` trees, `rows=400`) `22.9→9.7 ms (2.36x)`; batch (`N=4096, 300 reps`): `aces_fit` `59.3→9.9 ms (6.01x RPN) / 3.1 ms (19.08x fused JIT)`, `uncharted2_tonemap` `115.0→11.3 ms (10.21x) / 3.5 ms (33.27x)`, `gelu` `5.57x / 6.39x`, `rope_rot` `4.94x / 5.57x`.
- **Evolution (`rows=400, pop=120, gens=60`, 3-run TS avg):** TS legacy `344.1 ms`, TS fast `248.1 ms (1.39x)`, `spear-rs 1T` `18.3 ms (18.79x / 13.55x, unique=7/7)`, `spear-rs 4T` `8.6 ms (40.06x vs legacy / 28.89x vs fast, inner 3.5 ms, r²=0.99815, unique=4/4)`.
- **C99 separate-TU `noinline` (`rails=2/2`, shared `expf`, fair `bf16_libm`):**
  - IEEE `-O3 -march=native`: `L1 16K` `f32 7.11x / bf16 13.54x / fb 7.54x`; `L3 1M` `6.75x / 14.32x / 7.21x`; `LRG 16M (128.0 MiB)` `6.62x / 13.99x / 7.23x`.
  - `-ffast-math -O3 -march=native` (`libmvec_AVX2=true`): `L1 16K` `2.34x / 1.35x / 1.45x`; `L3 1M` `2.24x / 1.36x / 1.36x`; `LRG 16M (128.0 MiB)` `1.63x / 1.36x / 1.13x`.
- **0-import WASM32 SIMD128 `f32x4` (`N=65539, 300 reps`, `307 B` vs in-WASM `scalarOnly` `f32` `148 B`, `diffScal=0`, `maxErr64=5.99e-7`):** `39.9→10.2 ms (3.91x in-place, 0.519 ns/el)` / `13.3 ms (2.99x w/ JS copy, 0.678 ns/el)`.
- **Honest caveats:** under `-ffast-math` with `libmvec` AVX2 at `128.0 MiB` R+W, memory bandwidth narrows speedups to `1.13x–1.63x`; CUDA (`416 B`), Triton (`512 B`, `py_compile_ok`), and WGSL (`426 B`) emitters are static-verified only (`gpu_runtime=unverified`).

## Honesty notes

- Records are measured **on the benchmark domains**. `exp(cos(x))` fits the Gaussian kernel beautifully on [−3, 3] — and diverges from it outside. Flagged ⚠️ in the ledger.
- "Oracle" baselines (the exact law, future attention) bound achievable scores: beating the *deployable* baselines is the real signal.
- Regression milestones are calibrated against the **measured noise floor**, not arbitrary thresholds.
- Speed multipliers marked "—" predate the cost-model extension; they backfill automatically whenever a run reproduces the champion formula.
- The inverted-pendulum control surrogate (×3.76 vs the 173-unit exact law) is displayed exactly as that: a cheap-but-crude Pareto point, not hidden behind the headline number.

## Provenance

The benchmark portfolio draws inspiration from the GROUNDED-SPEAR paper series (V600 → V1200): Padé [3/2] distillation shapes (BT10), Kerr geodesic deflection incl. spin (BT24/BT35), KdV solitons (BT36) and hybrid Lyapunov control laws (§4). Everything else — the engine, the audits, the numbers above — is generated and measured by this repository.

## Support

SPEAR relies on GPU time for its evolutionary search. If the kernels save you compute time:

₿ **bc1q6zmudp0ju8rg29jycgzmc8ev2zarejaejnntnd**

The address is also listed in the `funding` field of [spear-kernels](https://www.npmjs.com/package/spear-kernels) (`npm fund`). Contributions support GPU compute time.

## License

[MIT](./LICENSE) — free to use, modify, and ship; the discovered formulas are yours too.

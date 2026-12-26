# Cost profiles

The engine's default `OP_COST` is an ALU/SFU throughput model. `memory_bound`
(Roofline, `src/lib/spear/memory.ts`) covers bytes traffic. `src/lib/spear/cost-profiles.ts`
adds three more views over the same AST:

| Profile | Question it answers | Weights | Where it applies |
|---|---|---|---|
| `energy` | how much energy per element? | relative units of 0.1 pJ, ratios from Horowitz (ISSCC 2014): f32 add ~0.9 pJ, f32 mul ~3.7 pJ, SRAM read ~5 pJ, DRAM word ~640 pJ; a transcendental is taken as 20x a mul | reported by the MCP `discover` (`profile: "energy"`) |
| `latency_wcet` | worst-case latency of the critical path? | cycles: add/mul/relu 4, sqrt 15, div 20, SFU 25, load 4 | reported (`profile: "latency_wcet"`) |
| `cache_aware` | does the working set fit the caches? | fixed geometry: L1d 32 KiB, L2 256 KiB, L3 8 MiB; each distinct variable read costs one memory access in the search table | reported (`profile: "cache_aware"`) |

## What is claimed, what is not

- Claimed: relative ordering (a transcendental kernel costs more energy than a
  polynomial one; a kernel whose working set exceeds L1d is classified L2 or
  worse), verified by `scripts/test-cost-profiles.ts` against the 143-kernel
  ledger.
- Not claimed: any absolute mJ, ns or hit-rate figure. These models are static
  estimates with documented ratios; a real measurement needs a power meter or
  a hardware counter run, which this repo does not have.

## Search vs report

`memory_bound` changes the search (Roofline objective, column pruning).
`energy`, `latency_wcet` and `cache_aware` currently **report only**: the GP
selection does not consume `OP_COST`, so reweighting it would change nothing
in the search and claiming otherwise would be false. Turning one of them into a
search objective is the same work as the cost-aware Pareto (#66): add the term
to the NSGA-II objective vector and validate it A/B on fixed seeds.

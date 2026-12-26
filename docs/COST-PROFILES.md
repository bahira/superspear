# Cost profiles

The engine's default `OP_COST` is an ALU/SFU throughput model and `memory_bound`
(Roofline, `src/lib/spear/memory.ts`) covers bytes traffic.
`src/lib/spear/cost-profiles.ts` gives one static view per deployment domain over
the same AST - returned by the MCP `discover` as `profile_metrics`:

| Profile | Question | Model (documented) |
|---|---|---|
| `energy` | energy per element | 0.1 pJ units; Horowitz ISSCC 2014 ratios: f32 add ~0.9 pJ, mul ~3.7 pJ, SRAM read ~5 pJ, DRAM word ~640 pJ; transcendental = 20x a mul |
| `latency_wcet` | worst-case critical path | cycles: add/mul/relu 4, sqrt 15, div 20, SFU 25, load 4 - a static bound |
| `cache_aware` | working set vs caches | L1d 32 KiB, L2 256 KiB, L3 8 MiB; one memory access per distinct variable read in the search table |
| `throughput` | batch vs single-shot | ops per element and the exposed ILP (`ops / critical path`) |
| `numerical_stability` | conditioning, ULP, overflow | outward-rounded interval over [-1,1]^v, dynamic range, f32 overflow risk, worst-case relative error `n*u` (u = 2^-53 f64, 2^-24 f32) |
| `gpu_hierarchy` | registers, shared memory, occupancy | Sethi-Ullman registers; typical SM: 64K registers, 228 KiB smem, 64 warps |
| `io_storage` | streaming / decompression | bytes per element, arithmetic intensity vs machine balance (80 units/ns vs 50 GB/s = 1.6), XENO codec ratio 4.70 % measured on this repo's ledger |
| `power_thermal` | frequency vs precision | activity-proportional dynamic power at fixed voltage against a thermal budget: sustained frequency ratio and thermal flag |

## What is claimed, what is not

- Claimed: relative ordering across kernels (a SFU kernel costs more energy than
  a polynomial; a kernel beyond L1d is classified L2+; f32 error dwarfs f64),
  verified by `scripts/test-cost-profiles.ts` on the 143-kernel ledger.
- Not claimed: any absolute mJ, ns, hit-rate or MHz figure. These are static
  estimates with documented ratios; real numbers need a power meter, hardware
  counters or a wall-clock run.

## Search vs report

`memory_bound` changes the search (Roofline objective, column pruning). The
other profiles **report only**: the GP selection does not consume `OP_COST`, so
reweighting it would change nothing in the search, and claiming otherwise would
be false. Turning one into a search objective is the cost-aware Pareto (#66):
add the term to the NSGA-II objective vector and validate A/B on fixed seeds.

The MCP `speed_audit` tool returns this whole report in one call, plus the
nearest champions, a bottleneck verdict and recommendations - see
`src/lib/spear/speed-audit.ts`.

# Discover loop: seed sensitivity & autosteer A/B

Date: 2026-12-09, i7-7660U (2C/4T). Harness: `scripts/discover_bench.ts`
(`npx tsx scripts/discover_bench.ts --seeds 3 --budget 300 --deadline 30000`).

Scores are `sumLevels` over all tasks (higher = better), same seeds 1001-1003.

| Variant | seed 1001 | seed 1002 | seed 1003 | total |
|---|---:|---:|---:|---:|
| baseline (fixed polish magnitudes) | 328 | 174 | 169 | **671** |
| autosteer v1 (UCB bandit, relative reward) | 134 | 129 | 134 | **397** |
| autosteer v2 (UCB bandit, binary reward) | 164 | 202 | 144 | **510** |

Verdict: the magnitude bandit is **worse than the fixed schedule** on every seed, in both
reward shapes. Kept opt-in (`SPEAR_AUTOSTEER=1`), off by default; the fixed behaviour is
unchanged. Only 3 seeds and a single machine, so this is a strong hint, not a proof.

Two structural findings worth more than the bandit:

1. **Seed variance is 2x** (328 vs 169 on the same config) - compare variants on the same
   seeds, never on single runs.
2. **Runs are deadline-bound, not budget-bound**: 35-73 iterations used out of 300 within
   30 s. Evaluation speed, not the search heuristic, is the first lever.

## REFINE_EVERY sweep (`SPEAR_REFINE_EVERY`, default 4)

Deadline-bound (3 seeds, budget 300, 30 s): refine 2 -> 1154, refine 4 -> 1200, refine 8 -> 1200
total sumLevels. Budget-bound re-run (2 seeds, budget 150, deadline capped at 45 s by the loop):
refine 4 -> 799 (401 / 398), refine 8 -> 738 (340 hit the deadline at 76 iters / 398).
Refine 2 looks worse; 4 vs 8 is unresolved (one seed gave byte-identical results in both
configs, and the deadline cap plus machine load confound the runs). Default stays 4.
A clean conclusion needs a quiet machine and a fixed-iteration harness.

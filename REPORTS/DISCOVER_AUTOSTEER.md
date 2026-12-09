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

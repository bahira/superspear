# Fast-slot gap analysis (2026-12-26)

Question: for the 53 kernels without a fast slot, is filling them a matter of
*many more evolution runs*, or is there simply *no fast factor to find*?

Ledger state at analysis time: 143 kernels, 90 with fast slots, 0 fast slots
slower than their champion. Commit `b6a772b`, working tree clean.

## Evidence

| Probe | Command | Result |
|---|---|---|
| Search effort behind champions | ledger `iteration` field, fast vs no-fast groups | with fast: median 8, p90 400 · without: median 8, p90 400 → identical |
| Cheaper algebraic form exists? | `npx tsx scripts/fill-fast-slots.ts` (Padé/Taylor + prune + refine, no GP) | **0 added, 53 gaps** |
| Historical valid forms? | `npx tsx scripts/backfill-fast.ts` (resurrect displaced champions from git history) | **2 resurrected**, 1648 rewrites skipped, 1 unvalidated |

## The 53 gaps, by reason

| Reason | n | Examples | Meaning |
|---|---|---|---|
| Champion already algebraic-minimal | 31 | `kv_cache`, `gemv4`, `kepler_solver`, `nf4_dequant`, `roc_auc` | nothing cheaper in this space |
| Approximant not cheaper | 13 | `blackbody_g` (132 ≥ 72), `grover_amplitude` (105 ≥ 50), `sha_ch` (100 ≥ 46) | honest approximants cost more than the champion |
| Approximant cheaper but inaccurate | 9 | `bessel_j0` (r²=0.9784, threshold 0.98), `bm25_term` (0.9406), `ece` (0.59), `montgomery_red` (0.459), `edit_distance` (0.175), `loschmidt_rate` (0.146), `simplex_noise` (0.049), `haversine_angle` (−0.415), `chsh_correlation` (−1.35) | only here more search could pay |

## Backfill findings (from history, since restored and not committed)

- `bessel_j0`: fast cost 67 → 13 (5.15x cheaper), metric 2.91e-5 → 2.64e-4, level 2.
  Champion speedup is 0.37x (slower than the exact reference), so this slot would
  plausibly flip it to ≈1.9x faster than exact. Worth keeping after
  `bench-fast-slots` validates it.
- `loschmidt_rate`: fast cost 69 → 47, but metric degrades 2.36e-11 → 5.29e-2.
  Validated at level 2 only; accuracy loss is severe. Marginal.

## Verdict

More runs on the 53 as-is would mostly reproduce these results: 44/53 are
structural dead ends under the current machinery, and the main evolution effort
behind them matches the group that has fast slots. Remaining honest paths:

1. Real GP search with cost-penalized fitness for the ~10 rescue/accuracy-limited
   kernels. Highest headroom: `kepler_solver` (champion cost 5025: 108 `sin` +
   111 `cos`, no fast slot) and `bessel_j0` (one refinement from the deploy threshold).
2. Rescue cases where the champion loses to the exact reference (`speedup < 1`):
   `blackbody_g` 0.35, `bessel_j0` 0.37, `layernorm_scale` 0.50 (`gemv4` 0.50 measured),
   `bessel_j1` 0.59, `free_fall` 0.67, `stefan_boltzmann` 0.75, `qfi_dephasing` 0.79,
   `chsh_correlation` 0.95, `grover_amplitude` 0.96, `a_weighting` 0.97.
3. Accept the rest as architectural gaps.

Caveat: `fill-fast-slots` and `backfill-fast` write the ledger; their outputs above
were captured and the ledger restored with `git checkout`. The fast-slot cost
factors are ALU-cost-model units, not measured wall-clock.

## Follow-up experiments (same session)

### bessel_j0 historical slot: measured, rejected

`backfill-fast` resurrected a slot at cost 67 → 13 (modelled ×5.15 cheaper).
`bench-fast-slots bessel_j0` on gcc -O2 measured **×1.05** (67.1 → 63.8 ns/elem),
error ×9.1 worse. Not a fast slot in reality; the cost model over-promised again.
Ledger restored, slot not kept.

### kepler_solver: cost-penalized GP run, slot kept

Champion cost 5025 (108 sin + 111 cos). Search: 5 seeds × (pop 240, gen 150),
fitness `-log10(MSE)`, size objective `estimateCost`, seeded with Danby starter +
Halley steps (`fpp = (E0 - M) - f`, so no extra transcendental for the 2nd derivative).

| Candidate | Cost | MSE | Level |
|---|---|---|---|
| Champion | 5025 | 5.44e-12 | 2 |
| GP best cheap | 346 | 6.76e-5 | 2 |
| Danby + 1 Halley (kept) | 816 | 8.69e-8 | 2 |
| Danby + 2 Halley | 8286 | 1.62e-16 | 2 |

`bench-fast-slots kepler_solver` measured **×2.37 real** (362.6 → 152.7 ns/elem,
modelled ×6.16, error ×1.6e4). `audit-champions --strict`: ✓ clean, 0 failures.
The slot is kept in `ledger/kepler_solver.json` (uncommitted); landing it needs
`gen-kernels-package.ts` regeneration (CI checks package drift) and `price-fast`.


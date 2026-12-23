# Standard SR head-to-head: SPEAR vs PySR (superspear#62)

14 standard benchmarks (Nguyen-1/5/7/9, Vladislavleva-1/2/6/7, Korns-1/4,
Feynman I.8.14, I.27.6, I.29.16, II.11.28), >=5 seeds per benchmark,
mean±std reported, success-rate-vs-budget curves.

## Protocol (both engines)

- **Budget unit: candidate evaluations.** SPEAR counts `evolve` fitness calls;
  PySR counts its own `max_evals` (SymbolicRegression.jl `check_max_evals`),
  **which includes its constant-optimization evals** — PySR's number is
  conservative against PySR itself; wall-clock is reported per run as a
  secondary signal.
- **Success**: test NMSE <= 1e-3 on the held-out test split (R^2 >= 0.999,
  SRBench criterion). Non-finite predictions on test = failure.
- **Selection**: both engines select by training loss only
  (SPEAR: best train fitness; PySR `model_selection="accuracy"` = lowest train loss).
- **Seeds**: 1..5, explicit `random_state`/`setSeed`; PySR `deterministic=True`,
  `parallelism="serial"`.
- **Operators aligned**: add/sub/mul/pdiv(SPEAR) vs + - * /(PySR), unary
  exp sin cos sqrt log atan; depth cap 5 (SPEAR maxDepth, PySR maxdepth).
  PySR `/` is unprotected division (Inf loss on 0), SPEAR `pdiv` is protected.
- **Scoring difference (caveat)**: SPEAR affine-fits every candidate
  (a·p+b least squares on train, Keijzer linear scaling, no in-loop constant
  refinement); PySR optimizes constants inside the tree
  (`should_optimize_constants=True` default). Both keep their native scoring;
  the head-to-head therefore measures engines as configured, not a
  constant-free ablation.
- **PySR budget tiers**: `warm_start=True` refits at ascending `max_evals`
  carry search state between tiers (check_warm_start_compatibility excludes
  max_evals), so tier k snapshots the search tier k-1 stopped. Checkpoints =
  best equation by train loss at each tier.
- **SPEAR budget tiers**: single `evolve` run, snapshots best-so-far every
  `populationSize` evaluations at tier boundaries.

## Tasks

14 tasks, deterministic regenerated datasets (`datasets/`, `manifest.json`).
Strogatz ODE right-hand sides intentionally excluded (derivative estimation /
trajectory integration, not plain y=f(x) regression). See benchmarks.ts.

## Results (REPORTS/standard-sr-head-to-head.md)

Final-tier (16000 evals) success rate SPEAR vs PySR, 5 seeds:
SPEAR strictly better on korns_4 (1.00 vs 0.40), nguyen_5 (1.00 vs 0.20),
nguyen_9 (0.80 vs 0.40), vlad_6 (1.00 vs 0.40), II_11_28 (1.00 vs 0.80);
PySR better only on nguyen_1 (1.00 vs 0.60); ties korns_1, nguyen_7 (1.00).
Both engines fail all seeds on vlad_1, vlad_2, vlad_7, feynman I.8.14,
I.27.6, I.29.16 at this budget.

## Residual risks / not checked

- PySR Julia precompile cost excluded from wall-clock? No: wallMs includes
  first-fit JIT per (task,seed); warm-start tiers share one Julia process per
  run but per-run model creation recompiles operator types. Reported as-is.
- DSO draw seeds unpublished -> regenerated datasets are spec-equivalent, not
  bit-identical to DSO CSVs.
- Feynman variable ranges from AI-Feynman CSV [1,5] boxes; II.11.28 n,alpha in [0,1].
- Test grids subsampled deterministically (1000 pts) where canonical grids
  are huge (V-1 48,841 pts, V-6 93,636 pts).
- PySR `max_evals` overshoot per stop-check not measured (granularity set via
  ncycles_per_iteration=10; overshoot bounded by one population-iteration plus
  constant-optimization evals). Warm-start continuation verified only
  indirectly (tier checkpoints improve monotonically; deterministic replay
  matches across tiers), not state-by-state.
- `should_optimize_constants=True` (PySR default) burns budget evals inside
  `max_evals`; the SPEAR budget counts evolve fitness calls only. Budget rows
  are therefore conservative against PySR; wall-clock rows are not comparable
  across engines (Julia JIT excluded only after first run per process).

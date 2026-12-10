# Farm batch: 7 tasks × 4 seeds

- seed 1: 7/7 champions, status stopped_time, 58.5 s
- seed 2: 7/7 champions, status stopped_time, 51.9 s
- seed 3: 7/7 champions, status stopped_time, 56.5 s
- seed 4: 7/7 champions, status stopped_time, 54.4 s

| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Formula |
|---|---|---|---|---|---|---|
| distance_modulus | 1.50e-30 | ✅ | 5 | ×0.79 | 1 | `((-4.342945 * log(max(sqrt(\|(-2.188286 / x)\|), 1e-30))) + -3.29948)` |
| alpha_bar_cosine | 2.31e-5 |  | 3 | ×0.67 | 4 | `((-2.027548 * ((erf(x) * (sin(x) / x)))²) + 0.997966)` |
| elo_expectation | 2.73e-4 |  | 2 | ×0.48 | 2 | `((-0.000504 * ((x + log(max((3.053546 + x), 1e-30))) + (x + log(max((x)³, 1e-30))))) + 0.470414)` |
| adjusted_r2 | 6.78e-4 |  | 1 | — | 1 | `((1.045394 * r2) + -0.043445)` |
| spring_settle | 1.86e-2 |  | 0 | — | 3 | `((-0.994206 * ((tanh((t * w)))² + 0.049086)) + 0.988204)` |
| ggx_distribution | 5.08e-2 |  | 0 | — | 2 | `((0.005612 * ((((c * 0.955131) / acos(c)) / acos(c)) / sin(a))) + 0.174816)` |
| midi_to_hz | 9.96e+2 |  | 0 | ×3.29 | 4 | `((0.000009 * (((0.057315 * (x)²) + x))³) + 67.071322)` |

# Farm batch: 14 tasks × 4 seeds

- seed 1: 14/14 champions, status stopped_budget, 41.6 s
- seed 2: 14/14 champions, status stopped_budget, 44.3 s
- seed 3: 14/14 champions, status stopped_budget, 26.4 s
- seed 4: 14/14 champions, status stopped_budget, 28.9 s

| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Fast slot (MSE · cost) | Formula |
|---|---|---|---|---|---|---|---|
| adjusted_r2 | 6.78e-4 |  | 1 | — | 1 | 6.78e-4 · 2 | `((1.045394 * r2) + -0.043445)` |
| biquad_lp_b0 | 2.10e-3 |  | 1 | — | 1 | — | `((0.263245 * ((w * atan(w)) + 0.459556)) + -0.129593)` |
| sha_ch | 1.14e-2 |  | 0 | — | 1 | — | `((0.309397 * (min(3.286491, min(x, y)) + ((z * 1.678732) + y))) + -0.014617)` |
| bm25_term | 1.21e-2 |  | 1 | — | 2 | — | `((2.196874 * ((f / (1.466087 + f)) + exp(sin((9.770855 / dl))))) + -2.324335)` |
| spring_settle | 4.05e-2 |  | 0 | — | 3 | — | `((-1.280426 * erf(min(0.85, (2 * t)))) + 0.967527)` |
| exp_win_hi | 4.22e-2 |  | 1 | ×3.00 | 2 | — | `(1.213547 / (s + (1.194186 + (s)²)))` |
| ggx_distribution | 4.68e-2 |  | 0 | — | 1 | — | `((0.008897 * (((acos(a))² / acos(c)))²) + 0.170192)` |
| slerp_weight | 1.31e-1 |  | 0 | — | 4 | — | `((0.404083 * (((exp(th) - asin(t)) + -3.241934) + ((-(th)²) - th))) + 1.734901)` |
| sqrt_lo | 1.68e-1 |  | 1 | ×0.33 | 2 | — | `(x / ((x * 0.380445) + 0.658512))` |
| haversine_angle | 1.88e-1 |  | 0 | — | 1 | — | `((-0.554172 * min(dlon, ((lat1 * lat2) - dlon))) + 0.675209)` |
| sir_incidence | 8.52e+0 |  | 0 | — | 4 | — | `((-0.000003 * (((sqrt(\|S\|) * S) * ((beta)² * I)) * min(2.091523, (-1.60749 / sin(gamma))))) + -1.692582)` |
| log_win | 2.41e+1 |  | 1 | ×1.54 | 2 | — | `(relu((3.862253 / \|m\|)) * (max((m / m), m) - 4.575711))` |
| cobb_douglas | 4.08e+1 |  | 1 | — | 1 | — | `((51.020405 * log(max(((0.009491 * (K * L)) + 21.739516), 1e-30))) + -144.3474)` |
| midi_to_hz | 2.41e+2 |  | 0 | ×0.72 | 2 | 1.10e+4 · 9 | `((0.026614 * (exp(sqrt(\|(-1.320541 * x)\|)) - (sqrt(\|x\|) + sqrt(\|max(1.04631, x)\|)))) + 49.504015)` |

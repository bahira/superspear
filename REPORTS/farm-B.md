# Farm batch: 7 tasks × 4 seeds

- seed 1: 7/7 champions, status stopped_time, 58.1 s
- seed 2: 7/7 champions, status stopped_time, 51.9 s
- seed 3: 7/7 champions, status stopped_time, 56.9 s
- seed 4: 7/7 champions, status stopped_time, 53.7 s

| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Formula |
|---|---|---|---|---|---|---|
| kv_bytes_token | 0 | ✅ | 5 | — | 4 | `(0.001953 * (b * ((L * H) * d)))` |
| moe_gate2 | 2.09e-6 |  | 2 | — | 1 | `((-0.442579 * ((-0.022881 * (x - y)) + erf((-0.473176 * (x - y))))) + 0.500057)` |
| ppo_clip | 4.51e-3 |  | 2 | — | 1 | `((0.220305 * ((r * (3.552729 * A)) + A)) + -0.039922)` |
| bm25_term | 2.26e-2 |  | 0 | — | 1 | `((1.016599 * ((2.040274 * (f / (1.92 + \|f\|))) + 0.176302)) + -0.025965)` |
| fp8_e4m3_decode | 3.12e+0 |  | 2 | — | 3 | `((0.000189 * (((2.442654 + (e + m)))³)²) + 1.015924)` |
| sir_incidence | 6.24e+0 |  | 0 | — | 4 | `((0.001198 * (((1.875067 / gamma) * (beta * relu(S))) + ((beta + relu(I)) * ((beta * S) * beta)))) + -4.948169)` |
| cobb_douglas | 4.61e+1 |  | 1 | — | 2 | `((0.355236 * (L + (K - (-min(K, L))))) + -1.922509)` |

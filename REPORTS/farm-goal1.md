# Farm batch: 27 tasks × 12 seeds

- seed 11: 27/27 champions, status stopped_budget, 36.0 s
- seed 12: 27/27 champions, status stopped_budget, 33.7 s
- seed 13: 27/27 champions, status stopped_budget, 42.5 s
- seed 14: 27/27 champions, status stopped_time, 51.5 s
- seed 15: 27/27 champions, status stopped_budget, 44.7 s
- seed 16: 27/27 champions, status stopped_budget, 36.0 s
- seed 17: 27/27 champions, status stopped_budget, 37.0 s
- seed 18: 27/27 champions, status stopped_time, 48.6 s
- seed 19: 27/27 champions, status stopped_time, 50.5 s
- seed 20: 27/27 champions, status stopped_time, 88.6 s
- seed 21: 27/27 champions, status stopped_time, 64.2 s
- seed 22: 27/27 champions, status stopped_budget, 45.4 s

| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Fast slot (MSE · cost) | Formula |
|---|---|---|---|---|---|---|---|
| karplus_gain | 9.60e-5 |  | 2 | ×1.00 | 16 | 1.68e-3 · 2 | `((0.474951 * (decay + cos(\|w\|))) + 0.023837)` |
| adjusted_r2 | 3.00e-4 |  | 1 | — | 12 | 6.78e-4 · 2 | `((1.043666 * ((r2 + atan(n)) + atan(n))) + -3.294694)` |
| biquad_lp_b0 | 5.36e-4 |  | 1 | — | 19 | 1.83e-3 · 25 | `((0.039033 * (((w + 5.268456) * w) + (w * log(max(q, 1e-30))))) + -0.067544)` |
| airmass | 1.17e-3 |  | 1 | ×6.70 | 16 | 3.22e-3 · 6 | `((6.861104 * ((x + 5.4883) / (3.001724 + (0.177258 * (x)²)))) + 0.483671)` |
| gini | 2.46e-3 |  | 0 | ×1.50 | 18 | — | `((0.041276 * (min(min(x1, x2), x3) + min((1.5707963267948966 * min(x2, x1)), min(min(x2, x3), 2.135435)))) + -0.40995)` |
| jaro_winkler | 4.82e-3 |  | 0 | ×2.00 | 19 | — | `((0.227818 * (sqrt(\|(m + ell)\|) + sqrt(\|sqrt(\|(2.25764 * m)\|)\|))) + -0.375388)` |
| bm25_term | 1.07e-2 |  | 1 | — | 21 | — | `((-0.185347 * (2.688886 + (sqrt(\|dl\|) / (1.497218 + \|f\|)))) + 2.648346)` |
| sha_ch | 1.09e-2 |  | 0 | — | 14 | — | `((0.275738 * (min((x)², (y)²) + ((y + exp(z)) * 1.186703))) + -0.270263)` |
| rounded_box_sdf | 1.27e-2 |  | 2 | ×0.11 | 12 | 1.69e-2 · 24 | `((0.356332 * (cos(b) + ((cos(b) + 0.356577) * (x)²))) + -0.359514)` |
| ece | 1.33e-2 |  | 0 | ×1.00 | 18 | — | `((0.555578 * (relu(sqrt(\|(c2 - a2)\|)))²) + 0.145877)` |
| polyblep_saw | 1.38e-2 |  | 1 | ×0.28 | 17 | — | `((0.791318 * (((t)² * acos((t)²)) + (((t)² * acos(t)) + (t)²))) + -0.672187)` |
| spring_settle | 1.92e-2 |  | 0 | — | 19 | — | `((-1.19842 * erf(((0.799375 * t) * w))) + 1.160222)` |
| exp_win_hi | 3.81e-2 |  | 1 | ×2.63 | 18 | — | `(1.147181 / (\|s\| + (1.109629 + (s)²)))` |
| ggx_distribution | 4.97e-2 |  | 0 | — | 16 | — | `((0.037254 * ((a + -0.632275) / log(max(c, 1e-30)))) + 0.180816)` |
| haversine_angle | 5.44e-2 |  | 0 | — | 18 | — | `((-0.667441 * ((lat1 * lat2) + cos((dlon - -6.324081)))) + 1.580237)` |
| slerp_weight | 1.50e-1 |  | 0 | — | 15 | — | `((0.383913 * ((cos((t + th)) + th))³) + 0.015686)` |
| sqrt_lo | 1.78e-1 |  | 1 | ×0.33 | 19 | — | `((2.711685 * x) / (1.854028 + x))` |
| simplex_noise | 2.69e-1 |  | 0 | ×4.00 | 12 | — | `((0.016074 * (((x - 5.648456) * x) * cos(y))) + -0.022751)` |
| edit_distance | 4.94e-1 |  | 0 | ×0.60 | 11 | — | `((-0.696059 * erf((tanh(log(max(a0, 1e-30))) * log(max(b0, 1e-30))))) + 1.937204)` |
| goertzel_mag | 3.09e+0 |  | 0 | ×3.25 | 16 | — | `((0.832978 * (((0.150822 * (sN)²) + (sP)²) + (sN)²)) + 0.117474)` |
| moe_aux_loss | 3.89e+0 |  | 0 | ×1.60 | 14 | — | `((1.99319 * ((f1 * P1) + (0.252536 * E))) + -0.534513)` |
| sir_incidence | 6.19e+0 |  | 0 | — | 18 | — | `((0.007637 * (S + (((beta * I) * (S / gamma)) * (beta * 0.020985)))) + -6.280475)` |
| log_win | 2.55e+1 |  | 1 | ×2.50 | 12 | — | `relu((((m + -5.263407) - (-1.517499 * m)) / m))` |
| cobb_douglas | 3.89e+1 |  | 1 | — | 15 | — | `((0.988224 * sqrt(\|(K + (K * L))\|)) + 0.745033)` |
| midi_to_hz | 7.62e+2 |  | 0 | ×1.92 | 11 | 4.01e+3 · 6 | `((0.000229 * (((-0.003759 * (x)³) * (-0.00275 * (x)³)) + (x)³)) + 72.648582)` |
| montgomery_red | 2.00e+3 |  | 0 | ×6.67 | 18 | — | `((-0.54903 * (1.306321 - N)) + -1.584191)` |
| chacha_qr | 1.52e+18 |  | 0 | ×4.00 | 11 | — | `((0.164137 * (a * b)) + 1935648402.901149)` |

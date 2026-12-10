# Farm batch: 7 tasks × 4 seeds

- seed 1: 7/7 champions, status stopped_time, 58.4 s
- seed 2: 7/7 champions, status stopped_time, 51.9 s
- seed 3: 7/7 champions, status stopped_time, 56.4 s
- seed 4: 7/7 champions, status stopped_time, 54.3 s

| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Formula |
|---|---|---|---|---|---|---|
| wind_power_mw | 2.06e-30 | ✅ | 5 | — | 2 | `(-0.000082 * (v * ((-0.023349 * cp) * ((r * v))²)))` |
| arrhenius_lnk | 8.50e-30 | ✅ | 5 | — | 2 | `((-0.208509 * (relu((Ea / T)) * 0.576852)) + 29.933606)` |
| biquad_lp_b0 | 9.52e-4 |  | 1 | — | 1 | `((0.063263 * ((w * sqrt(\|w\|)) * sqrt(\|(-7.051009 - q)\|))) + -0.001281)` |
| sha_ch | 1.12e-2 |  | 0 | — | 2 | `((0.182725 * (((min(x, y) + z) + (y)²) + (y + (2 * z)))) + 0.013353)` |
| haversine_angle | 5.16e-2 |  | 0 | — | 3 | `((-0.816786 * min((lat2 - lat2), ((lat1 * lat2) - (sqrt(\|dlon\|) * 1.245754)))) + 0.356333)` |
| slerp_weight | 1.19e-1 |  | 0 | — | 2 | `((-1.21491 * ((t)² - ((asin(th) - th))²)) + 0.893445)` |
| dew_point | 4.51e+0 |  | 2 | — | 3 | `((0.306108 * ((T + rh) + (2 * T))) + -26.410188)` |

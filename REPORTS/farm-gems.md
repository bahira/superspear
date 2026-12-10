# Farm batch: 5 tasks × 4 seeds

- seed 1: 5/5 champions, status stopped_time, 52.1 s
- seed 2: 5/5 champions, status stopped_budget, 54.2 s
- seed 3: 5/5 champions, status stopped_time, 49.5 s
- seed 4: 5/5 champions, status stopped_budget, 22.1 s

| Task | Best MSE | Hit ≤1e-8 | Level | Speedup | Seed | Fast slot (MSE · cost) | Formula |
|---|---|---|---|---|---|---|---|
| kv_bytes_token | 0 | ✅ | 5 | — | 1 | 5.44e-29 · 4 | `(0.001953 * ((d * (L * H)) * b))` |
| distance_modulus | 1.52e-30 | ✅ | 5 | ×0.88 | 3 | 1.50e-23 · 23 | `((-0.153848 * (((log(max(x, 1e-30)) * -0.950903) + 3.304279) * 14.843117)) + 2.545618)` |
| wind_power_mw | 1.56e-30 | ✅ | 5 | — | 2 | 4.14e+0 · 5 | `(-0.000002 * ((r * (-0.893109 * (v)²)) * ((cp * v) * r)))` |
| arrhenius_lnk | 4.73e-30 | ✅ | 5 | — | 4 | 1.63e-28 · 6 | `((-0.03007 * (((Ea * 4) + T) / T)) + 29.963676)` |
| moe_gate2 | 6.85e-4 |  | 2 | — | 4 | 6.85e-4 · 23 | `((-0.346081 * atan((y - x))) + 0.500919)` |

# Standard SR head-to-head: SPEAR vs PySR

Benchmarks: 14 tasks x seeds; tiers: 500, 1000, 2000, 4000, 8000, 16000 evals.
Success = test NMSE <= 1e-3 on the held-out test split (R^2 >= 0.999).

## Feynman — feynman_II_11_28

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.40 2000:0.80 4000:0.80 8000:1.00 16000:1.00 | ▁▄▇▇██ | -4.235±0.681 | 4 |
| pysr | 500:0.00 1000:0.00 2000:0.60 4000:0.60 8000:0.80 16000:0.80 | ▁▁▅▅▇▇ | -3.641±0.696 | 1 |

## Feynman — feynman_I_27_6

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -1.685±0.092 | 6 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -1.010±0.291 | 1 |

## Feynman — feynman_I_29_16

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.644±0.318 | 4 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.093±0.031 | 1 |

## Feynman — feynman_I_8_14

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.407±0.115 | 2 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.030±0.040 | 1 |

## Korns — korns_1

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:1.00 1000:1.00 2000:1.00 4000:1.00 8000:1.00 16000:1.00 | ██████ | -32.714±0.396 | 2 |
| pysr | 500:0.40 1000:0.80 2000:1.00 4000:1.00 8000:1.00 16000:1.00 | ▄▇████ | -15.992±0.882 | 1 |

## Korns — korns_4

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.80 1000:1.00 2000:1.00 4000:1.00 8000:1.00 16000:1.00 | ▇█████ | -29.442±0.075 | 2 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.40 | ▁▁▁▁▁▄ | -4.490±6.621 | 1 |

## Nguyen — nguyen_1

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.60 | ▁▁▁▁▁▅ | -2.960±0.206 | 6 |
| pysr | 500:0.00 1000:0.20 2000:0.40 4000:0.60 8000:1.00 16000:1.00 | ▁▂▄▅██ | -25.641±7.568 | 4 |

## Nguyen — nguyen_5

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.40 1000:0.60 2000:0.60 4000:0.80 8000:0.80 16000:1.00 | ▄▅▅▇▇█ | -9.617±10.067 | 4 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.20 | ▁▁▁▁▁▂ | -2.453±0.866 (1 non-finite) | 1 |

## Nguyen — nguyen_7

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.60 1000:1.00 2000:1.00 4000:1.00 8000:1.00 16000:1.00 | ▅█████ | -4.198±0.273 | 9 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.40 8000:0.80 16000:1.00 | ▁▁▁▄▇█ | -4.404±0.422 (1 non-finite) | 1 |

## Nguyen — nguyen_9

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.20 4000:0.40 8000:0.40 16000:0.80 | ▁▁▂▄▄▇ | -3.188±0.212 | 5 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.20 16000:0.40 | ▁▁▁▁▂▄ | -10.563±11.444 | 1 |

## Vladislavleva — vlad_1

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | 0.895±0.334 | 4 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | 1.349±1.008 (1 non-finite) | 1 |

## Vladislavleva — vlad_2

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -1.088±0.346 | 8 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.374±0.211 (3 non-finite) | 1 |

## Vladislavleva — vlad_6

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.40 2000:0.40 4000:0.80 8000:1.00 16000:1.00 | ▁▄▄▇██ | -31.917±0.073 | 7 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.40 | ▁▁▁▁▁▄ | -7.150±6.966 (1 non-finite) | 1 |

## Vladislavleva — vlad_7

| engine | tier -> success rate (cumulative) | curve | log10 NMSE final (mean±std) | wall s/run |
|---|---|---|---|---|
| spear | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.762±0.247 | 10 |
| pysr | 500:0.00 1000:0.00 2000:0.00 4000:0.00 8000:0.00 16000:0.00 | ▁▁▁▁▁▁ | -0.503±0.331 (1 non-finite) | 1 |


# Backlog sweep - triage (2026-12-26)

27 issues ouvertes, ordonnees du plus rapide au plus long (estimation honnete,
pas une promesse). Critere : ce qui peut etre livre et verifie sans materiel
externe ni portage multi-jours passe d'abord.

| Rang | Issue | Effort | Pourquoi |
|---|---|---|---|
| 1 | #14 hinge basis relu(x-c) | S | une routine de fit sur des ops existants |
| 2 | #13 hat basis K=8/16 | S-M | meme solveur lstsq, balayage de K |
| 3 | #15 domaine restreint (fit masse, clip queue) | S-M | wrapper clamp + mesure |
| 4 | #16 hook distribution Qwen | S-M | hook + distribution documentee (mesure XENO) |
| 5 | #19 bornes d'intervalle pour elaguer | M | arithmetique d'intervalles + gate zero faux negatif |
| 6 | #20 lane exacte fixed-point | M-L | lane de codegen separee de l'IEEE |
| 7 | #18 Pareto 6D deploiement | M-L | objectifs moteur |
| 8 | #80 generalization gate held-out | M-L | split held-out + validation cross-runtime |
| 9 | #64 ablations cold-start + bruit | M | experiences multi-seed (temps de calcul) |
| 10 | #11 fused SiLU / BF16 SwiGLU C | L | C + AVX2 + BF16 + audit bords |
| 11 | #65 island-model + bloat | L | restructuration moteur |
| 12 | #66 objectif cost-aware | L | objectif NSGA-II |
| 13 | #21 spear-rs SIMD | L | portage Rust |
| 14 | #17 (partielle) | - | gate calibree, seuil dur = decision produit |
| 15 | #42 compression ledger | L | industrialiser |
| 16 | #45, #46, #47 codecs | L | codecs C |
| 17 | #48 worker stdin JSONL | L | infra |
| 18 | #49 MCP portage | L | integration |
| 19 | #50, #51 bindings npm/python | L | addons natifs |
| 20 | #52 sidecar llama.cpp | XL | integration externe |
| 21 | #53 entraineur C99 | XL | multi-jours |
| 22 | #55 backend CUDA | XL | multi-jours |
| 23 | #30 SSA KV | XL | multi-jours |
| 24 | #37 quant per-token | XL | multi-jours |

## Milestones de cette session

- M1 : module `basis-refit.ts` + gate `test-basis-refit.ts` (couvre #13, #14, #15, #16) - fait quand le gate passe en CI.
- M2 : bornes d'intervalle (#19) - fait quand zero faux negatif vs evaluation exhaustive.
- M3 : lane fixed-point (#20) - fait quand reference scalaire == optimise aux frontieres d'overflow.
- M4 : suite : items suivants par ordre, notes honnetes pour ce qui bloque.

# Top 50 — à prendre & implémenter depuis `bahira/xeno-2765` pour booster SuperSpear

Source : `SPEAR-FAST-SLOTS.md`, `TOP10.md`, `RAPPORT-2026-12-09.md`, arborescence du repo XENO.
Tous les chiffres sont **mesurés** côté XENO (machine 2C/4T i7-7660U, sauf mention). ✅ = déjà amorcé dans superspear.
Règle d'or XENO : **jamais de chiffre ponctuel seul — toujours des bandes** (le même benchmark 1M a donné 78.4x puis 37.5x selon la session).

## Tier 1 — Qualité de découverte (le plus gros impact)

1. **PW-linear (hat basis) refit des fast slots** — K=8/16 nœuds, erreur ÷4 par doublement de K, ~2 ops/nœud. silu : RMSE 8.6e-2 → 4.2e-3 (K=16). `benchmarks/bench_spear_refit.py`.
2. **Hinge basis (relu(x-c))** — +2 ops seulement, sigmoid 3x plus précis (2.1e-1 → 7.1e-2). Gratuit.
3. **Découverte à domaine restreint** — ajuster sur le domaine haute densité puis clipper la queue : pw8 sur [-1,1] = **34x plus précis** que sur [-6,6] (max 2.6e-3 vs 9.0e-2). `benchmarks/bench_spear_domain.py`.
4. **Hook de distribution d'activations réelles** — mesurer les vraies activations Qwen2.5 (|x| médian 0.62, p99 2.96, max 39.9) pour choisir le domaine de fit. Recette : fit sur la masse, clip sur la queue.
5. **XPv4 signature index en production** ✅ prototype (`src/lib/spear/xpv4-index.ts`, `scripts/xpv4-index-demo.mjs`) — 65.0x moins de dot products à 5% de bruit, SCORE_EXACT=true. À passer du proto au moteur : gate zéro faux négatif vs évaluation exhaustive.
6. **XPv4 mmap** — `benchmarks/bench_xpv4_mmap.c` : index sur disque, 314x de réduction RAM. Débloque les 8M+ (actuellement RAM-bound).
7. **Métriques downstream déterministes** — top-1 agreement + max relative logit error comme gates de promotion d'un fast slot (0.612 → 0.913 avec pw8 ; logit err 4.05e-1 → 1.62e-1).
8. **Pareto de déploiement** — vector (erreur, coût-instructions, latence, taille-code, pression-registres, trafic-mémoire) au lieu de (erreur, taille) seul. Déjà planifié dans `docs/CODEX-INTEGRATION.md` §3.
9. **Bornes d'intervalles conservatrices** — élagage de candidats par propagation d'intervalles (arrondi sortant) ; unknown = garder. Gate : zéro faux négatif. CODEX-INTEGRATION §1.
10. **Lane exacte (entiers/fixed-point Q-format)** — arithmétique exacte optionnelle pour sous-problèmes entiers, IEEE FP séparé. CODEX-INTEGRATION §2.

## Tier 2 — Kernels fusionnés & perf CPU

11. **Suite AVX2+FMA des 9 fast slots** ✅ mesurée côté XENO (`benchmarks/bench_superspear_fast_avx2.c`) : 35x–250x vs libm scalaire (silu 61.9x, gelu 151.8x, mish 250.6x). À porter dans l'exporteur C99/spear-rs.
12. **silu.pw8 branchless (9 nœuds, [-4,4] + queue linéaire)** — 11.29x vs libm, RMSE 2.9e-2 : meilleur point précision/vitesse.
13. **DLL C/AVX2 fusionnée dans le modèle (ctypes)** — tue la pénalité d'allocation torch : in-model 0.66x (multi-op Python) → **2.75x** (pw8 fusionné). `benchmarks/xeno_spear_act.c` + `bench_spear_pw_llm.py`.
14. **Règle d'or : toujours fusionner en C, jamais en multi-op Python** — la leçon int8 : le gain vient du noyau C, pas de l'expression.
15. **int8 8b GEMV** — `benchmarks/xeno_int8_gemv.c` : 1.56x génération, top-1 0.867 seul.
16. **Per-channel activation equalization** — top-1 0.903 → **0.951** (8bsh), PPL +1.9%.
17. **Quantization asymétrique per-token x** — levier encore ouvert côté XENO.
18. **Garder lm_head en fp32** — +0.019 top-1 (0.922), au prix d'une génération 1.69x → 1.09x.
19. **Chemin VNNI derrière `#ifdef`** — absent sur Kaby Lake, présent sur tout CPU moderne ; fallback AVX2 testé.
20. **Combo int8+RMSNorm+SwiGLU pw8** — **2.46x génération / 1.70x prefill** sur Qwen2.5-0.5B CPU bas de gamme, génération cohérente (vs combo_fast qui dérive au 1er mot). `benchmarks/bench_qwen05b_lowend.py`.
21. **RMSNorm AVX2 fusionné** — `_mm256_rsqrt_ps` + 1 Newton-Raphson, 49 modules, logit err 2.6e-6.

## Tier 3 — KV cache & retrieval

22. **Éviction KV `4.5*S + A + R`** — bat H2O : **+1.69 pts** (keep=128) / **+2.77 pts** (keep=256) sur KV Qwen2.5 réel, évaluation strictement causale. `real-kv-validation/bench_spear_kv_evict.py`.
23. **Harness de validation KV réel** — extraire les vraies couches KV (npz), évaluer sur queries futures, mesurer la masse d'attention retenue.
24. **KV sparse SSA Top-4%** — 7.54x plus rapide que dense à 71.9% RAM (Huginn 32-loop).
25. **XPv4 à l'échelle** — 1M : 0.129 ms (1085x) ; 4.19M : 0.74 ms (3863x) ; mais 24k = 1.0x. Le x200 n'existe qu'au million.
26. **Softmax exact via Dinkelbach + dual bounds** — prototype `benchmarks/xeno_softmax_dinkelbach.c`, non mesuré : à construire.
27. **Recherche exacte privée** — rotation orthogonale secrète : préserve tous les produits scalaires et bornes, le serveur ne voit jamais la requête brute. Bon marché à vérifier.

## Tier 4 — Compression & ledger

28. **Compression ledger XENO** ✅ scripté (`scripts/xeno-ledger.mjs`) : 91/91 fichiers bit-exact (sha256), 2.95 MB → 114 KB (**3.88%**) vs deflate-9 4.59% → **1.18x plus petit**.
29. **XENO BF16 lossless** — bit-exact `memcmp==0` sur 290/290 tenseurs réels Qwen2.5 ; 66.4% stockage / 72.5% RAM ; Qwen4-35B : 113.65 → 75.38 GB.
30. **Encodage 186–340x plus rapide que lzma-9** pour un meilleur ratio (66.40% vs 70.34%).
31. **Block-context modelling des plans int8** — le plancher 91.7% est le prochain vrai levier (int8 quasi incompressible).
32. **Split mag|sign contextuel** — ~0.24 pt, confirmé sur deux tranches.
33. **tANS 10-bit** — 66.07% mais décodage ~2x plus lent : perte pour l'instant, à retester.
34. **Conteneur `.xnt`** — chargement sans écrire de safetensors (0 B disque), 2.2x plus rapide ; adopter alignement 4 KiB + sha256-on-reuse.
35. **Protocole worker stdin JSON Lines** — language-agnostic, comme leur runtime.

## Tier 5 — Benchmarks & reproductibilité (le plus sous-estimé)

36. **Harness à médianes** — `benchmarks/bench_all.ps1` : 10 benches clés, médianes, upload épinglé sur Idle. Les timings swingent 1.3–2x selon la charge machine.
37. **Scripts de repro** — pattern `bench_repro.ps1` / `bench_repro.sh` : commande + protocole dans le repo.
38. **Discipline RESULTS.md** — chaque bench écrit un fichier de résultats ; séparer (M) mesuré aujourd'hui vs (D) documenté non re-mesuré.
39. **Bands-only claims** — jamais de x200 ponctuel ; citer la bande [37.5x, 104x] selon N et batching.
40. **Tableau « ce qui ne marche pas »** — mode 0x07 = 0.24–0.58x (outil RAM pas vitesse), layer-skip = 0.25x, .xnt = aucun effet sur la génération. À reproduire dans les honesty notes superspear.
41. **Robustness suite** — pattern `robustness_safetensors.py` / `merge_robustness.py` pour les exports (fichiers corrompus, shards manquants).
42. **Manifeste signé par export** — ledger ID, hash AST, backend, flags compilateur, cible, contrat numérique, hash corpus. Les hashes prouvent l'identité, pas la correction.
43. **Vérificateur Freivalds** — spot-checks modulaires randomisés pour kernels matriciels entiers, avec borne de probabilité de raté déclarée.

## Tier 6 — Intégrations & distribution

44. **Serveur MCP** — `bindings/mcp/server.mjs` + `integrations/mcp/server.js` : portage direct sur le MCP stdio superspear (`src/mcp/`).
45. **Bindings npm natifs** — `bindings/npm` (addon.c + install.js) : pattern pour un binding natif spear-rs.
46. **Bindings Python** — `bindings/python/xenocodec` (torch_v3, cli) : pattern pour l'export PyTorch superspear.
47. **Sidecar llama.cpp** — moins intrusif que le patch GGML, survit aux bumps upstream (leçon PHOTON Rebuilt). `integrations/llama.cpp/`.
48. **Entraîneur pur C99** — 2304 tok/s sans PyTorch (`benchmarks/train_c_lm.c`) : pattern pour un trainer embarqué.
49. **Self-speculation prompt-lookup** — 1.83–4.74x avec +0 B de mémoire ; 1.85x sur vrai Qwen2.5-0.5B (95% acceptation).
50. **CUDA** — 6 kernels, T4 : 320–334 GB/s effectifs (2.5–3.6x vs brut) ; `core/cuda/` comme base pour un backend GPU superspear.

## Ordre d'attaque suggéré (Pareto)

| Sprint | Items | Pourquoi |
|---|---|---|
| S1 | 1, 2, 3, 4, 7 | Précision des fast slots : le levier mesuré le plus fort (34x), coût faible (refit lstsq) |
| S2 | 11, 12, 13, 14 | Kernels fusionnés : 25–250x bare-op, in-model 2.75x |
| S3 | 5, 6, 9 | XPv4 en production + bornes d'intervalles : accélérer la recherche elle-même |
| S4 | 22, 23 | KV eviction : beat H2O sur données réelles, différenciant |
| S5 | 36, 37, 38, 39 | Harness médian + discipline results : rendre tout le reste crédible |
| S6 | 15–21 | Stack int8/RMSNorm/SwiGLU complet |
| S7 | 28–35, 44–50 | Compression, intégrations, distribution |

## Ce qu'il ne faut PAS copier

- Les ratios single-session (bandes uniquement).
- Les gains bare-op vendus comme gains in-model (0.66x in-model vs 2.4x bare-op).
- Le mode 0x07 comme accélérateur (c'est un outil RAM).
- Les claims Codex v4.0 non re-mesurés (statut « reported claims » jusqu'à reproduction).

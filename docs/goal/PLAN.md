# GOAL - "fais tout ce que tu peux" (2026-12-26)

## Objectif

Faire avancer 6 issues ouvertes de bahira/superspear, chacune jusqu'à son critère
de fini honnête : #73 (discover MCP non-bloquant), #25 (index XPv4 en production +
gate adversarial), #63 (optimiseur de constantes LM), #21 (suite AVX2 des 9 fast
slots dans l'exporteur C99), #30 (SSA KV) et #37 (quantization asymétrique
per-token). Les deux dernières vivent dans XENO-2765 (C) : si un vrai portage n'est
pas livrable dans cette session, le livrable est une note de faisabilité vérifiée,
jamais une fermeture d'issue sans preuve.

## Jalons

| # | Jalon | Critère de fini | Type |
|---|-------|-----------------|------|
| M1 | #73 discover non-bloquant | job async discover dans le MCP (submit/poll) + progression + `run_benchmark` réel, test vert | quick win |
| M2 | #25 XPv4 index en production | index importé par le moteur + gate zéro-faux-négatifs (corpus déterministe + adversarial) dans la CI | quick win |
| M3 | #63 constantes LM | optimiseur gradient/LM (ou multi-start adaptatif) branché dans `refineConstants`, MSE non dégradé sur les tâches à mur de constantes (gemv4, huber_loss) | moyen |
| M4 | #21 suite AVX2 | 8 slots LLM + silu.pw8 émis en AVX2+FMA par l'exporteur C99, équivalence vérifiée vs scalaire | moyen |
| M5 | #30 SSA KV | soit un portage mesuré, soit une note de faisabilité avec preuves (où vit l'expérience, ce qui manque) | long |
| M6 | #37 quant per-token asym | idem M5 (C dans XENO-2765) | long |
| M7 | Clôture | docs à jour (`test-docs-numbers`), CI verte, table finale | quick win |

Ordre d'exécution : M1 -> M2 -> M3 -> M4 -> M5/M6 -> M7.

## Journal

- 2026-12-26 - plan écrit. Branche `perf/objective-search-and-fast-slots` (PR #84),
  point de départ `1475f1d`, CI verte.
- M1 #73 - livré : hook `onGeneration` dans `evolve`, notifications MCP
  `notifications/progress` pendant `discover` (vérifié par stdio : 20 notifications
  avant le résultat), `run_benchmark` réel = job enfant `scripts/run-farm.ts` +
  outils `run_benchmark_status` / `run_benchmark_cancel` (vérifié : job complet
  exit 0, ledger inchangé), test `scripts/test-mcp-async.js` dans la CI.
- M2 #25 - livré : `Xpv4Index.searchK` exact (top-k), glue de production
  `src/lib/spear/kernel-index.ts` utilisée par `discover` (`nearest_known_kernel`)
  et `get_kernel` (`similar_kernels`), gate `scripts/test-xpv4-index-gate.ts` :
  **0 faux négatif** sur corpus déterministe + adversarial + 143 kernels réels,
  pour k=1,3,8. Fraction ouverte reportée telle quelle : 1,56 % (population
  groupée type GP) à 100 % (signatures i.i.d.) - pas de claim sublinéaire.
- M3 #63 - livré : `refineConstants` v2 (classement par sensibilité, pas
  parabolique borné, multi-start déterministe, polish échelle fine). Comparaison
  honnête `scripts/test-constant-refit.ts` sur les 129 champions à constantes :
  **44 gains / 79 égalités / 6 pertes**, somme des scores 1,640e24 -> 3,848e23.
- M4 #21 - livré : suite AVX2+FMA des 8 fast slots LLM + silu.pw8 vérifiée via
  l'émetteur générique (`scripts/test-fast-avx2-suite.ts`) : intrinsics réellement
  actifs (-mavx2 -mfma), AVX2 == scalaire (max 4,8e-7), AVX2 == JS (rel 4,4e-7) ;
  `export-c99 --simd` ajouté. `spear-rs` reste scalaire (documenté, pas simulé).
- M5 #30 - bloqué : note vérifiée `docs/goal/m30-ssa-kv.md` (l'expérience SSA
  existe dans le bench frontière, aucun SSA dans le chemin KV de production).
- M6 #37 - bloqué : note vérifiée `docs/goal/m37-per-token-quant.md` (`quant7`
  est symétrique par token ; aucun zero-point per-token nulle part).
- M7 - clôture : tests relancés, table finale ci-dessous.
- 2026-12-26 (suite) - #34 fermé (politique bands-only appliquée à PAPER/LAUNCH_POST/
  RESEARCH-REFERENCE, milestone 8 fermé). #17 : gate downstream implémentée
  (`src/lib/spear/fast-gates.ts` : top-1 proxy pairwise + erreur relative max) et
  calibrée sur les slots réels (50 passent / 41 rejetés à 0.9) - imposer le seuil
  dur rejetterait 40 % de slots déjà validés, donc décision produit documentée,
  issue laissée ouverte. Branche PR #84 resynchronisée avec `main` (5 commits de
  retard, conflit généré résolu par régénération, `9eab142`).

## Table finale

| Jalon | Statut | Vérifié | Risque résiduel |
|---|---|---|---|
| M1 #73 discover non-bloquant | ✅ superspear | test stdio : 20 progress, job benchmark complet exit 0, ledger inchangé | progress best-effort côté spear-rs (pas de hook par génération) ; jobs en mémoire (perdus au restart) |
| M2 #25 XPv4 en production | ✅ superspear | gate 0 faux négatif (déterministe, adversarial, ledger 143) k=1,3,8 | borne lâche sur signatures i.i.d. (100 % ouvert) - reporté, pas caché |
| M3 #63 constantes | ✅ superspear | 129 champions : 44 gains / 79 égalités / 6 pertes, total /4,3 | quelques optima locaux pires (max 2x) ; le test borne, n'élimine pas |
| M4 #21 suite AVX2 | ✅ C99 | 9 kernels AVX2==scalaire==JS, intrinsics actifs | spear-rs sans SIMD ; pas de bench wall-clock dans la CI (parité seulement) |
| M5 #30 SSA KV | ⛔ bloqué | note de faisabilité avec preuves (bench frontière 7,54x, chemin KV sans SSA) | nécessite un portage C multi-jours dans XENO-2765 |
| M6 #37 quant asym | ⛔ bloqué | note de faisabilité (quant7 symétrique, aucun zero-point trouvé) | idem : C de production + harness de mesure |
| M7 Clôture | ✅ | typecheck, tests MCP, gates, refit, AVX2, docs | CI GitHub reste l'autorité (matrice complète non exécutable localement) |

## Décisions

- Aucune issue fermée sans preuve exécutée (test, gate, mesure) dans ce fichier.
- Un seul agent implémente à la fois : les subagents sont read-only et rendent des
  notes dans `docs/goal/`, pour éviter les conflits d'écriture sur la branche.
- Push vers la branche de PR #84 uniquement (approbation déjà donnée dans la
  session) ; aucun merge ni nouvelle PR sans accord explicite.


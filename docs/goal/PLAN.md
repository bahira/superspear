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

## Décisions

- Aucune issue fermée sans preuve exécutée (test, gate, mesure) dans ce fichier.
- Un seul agent implémente à la fois : les subagents sont read-only et rendent des
  notes dans `docs/goal/`, pour éviter les conflits d'écriture sur la branche.
- Push vers la branche de PR #84 uniquement (approbation déjà donnée dans la
  session) ; aucun merge ni nouvelle PR sans accord explicite.

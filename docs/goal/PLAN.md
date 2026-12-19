# GOAL - continue jusqu'à 7h (2026-12-19 04:06 → 07:00)

## Objectif

Continuer à améliorer superspear de façon autonome jusqu'à 07:00 : renforcer le ledger
(niveaux des tâches faibles, fast slots manquants ou inutiles, violations OOD), livrer des
quick wins de la roadmap TOP100 si le temps le permet, et laisser le repo vert à chaque
étape (audits + CI). Le push reste autorisé dans cette session : l'utilisateur l'a exigé
explicitement plus tôt ("je veux que tu commit ; push") et "continue go" prolonge ce
mandat ; le package npm n'est jamais publié.

État de départ (vérifié) : commit `6d502d6`, arbre propre, 143 kernels au ledger,
77 fast slots, CI verte.

## Jalons

| # | Jalon | Critère de fini | Type |
|---|-------|-----------------|------|
| M1 | Inventaire des faiblesses | `docs/goal/inventory.md` : tâches L0-L2, sans fast slot, warnings d'audit (ood, fast-slot-pointless, low-r2) | quick win |
| M2 | Round de farm profond 1 | farm multi-seed + promotion sur les plus faibles ; `audit-champions --strict` exit 0 ; ledger ≥ état actuel ; poussé | long |
| M3 | Round de farm ALU-only (fast slots) | `SPEAR_ALU_ONLY=1` farm sur les tâches sans fast slot ; slots ajoutés seulement s'ils passent l'audit ; poussé | long |
| M4 | TOP100 quick wins | 1-3 items S de `docs/TOP100.md` implémentés + testés + commits | moyen |
| M5 | Clôture | suite d'audits verte, compteurs du site à jour, table finale dans ce fichier | quick win |

## Journal

- 04:06 - plan écrit ; démarrage M1 (inventaire) + survey TOP100 en subagent parallèle.
- 04:12 - M1 terminé (`docs/goal/inventory.md`) ; issue de suivi : #82 ; farm round 1 lancé
  (27 tâches L0-L1, seeds 11-22, budget 3000, `REPORTS/farm-goal1.md`).
- 04:30 - M4 partiel : #23 (smoke MCP dans la CI + fix dérive de version) et #21
  (`bench_repro.ps1/.sh`) livrés et vérifiés. Survey TOP100 : `docs/goal/top100-survey.md`
  (5 quick wins ; #9, #12, #13, #15, #17, #18, #19, #22, #24, #49, #50, #74, #96 déjà faits).
- 05:00 - M4 : #48 (suite de robustesse de l'exporteur C99, 8 checks, dans la CI) puis
  #42 (manifest signé par hash d'AST + backend/cible/flags/contrat, 10 checks).
- 04:35 - M2 round 1 promu (20 promotions, 2 fast slots) ; poussé `9c8da52`.
- 04:42 - M3 fait : farm ALU-only sur les 66 tâches sans fast slot → 11 slots de plus
  (90 au total, 86 strictement moins chers) ; poussé `2c2df95`.
- Ensuite : M2 round 2 sur les L0-L2 restants, puis M5.
- 05:35 - M2 round 2 promu (8 promotions) ; poussé `c66aca8`. Fast slots 89
  (86 strictement moins chers), parité 143/143, package smoke 701/701, toPython OK.
- M5 en cours : `test-c99-export.ts` (gate du manifest #42) en vérification finale.
- 04:54 - audit d'export complet local sur 143 tâches : exit 0. M4 à 5/5 quick wins
  (#21, #23, #42, #48, #2 - slacks certifiés persistés au ledger + meta du package).
  CI en cours sur `53f6c03` et `a93afb2`.

## Table finale (M5)

| Jalon | Statut | Vérifié | Risque résiduel |
|---|---|---|---|
| M1 Inventaire | ✅ | re-dérivé du ledger au commit 6d502d6 | instantané à un instant donné |
| M2 Farm profond | ✅ | 2 rounds multi-seed, 28 promotions, `audit-champions --strict` exit 0 à chaque push | qualité L0-L2 restante sur des tâches difficiles (DP, bitwise) |
| M3 ALU-only | ✅ | +11 fast slots, audit exit 0 | certains slots peu précis (métrique fast élevée) |
| M4 TOP100 | ✅ | 5 quick wins, chacun avec son test | #2 ne remonte les slacks qu'à la prochaine promotion des tâches certifiées |
| M5 Clôture | ✅ | audit export complet local 143/143 (exit 0), parité 143/143, package smoke 701/701, toPython OK, CI verte sur `a93afb2` | le lottery de l'audit export reste (voir recommandation) |

## Post-clôture

- 05:10 - Recommandation appliquée : `export-audit.ts` n'exécute plus de grounded loop ;
  il audite directement les ASTs du ledger. Deux runs consécutifs donnent 143 lignes
  identiques (0 divergence) et exit 0. L'audit est déterministe et vérifie ce qui ship.

## Recommandation (hors GOAL)

`export-audit.ts` audite un snapshot de recherche frais (seed 9999) et non le champion
du ledger : chaque farm peut faire apparaître un nouveau champion quasi-pôle/kink et
casser la CI - la table de budgets documente les cas au fil de l'eau (17 entrées).
Auditer l'AST du ledger rendrait l'audit déterministe et représentatif de ce qui ship.

## Décisions

- Un seul issue GitHub de suivi au lieu d'un par jalon : moins de bruit sur le repo
  public, même fonction de tracking (commentaires de progression par jalon).
- Aucune promotion sans ré-évaluation depuis l'AST exact (promote-farm) ni sans audit.

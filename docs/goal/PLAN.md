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

## Décisions

- Un seul issue GitHub de suivi au lieu d'un par jalon : moins de bruit sur le repo
  public, même fonction de tracking (commentaires de progression par jalon).
- Aucune promotion sans ré-évaluation depuis l'AST exact (promote-farm) ni sans audit.

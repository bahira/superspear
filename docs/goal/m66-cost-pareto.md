# #66 - Pareto cost-aware

## LivrÃ© (testÃ©)

- `ObjectiveVector` gagne un 3e objectif optionnel `cost` (plus petit = mieux).
  Absent, la dominance reste exactement la rÃ¨gle historique 2D - aucun
  changement de comportement par dÃ©faut.
- `dominates` et `nonDominatedSort` comparent `cost` seulement quand LES DEUX
  individus en portent un (un vecteur sans cost garde la rÃ¨gle 2D).
- `crowdingDistance` ajoute la dimension cost uniquement si tout le front en a
  un.
- Gate `scripts/test-pareto-k.ts` (dans la CI) : 25 ensembles 2D et 25
  ensembles 3D comparÃ©s au tri par force brute, rÃ¨gle mixte vÃ©rifiÃ©e,
  crowding intÃ©rieur modifiÃ© par la 3e dimension (2.000 -> 3.000), et sur les
  143 kernels du ledger le premier front passe de 1 Ã  1 (le champion domine).

## Pas encore fait : la boucle ne pousse pas encore cost

`selectFitness` dans `loop.ts` construit encore `{fitness, size}`. Y ajouter
`cost` change la dynamique de recherche et donc tous les rÃ©sultats du ledger :
c'est un opt-in Ã  valider (islands=1 vs cost-aware, mÃªmes seeds) avant de
toucher au ledger. Le mÃ©canisme, lui, est prÃªt et testÃ©.

## Câblage loop (2026-12-26)

`GroundedLoopOptions.costObjective` (défaut false) ajoute `cost: estimateCost(ind)`
au vecteur d'objectifs NSGA-II. A/B mêmes seeds (cold start, silu+sigmoid,
2 seeds, budget 40) :

| config | silu | sigmoid MSE médiane |
|---|---|---|
| sans (défaut) | 2/2 | 8.96e-5 |
| cost-objective | 2/2 | 1.02e-4 |
| islands=2 + cost-objective | 2/2 | 1.16e-4 |

Verdict : la MSE se dégrade légèrement (attendu : on paie le coût contre la
précision) et ce harnais ne mesure pas le gain de coût - donc rien ne justifie
d'activer l'objectif par défaut sur ces chiffres.

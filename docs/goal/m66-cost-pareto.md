# #66 - Pareto cost-aware

## Livré (testé)

- `ObjectiveVector` gagne un 3e objectif optionnel `cost` (plus petit = mieux).
  Absent, la dominance reste exactement la règle historique 2D - aucun
  changement de comportement par défaut.
- `dominates` et `nonDominatedSort` comparent `cost` seulement quand LES DEUX
  individus en portent un (un vecteur sans cost garde la règle 2D).
- `crowdingDistance` ajoute la dimension cost uniquement si tout le front en a
  un.
- Gate `scripts/test-pareto-k.ts` (dans la CI) : 25 ensembles 2D et 25
  ensembles 3D comparés au tri par force brute, règle mixte vérifiée,
  crowding intérieur modifié par la 3e dimension (2.000 -> 3.000), et sur les
  143 kernels du ledger le premier front passe de 1 à 1 (le champion domine).

## Pas encore fait : la boucle ne pousse pas encore cost

`selectFitness` dans `loop.ts` construit encore `{fitness, size}`. Y ajouter
`cost` change la dynamique de recherche et donc tous les résultats du ledger :
c'est un opt-in à valider (islands=1 vs cost-aware, mêmes seeds) avant de
toucher au ledger. Le mécanisme, lui, est prêt et testé.

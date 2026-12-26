# #65 - island model + parsimony bloat control

## Livré (testé)

- `src/lib/spear/island.ts` :
  - `partition(pop, k)` - anneau de k islands, round-robin par rang,
    déterministe, tailles à ±1 près.
  - `migrate(islands, count, better)` - migration en anneau : chaque island
    envoie ses `count` meilleurs à la suivante ; les `count` pires du receveur
    sont remplacés, les tailles sont préservées et l'élite locale n'est jamais
    perdue contre un moins bon.
  - `parsimonySelect(candidates, n, metric, size, maxSize)` - tri
    lexicographique (metric, size) puis plafond de taille dur ; les candidats
    hors plafond sont comptés, jamais jetés en silence.
  - `diversity(pop, key)` - nombre de formes distinctes.
- Gate `scripts/test-island-gate.ts` (dans la CI) : partition (23 individus,
  4 islands, tailles 6,6,6,5), migration (tailles préservées, meilleur conservé,
  direction en anneau, déterminisme, count=0 et 1 island = identité),
  parsimonie (à métrique égale le plus petit gagne ; plafond 10 -> 2 gardés,
  2 comptés), diversité, et sur les 143 champions du ledger : la migration ne
  perd pas le meilleur global.

## Pas encore fait : câblage dans le loop

`loop.ts` garde sa dynamique actuelle (population unique + pénalité de taille
dans `selectFitness`). C'est volontaire : le ledger entier est bâti sur ces
dynamiques, et un passage aux islands change chaque résultat de recherche.
Le câblage doit être un opt-in (`islands > 1`), validé par une course
islands=2 contre islands=1 sur les mêmes seeds avant tout changement de ledger.

## Mesure prévue

`bench-multiseed.ts --tasks=... --seeds=...` avec islands=1 vs 2 : diversité de
population, taux de solve, et variance inter-seeds. Sans ces chiffres, aucune
classe de gain n'est revendiquée.

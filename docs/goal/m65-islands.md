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

## C�blage loop (2026-12-26)

`GroundedLoopOptions` gagne `islands`, `islandInterval`, `islandCount`
(d�fauts : 1, 8, 2 - donc comportement historique bit-�-bit quand islands=1).
La migration est un �change en anneau des meilleurs/pires par island, les slots
ne bougent pas (le r�gime dual A/B garde ses index), l'�lite n'est jamais migr�e.

A/B m�mes seeds (cold start, silu+sigmoid, 2 seeds, budget 40) :

| config | silu | sigmoid MSE m�diane |
|---|---|---|
| islands=1 (d�faut) | 2/2 | 8.96e-5 |
| islands=2 | 2/2 | 8.93e-5 |

Verdict : neutre sur cet �chantillon. Aucun gain d�montr� - ne pas activer par
d�faut sans une course plus large (plus de seeds, budget plus grand).

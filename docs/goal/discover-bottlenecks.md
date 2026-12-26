# Goulots de `discover` / benchmark - profil et actions

Mesures du 2026-12-26 sur cette machine (CPU x86-64, Node 24, tsx 4.23).
Profil CPU : `node --cpu-prof --import tsx scripts/bench-multiseed.ts --tasks=silu --seeds=1 --budget=60`.
Temps mural : une course silu budget 60 (bande, machine unique).

## Avant

| Part du temps | Fonction |
|---|---|
| 12.9 % | `loadBootstrapSeeds` (tasks/shared.ts) |
| 8.0 % + 7.0 % | `readFileUtf8` + `readFileSync` (lecture disque) |
| 10.0 % | `isConst` |
| 7.0 % | `evaluateNode` |
| 6.5 % | `roundConst` |
| 4.1 % | `canonicalKey` |

Cause : `loadBootstrapSeeds` relisait et re-parsait le ledger complet (~3 Mo,
JSON.parse) **à chaque construction de tâche**, soit 143 lectures par run de
recherche. ~28 % du temps partait en I/O.

## Correction

`src/lib/spear/tasks/shared.ts` : le ledger est parsé une fois par chemin
(cache mémoïsé, clé = chemin pour respecter `SPEAR_LEDGER`), comportement
identique.

Vérification (même seed, même budget, cold start) :

| | avant | après |
|---|---|---|
| sigmoid seed 1, MSE | 4.17e-5 | 4.17e-5 (identique) |
| silu budget 60, temps mural | 5.6 s | 3.4-4.2 s (bande) |

## Après

| Part du temps | Fonction |
|---|---|
| 13.1 % | `isConst` |
| 11.0 % | `evaluateNode` |
| 7.6 % | `roundConst` |
| 5.9 % | `canonicalKey` |
| 2.6 % | GC |

Plus aucune lecture disque dans le top. Les goulots restants sont des
parcours d'AST (bookkeeping) : ils s'optimiseraient par mémoïsation/cache de
clés canoniques, pas par une approximation.

## `discover` sur le moteur lui-même

`discover` (MCP spear-kernels, 60 générations, 400 points, domaine [-3,3])
sur `erf(x)` : formule trouvée `erf(x)`, coût 20 = coût cible, speedup 1.0,
MSE 0, R² holdout 1. Verdict : l'ensemble d'ops du moteur contient déjà la
forme optimale ; aucune version plus rapide n'existe pour cette cible.

Conclusion honnête : `discover` est l'outil des **noyaux numériques**
(activations, fonctions spéciales) ; les goulots du pipeline de découverte
(I/O, isConst, roundConst, canonicalKey) ne sont pas des fonctions
approximables - la bonne réponse y est du cache et de la mémoïsation, et le
gain mesuré vient de là.

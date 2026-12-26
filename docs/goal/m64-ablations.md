# #64 - ablations cold-start + bruit de dataset

Mesures du 2026-12-26, `bench-multiseed.ts` (2 seeds, budget 40, seuil de hit
MSE <= 1e-8). Echantillon volontairement petit : c'est une direction, pas un
taux de solve stable.

| tache | config | succes | MSE mediane |
|---|---|---|---|
| silu | chaud, data par defaut | 2/2 | 0 |
| silu | **cold start** | 2/2 | 0 |
| sigmoid | chaud, data par defaut | 2/2 | 0 |
| sigmoid | **cold start** | **0/2** | 8.96e-5 |
| sigmoid | chaud, DATASET_SEED=12345 | 2/2 | 0 |
| damped_oscillation | chaud, data par defaut | 2/2 | 0 |
| damped_oscillation | chaud, DATASET_SEED=12345 | 2/2 | 0 |
| damped_oscillation | **cold + DATASET_SEED=12345** | **0/2** | 1.14e-1 |

## Lecture

- **Cold start** (aucun seed loi exacte ni bootstrap inter-taches, via
  `SPEAR_COLD_START=1`) fait chuter sigmoid de 2/2 a 0/2 et
  damped_oscillation a 0/2 : une partie du taux de solve vient du seeding,
  pas de la recherche seule.
- **Le bruit de dataset seul** (`--dataset-seed`) ne deplace pas ces taches :
  elles sont dominees par la loi exacte, pas par le bruit.
- silu resout meme en cold start : sa forme est dans le pool de motifs de base.

## Code

- `SPEAR_COLD_START=1` : `src/lib/spear/tasks/factories.ts` retire les seeds
  `EXACT_LAWS` et `loadBootstrapSeeds` de la population initiale.
- `bench-multiseed.ts --cold-start --dataset-seed=N` : les deux leviers,
  traces dans l'entete du rapport.

## Limite

2 seeds x 1 budget : ne pas citer ces chiffres comme des taux de solve. Le
protocole complet (plus de seeds, budget plus grand) est le meme script.

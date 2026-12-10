# Rapport: les meilleures trouvailles du premier farm des nouveaux domaines

21 tâches des nouveaux domaines farmées, 4 seeds chacune (farms A/B/C, 45 s par seed,
budget 1200 plafonné par le temps). Chaque formule est celle du champion du run, pas
une entrée ledger : rien n'est déployé.

## Vérification

Chaque formule imprimée a été **re-parsée depuis son texte** puis re-scorée sur le
dataset de sa tâche. Deux chiffres par tâche :

- **MSE du run** : le chiffre annoncé par le loop (AST en mémoire, pleine précision).
- **MSE du texte** : recalcul depuis la formule imprimée (constantes arrondies à 6
  décimales par le formateur).

Les deux diffèrent quand la formule est très sensible aux constantes (polynômes de
degré élevé, exponentielles). C'est une limite du TEXTE, pas du run : l'AST exact est la
vraie trouvaille. Je classe ci-dessous d'abord par robustesse (texte ≈ run), puis je
signale les meilleurs résultats bruts.

## Classement (le plus robuste d'abord)

| Rang | Tâche | MSE run | MSE texte | Formule trouvée |
|---|---|---|---|---|
| 1 | `moe_gate2` | 2.09e-6 | 2.09e-6 | `-0.442579 * (-0.022881*(x-y) + erf(-0.473176*(x-y))) + 0.500057` |
| 2 | `alpha_bar_cosine` | 2.31e-5 | 2.31e-5 | `-2.027548 * (erf(x) * sin(x)/x)² + 0.997966` |
| 3 | `elo_expectation` | 2.73e-4 | 2.73e-4 | `-0.000504 * ((x + log(max(3.053546+x,1e-30))) + (x + log(max(x³,1e-30)))) + 0.470414` |
| 4 | `adjusted_r2` | 6.78e-4 | 6.78e-4 | `1.045394*r2 - 0.043445` |
| 5 | `biquad_lp_b0` | 9.52e-4 | 9.52e-4 | `0.063263 * ((w*sqrt(\|w\|)) * sqrt(\|(-7.051009-q)\|)) - 0.001281` |
| 6 | `ppo_clip` | 4.51e-3 | 4.51e-3 | `0.220305 * (r*(3.552729*A) + A) - 0.039922` |
| 7 | `sha_ch` | 1.12e-2 | 1.12e-2 | `0.182725 * (min(x,y) + z + y² + y + 2z) + 0.013353` |
| 8 | `spring_settle` | 1.86e-2 | 1.86e-2 | `-0.994206 * (tanh(t*w)² + 0.049086) + 0.988204` |
| 9 | `bm25_term` | 2.26e-2 | 2.26e-2 | `1.016599 * (2.040274*f/(1.92+\|f\|) + 0.176302) - 0.025965` |
| 10 | `ggx_distribution` | 5.08e-2 | 5.08e-2 | `0.005612 * (((c*0.955131)/acos(c))/acos(c))/sin(a) + 0.174816` |
| 11 | `haversine_angle` | 5.16e-2 | 5.16e-2 | `-0.816786 * min(lat2-lat2, lat1*lat2 - sqrt(\|dlon\|)*1.245754) + 0.356333` |
| 12 | `slerp_weight` | 1.19e-1 | 1.19e-1 | `-1.21491 * (t² - (asin(th)-th)²) + 0.893445` |
| 13 | `dew_point` | 4.51 | 4.51 | `0.306108 * (T + rh + 2T) - 26.410188` |
| 14 | `cobb_douglas` | 46.1 | 46.1 | `0.355236 * (L + K - (-min(K,L))) - 1.922509` |
| 15 | `sir_incidence` | 6.24 | 6.24 | `0.001198 * ((1.875067/γ)*(β·relu(S)) + (β+relu(I))·(β·S)·β) - 4.948169` |
| 16 | `fp8_e4m3_decode` | 3.12 | 3.13 | `0.000189 * ((2.442654+e+m)³)² + 1.015924` |
| 17 | `midi_to_hz` | 996 | 5.97e3 | `0.000009 * ((0.057315*x² + x)³) + 67.071322` |

## Meilleures trouvailles brutes (MSE du run)

| Tâche | MSE run | Formule | Pourquoi c'est notable |
|---|---|---|---|
| `kv_bytes_token` | **0** | `0.001953 * (b * ((L*H)*d))` | A retrouvé la loi exacte `2·L·H·d·b` octets → MiB, avec 0.001953 = 1/512 |
| `distance_modulus` | 1.50e-30 | `-4.342945*log(max(sqrt(\|-2.188286/x\|),1e-30)) - 3.29948` | A redécouvert `5/ln10 ≈ 2.1714725` (via -4.342945 = -2·2.1714725) ET l'offset −5 |
| `wind_power_mw` | 2.06e-30 | `-0.000082 * (v * ((-0.023349*cp) * ((r*v)²)))` | A retrouvé `½ρπ/1e6` et la structure `r²v³Cp` |
| `arrhenius_lnk` | 8.50e-30 | `-0.208509 * (relu(Ea/T) * 0.576852) + 29.933606` | `relu(Ea/T) = Ea/T` (positifs), et `0.208509·0.576852 = 1/8.314` |
| `moe_gate2` | 2.09e-6 | `-0.442579 * (-0.022881*(x-y) + erf(-0.473176*(x-y))) + 0.500057` | A reconnu que le gate top-2 ne dépend que de la différence `x−y` (c'est `σ(x−y)`, approché par un erf) |

Le cas `distance_modulus` est le plus joli : la tâche ne donnait que `d`, et la formule
retrouve à la fois l'échelle logarithmique et la constante de normalisation à 10 pc.

## Limites honnêtes

- Farm exploratoire : 45 s par seed (plafond du loop), 4 seeds, aucun budget plus long.
- Pas d'écriture ledger : promouvoir un de ces champions est une action séparée et revue.
- Le texte imprimé arrondit les constantes (`0.001953` au lieu de `1/512`) : les MSE à
  1e-30 du run ne sont pas reproductibles depuis le texte seul (voir la colonne « MSE texte »).
- `midi_to_hz`, `dew_point`, `cobb_douglas`, `sir_incidence`, `fp8_e4m3_decode` sont mal
  résolues : domaines larges, lois fortement non linéaires, pas assez d'itérations.
  Elles demandent un farm plus long, pas un autre seed.
- Aucun chiffre de vitesse n'est mis en avant : `Speedup` est vide quand la loi exacte
  n'a pas d'AST de référence, et un ratio non mesuré n'est pas un résultat.

## Suite recommandée

1. Re-farmer plus longtemps (budget non plafonné par le temps, 5 seeds) les 5 tâches mal résolues.
2. Pour `kv_bytes_token`, `distance_modulus`, `wind_power_mw`, `arrhenius_lnk` :
   ré-exporter l'AST exact et le promouvoir au ledger après audit.
3. Généraliser `scripts/farm-batch.ts` à un mode `--write-best` qui écrit l'AST exact
   (pas le texte) pour éviter la perte de constantes.

## Deuxième passe (AST exact + fast slots)

Relance des 5 pépites avec le harness patché : il enregistre désormais l'**AST exact**
(`tree`) et le **fast slot** (forme la moins chère validée, level ≥ 2) dans le JSON.
Source : `REPORTS/farm-gems.{md,json}`, 4 seeds.

| Tâche | Champion MSE | Fast slot MSE | Fast cost | Speedup estimé |
|---|---|---|---|---|
| `kv_bytes_token` | 0 | 5.44e-29 | 4 | — |
| `distance_modulus` | 1.52e-30 | 1.50e-23 | 23 | ×0.88 |
| `wind_power_mw` | 1.56e-30 | 4.14 | 5 | — |
| `arrhenius_lnk` | 4.73e-30 | 1.63e-28 | 6 | — |
| `moe_gate2` | 6.85e-4 | 6.85e-4 | 23 | — |

Lecture honnête :

- Les **vrais gagnants de vitesse** sont les fast slots de `kv_bytes_token` (5e-29 à
  coût 4) et `arrhenius_lnk` (1.6e-28 à coût 6) : même précision utile, bien moins cher.
- `wind_power_mw` a un fast slot inutilisable (MSE 4.14) : à jeter.
- `distance_modulus` reste **plus lent** que sa loi exacte (×0.88) : c'est un gain de
  précision, pas de vitesse.
- `moe_gate2` s'est dégradé par rapport à la première passe (6.85e-4 vs 2.09e-6) : le
  45 s par seed n'est pas stable, d'où l'intérêt de juger sur plusieurs seeds.


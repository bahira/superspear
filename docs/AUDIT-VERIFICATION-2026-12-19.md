# Vérification de l'audit SuperSpear

**Date :** 2026-12-19 · **Dépôt :** `bahira/superspear` @ `cffcb1a` (main)
**Méthode :** chaque affirmation a été re-testée ici (code local, `gh`, gcc 15.2.0, Python 3.10 + numpy/scipy/mpmath). Rien n'est recopié de l'audit.

## 1. Verdict

| Bloc | Verdict |
|---|---|
| Chiffres du dépôt (ledger, tâches, GitHub) | **Exacts**, à 2 nuances près |
| Faiblesses architecturales (libm WASM, rail ±1e-4, MSE seul, pas de backend Q16/AVX2/WGSL) | **Exactes** |
| Formules F1-F8 | **8/8 reproduites** (F8 avec une réserve de domaine) |
| Bugs dans les papers | **3 confirmés** : tanh §2.8, RoPE §6.5, Kulisch sous-dimensionné |
| « gelu-swap » et « kv-real » | gelu : exact ; kv-real : **affirmation corrigée** |

## 2. Dépôt : ce qui est vérifié

| Affirmation | Vérification | Résultat |
|---|---|---|
| 111 tâches | `buildTasks().length` | **111** |
| 92 noyaux, 61 < 1e-30, 44 = 0, 75 ≤ 1e-12, 78 ≤ 1e-8 | script sur `spear-hall-of-fame.json` | **92, 61, 44, 75, 78** |
| 56 slots `fast`, 36 plus rapides que la référence | même script | **56, 36** |
| 225 commits | `git rev-list --count cffcb1a` | **225** |
| 68 issues ouvertes, 1 star, 1 fork | `gh api repos/bahira/superspear` | **68, 1, 1** |
| 0 PR | `gh pr list --state open` | **0 ouverte** — nuance : des PR ont été mergées (#81, #10) |
| MIT | `LICENSE`, `package.json` | **MIT** |
| WASM importe 9 transcendantales | `src/lib/spear/wasm.ts:180` | **exp, sin, cos, atan, asin, log, tanh, acos, erf** |
| Rail division ±1e-4, clamp ±1e4 | `engine.ts:355-360`, `410-414` | **confirmé** |
| Fitness symétrique (MSE) | `tasks/factories.ts`, `presets.ts` | **confirmé** (`linfError` n'est qu'un secondaire) |
| Pas de backend AVX2 / WGSL / Q16.16 | grep + exports `spear-kernels` | **confirmé** (AVX2 n'apparaît que dans les plans `docs/TOP100.md`) |
| `gelu-swap` négatif | `gelu-swap-results.json` | **confirmé** : perplexité 5.890 → 6.454, 362 → 329 tok/s, err max 0.0797 |
| `kv-real` révèle une dégradation | `kv-real-results.json` | **corrigé** : `spear` 80.31 % > `h2o` 80.20 % > `streaming` 80.07 % (oracle 90.85) — gain marginal, pas une dégradation |
| npm `spear-kernels@1.11.3`, 0 dépendants | `npm view` | version **1.11.3** (publiée ce jour) ; « 0 dépendants » **non vérifié** |

## 3. Papers : bugs confirmés

### 3.1 `tanh` Padé-CFSD §2.8 (`XENO_UNIFIED_THEORY_CODEX.md:144-151,176`)

Le paper annonce `max_err = 5.36e-7` sur `[-3.5, 3.5]` pour
`tanh(x) ≈ x(x²+15)/(6x²+15)` (qui est un Padé **[3/2]**, pas [3/3]) :

| Forme | Erreur max mesurée sur [-3.5, 3.5] |
|---|---:|
| `x(x²+15)/(6x²+15)` (celle du paper) | **7.951e-02** |
| Padé [3/4] de Lambert | 1.066e-02 |
| meilleur minimax [3/4] (audit) | 1.481e-04 |
| meilleur minimax [5/4] (audit) | 4.344e-06 |
| Padé [7/6] de Lambert | 4.316e-06 |

**Verdict : impossible.** Pour approcher `5.36e-7` il faut au moins un [5/6]. Le `745.5x` du tableau de speedup mesure autre chose que la formule citée ; le label `[3/3]` et la valeur `5.36e-7` ne peuvent pas désigner la même expression.

### 3.2 `rope_avx2_shear_step` §6.5 (`XENO_UNIFIED_THEORY_CODEX.md:363-374`)

```cpp
__m256 out = _mm256_fmaddsub_ps(v_cos, _mm256_mul_ps(v_swapped, cs_sin), _mm256_setzero_ps());
```

`fmaddsub(a, b, 0)` = `a*b ± 0` = `a*b` : c'est un **produit**, pas une rotation.
Contre-exemple numérique (`v = [1, 0]`, θ = 0.5) : le code donne `[0, 0]`,
la rotation exacte `[0.8775825619, 0.4794255386]` (erreur 0.877583). **Confirmé.**

### 3.3 Kulisch §6.2 (`XENO_UNIFIED_THEORY_CODEX.md:252-292`)

`48` mots de 64 bits en base `2^48` = **2 304 bits** de poids utile. Le commentaire
du code revendique le spectre d'**un seul** double (-1074 à +1024). Pour accumuler
exactement des **produits** de doubles, il faut couvrir les exposants [-2148, +2048]
plus les 106 bits du produit → **≈ 4 302 bits**, soit ~90 mots. **Confirmé : 48
mots suffisent pour une somme de doubles, pas pour des produits exacts.**

## 4. Formules F1-F8 : re-éxécutées

| ID | Revendication | Mesure indépendante | Verdict |
|---|---|---|---|
| F1 `exp2_hi` deg-5 | 0 viol / 200 001, max_rel_over 8.839e-7 | **0 viol / 2 000 001**, 8.875e-7 | confirmé |
| F2 `log` mantisse poly-3 | 2.401e-10 f64 | **2.437e-10** | confirmé |
| F3 `tanh` [7/6] | 5.719e-9, `Q ≥ 1` | **5.707e-9**, `Q ≥ 1` jusqu'à 1e9 | confirmé |
| F4 sigmoïde Q16.16 | 0.65 LSB, mono/antisym 0 | **C compilé (gcc 15.2.0)** : 131 073 pts → 0.65 LSB, 0 violation ; 262 145 entiers consécutifs → 0.66 LSB, 0 violation | confirmé |
| F5 3-shear bijectif | 0 erreur / 10 000 paires | **0 erreur / 10 000 paires** | confirmé |
| F6 `Φ(-z) = 0.5/P6^16` | 1.301e-7 | **1.301014e-7** | confirmé |
| F7 `sqrt_lo` harmonique | ≤ sqrt(x), 0 viol, 6.700e-8 | **0 viol**, 6.700e-8 (seed 3.66e-4) | confirmé (théorème) |
| F8 PMT Bernoulli | naïf 8.89e-5 → Bernoulli 0 | **8.889e-5 → 0** (r=1e-12), 8.28e-8 → 3.1e-16 (r=1e-9) | confirmé pour `|x| < 1` |

**Réserve F8 :** le polynôme n'est valide que si `x = n·ln(1+r) < 1` (soit `r ≲ 2.8e-3`
pour `n = 360`). Au-delà, le code bascule sur `r/(-expm1(-x))` ; mon test des lignes
r=0.01 et r=0.05 n'a donc pas de sens pour la branche polynomiale (le code de l'audit
branche, lui).

## 5. Démo découverte en une passe (`scripts/discover.ts`)

Pour tester l'idée « découvrir de nouvelles formules » avec l'outil existant :

| Cible | `--gens` | Formule trouvée | MSE | L∞ | R² |
|---|---:|---|---:|---:|---:|
| `exp(-x)` sur [0, 6], `--alu` | 80 | `0.242732 / max(0.277742, relu(x))` | 3.84e-3 | 0.150 | 0.931 |
| `exp(-x)` sur [0, 1], `--alu` | 150 | `0.657156` (constante) | 3.34e-2 | 0.343 | -0.019 |
| `tanh(x)` sur [-3.5, 3.5], `--alu` | 150 | `0.394406 * max(x, -2.25664)` | 5.63e-2 | 0.381 | 0.921 |

**Lecture honnête :** le CLI one-shot (population 120, profondeur 5, fitness MSE)
n'est pas le pipeline de découverte du projet (farm + ledger + audit). Sur ces
cibles il sort des formes médiocres, dont une constante. Ce n'est pas une preuve
que le moteur ne sait pas découvrir : c'est une preuve que 150 générations en une
passe ne suffisent pas à battre les formes minimax de l'audit (F1-F8), obtenues
par solveur LP dédié.

## 6. Non vérifié ici

- Les benchmarks matériels des papers (latences, speedups AVX2, T4) n'ont pas été rejoués.
- Le minimax [3/4] de l'audit (1.481e-4) n'a pas été re-dérivé par LP ; l'impossibilité du 5.36e-7, elle, est démontrée.
- « 0 dépendants » du package npm.

# Backlog de découverte SPEAR, inspiré des papers XENO / XPv4 / MPPI / Schrödinger-Flow

**Date :** 2026-12-19 · **Statut :** P0 partiellement implémenté le 2026-12-19
(`buildCertifiedTask` + tâches `exp_win_hi`, `sqrt_lo`, `log_win`) ; le reste est une proposition.
Chaque cible est dérivée d'un goulot réellement utilisé par un paper, pas d'une envie générique.

## 1. Les goulots que les papers consomment

| Paper | Primitive | Exigence réelle | Ce que SPEAR doit fournir |
|---|---|---|---|
| XPv4, MPPI, Schrödinger-Flow | `exp(-s)`, `s ∈ [0, 28]` | poids de Boltzmann / softmax, `Δ_cut = 28` | exp à précision **relative**, + **enveloppe supérieure certifiée** pour élaguer sans faux négatif |
| XPv4, Schrödinger-Flow | `ln W`, `S = ln W + ΔE` | `ln Z`, entropie, `N_eff = e^S` | log, + bornes **inf/sup** pour encadrer `N_eff` |
| XPv4, Schrödinger-Flow | `sqrt(‖Q‖² - 2UBμ + ‖μ‖²)` | borne triangle `UB_ball,L2` | **borne inférieure certifiée** de sqrt (direction admissible) |
| MPPI, Schrödinger-Flow | `β = 1/σ²` | raideur du noyau | rsqrt précis, sans libm |
| XENO-SPEAR v6 | RMSNorm `rsqrt`, softmax `exp` | 2.78× / 7.02× mesurés | rsqrt et exp sans `libm`, dénominateur sûr |
| XENO-SPEAR v6, HFT | `PMT = r/(1-(1+r)^-n)` | annulation catastrophique `r → 0` | noyau de Bernoulli `x/(1-e^-x)` |
| XENO codec (paper v2 §Q16.16) | mélange logistique en **Q16.16** | `memcmp == 0` cross-ISA | évaluateur entier bit-exact |

**Conséquence :** la valeur n'est pas « une formule de plus », c'est une **direction de borne**. Le moteur actuel ne sait pas exprimer `f_lo ≤ f ≤ f_hi` (fitness MSE seulement), donc il ne peut pas découvrir ce que ces papers consomment.

## 2. Tâches candidates, par priorité

Notation : mode `SYM` = MSE actuelle ; `HI` = enveloppe supérieure certifiée ; `LO` = inférieure certifiée.

### P0 — débloquent XPv4 / MPPI / Schrödinger-Flow

| ID proposé | Loi exacte | Domaine | Mode | Source | Tâche proche |
|---|---|---|---|---|---|
| `exp_win` | `exp(-s)` | `[0, 28]` | SYM + HI + LO | XPv4 §3.2, MPPI §3.2, SF §3.2 | `fast_exp_alu` |
| `exp2_frac` | `2^f` | `[-0.5, 0.5]` | SYM + HI | XPv4 (`ldexp`), Codex §2.7 | `fast_exp_alu` |
| `sqrt_lo_cert` | `sqrt(x)` | `[0.25, 4]` | LO | XPv4 Th. 4, SF §3.1 | `layernorm_scale` |
| `log_bounds` | `ln(m)` | `[1, e^28]` | SYM + HI + LO | SF §3.2, XPv4 §3.5 | `logsumexp2` |
| `log_mantissa` | `ln(m)`, `t=(m-1)/(m+1)` | `[√0.5, √2]` | SYM | SF, XPv4 | `logsumexp2` |

### P1 — kernels chauds XENO / SPEAR

| ID proposé | Loi exacte | Domaine | Mode | Source | Tâche proche |
|---|---|---|---|---|---|
| `tanh_posden` | `tanh(x)` | `[-3.5, 3.5]` | SYM, `Q ≥ 1` | XENO-SPEAR v6, Codex §2.8 | `tanh_sat` |
| `rsqrt_halley` | `1/sqrt(x)` | `[1e-6, 1e6]` | SYM | v6 RMSNorm, SF `β=1/σ²` | `layernorm_scale` |
| `phi_tail` | `Φ(-z) = 0.5/P6(z/√2)^16` | `[0, 8]` | SYM | XPv4 softmax, `gaussian_cdf` | `gaussian_cdf` |
| `pmt_bernoulli` | `r/(1-(1+r)^-n)`, `n=360` | `r ∈ [1e-9, 0.05]` | SYM | XENO-SPEAR v6 (HFT 6.08×) | `pmt_finance` |
| `softmax_rescale` | `exp(m_old - m_next)` | `[-30, 0]` | SYM | Codex §2.7 (online softmax) | `temperature_softmax` |

### P2 — déterminisme cross-ISA (demande un backend entier)

| ID proposé | Loi exacte | Domaine | Mode | Source |
|---|---|---|---|---|
| `sigmoid_q16` | `σ(z)` en Q16.16 | `z ∈ [-16, 16]` | SYM + mono/antisym | Codex Q16.16, audit F4 |
| `rope_3shear` | rotation par 3 cisaillements `floor` | `θ ∈ [-π/2, π/2]` | bijection exacte | Codex §2.2, audit F5 |
| `logistic_mix_q16` | `1/(1+e^-z)` entier | `[-16, 16]` | bit-exact | XENO codec Q16.16 |

## 3. Changements moteur nécessaires, dans l'ordre

1. **Objectifs unilatéraux `CERT_HI` / `CERT_LO`** - **fait au niveau tâche** via
   `buildCertifiedTask` (`src/lib/spear/tasks/factories.ts`) : le metric vaut
   `1e6 - minSlack` en cas de franchissement, sinon `maxSlack`. Pas de champ
   `metricMode` séparé : aucun consommateur n'en avait besoin.
   Reste : exposer le certificat (`minSlack`, `maxSlack`) dans le ledger et le
   `meta` du package.
2. **Grammaire à dénominateur positif** `pos_rat(P, Q)` avec `Q = 1 + Σ c_j² x^{2j}` (ou validation post-simplification) : supprime le rail `±1e-4` à la source.
3. **Évaluateur entier Q16.16** (int64, shifts fixes) + export C/WASM-i64 : `sigmoid_q16`, `rope_3shear`.
4. **WASM 0-libm** : op `bit_ldexp` / `frexp`, `exp2` par manipulation d'exposant, zéro import `env.*` pour ce sous-ensemble.

## 4. Lois exactes déjà prêtes (audit F1-F8, re-vérifiées)

Elles peuvent être enregistrées telles quelles comme tâches de référence :

| ID | Loi | Domaine | Erreur mesurée |
|---|---|---|---|
| F1 | `exp2_hi(f)` deg-5 (enveloppe sup.) | `[-0.5, 0.5]` | 0 viol, 8.875e-7 rel |
| F2 | `ln(m) = 2t·P3(t²)`, `t=(m-1)/(m+1)` | `[√0.5, √2]` | 2.437e-10 |
| F3 | `tanh[7/6]`, `Q ≥ 1` | `[-3.5, 3.5]` | 5.707e-9 |
| F4 | sigmoïde Q16.16 entière | `[-16, 16]` | 0.65 LSB, 0 viol mono/antisym |
| F5 | 3-shear Q16.16 bijectif | `θ ∈ [-π/2, π/2]` | 0 erreur / 10 000 |
| F6 | `Φ(-z) = 0.5/P6^16` | `[0, 8]` | 1.301e-7 |
| F7 | `sqrt_lo = 2xr₀/(1+xr₀²)` | `x > 0` | 0 viol, 6.700e-8 |
| F8 | PMT Bernoulli ordre 12 | `|n·ln(1+r)| < 1` | 0 à 3.1e-16 |

## 5. Recommandation

Commencer par **P0 + l'objectif unilatéral** : c'est le seul enchaînement qui transforme SPEAR en générateur de bornes admissibles pour XPv4 / MPPI / Schrödinger-Flow, et les papers sont déjà écrits pour consommer ces bornes. Les kernels P1 sont utiles à XENO mais largement couverts par le registre actuel (tanh, exp, log, cdf, pmt existent déjà sous une forme proche) ; P2 est un chantier de backend, pas de découverte.

Un run one-shot `scripts/discover.ts` (150 générations) ne suffit pas à battre ces formes (voir `docs/AUDIT-VERIFICATION-2026-12-19.md` §5) : P0 doit passer par le farm + audit du projet, pas par une passe isolée.

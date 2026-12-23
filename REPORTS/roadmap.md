# Roadmap — plan en 4 phases

## Phase 1 — Publication & visibilité (semaine 1) ✅ complète
- [x] RELEASE_NOTES.md + LAUNCH_POST.md rédigés
- [x] Description + topics GitHub (via gh CLI)
- [x] npm publish — **spear-kernels 1.10.3 live** (adresse BTC corrigée 1.10.2,
      champions implied_vol L2 + gauss_shader fast en 1.10.3)
- [ ] Post HN/Reddit à partir de LAUNCH_POST.md

## Phase 2 — Science du papier (2 semaines)
- [x] Validation KV-cache réelle distilgpt2 — **égalité avec H2O** (spear devant à 3 caps sur 4, H2O devant à cap=64) ; audit rejouable `scripts/audit-kv-claim.ts`
- [x] kv_multiscale.py prêt (caps 64→320, table multi-échelle distilgpt2)
- [ ] Llama-3.2-1B multiscale : accepter licence HF + `$env:HF_TOKEN` puis
      `--models distilgpt2,Llama-3.2-1B` (~2.5 GB téléchargement)
- [x] Adaptateur PySR exporté (12 datasets + manifest, runner prêt)
- [x] Exécuter PySR head-to-head standard (`integrations/pysr-comparison/standard/`, 14 benchmarks SR canoniques ×5 seeds, budgets 500→16000 evals, courbes success-rate-vs-budget + mean±std log10 NMSE → `REPORTS/standard-sr-head-to-head.md`). L'ancien runner mono-seed `run-pysr.py` est remplacé par ce protocole multi-seed (issue #62)
- [x] Audit de composition généralisé (REPORTS/composition-audit.md)
- [x] Fix logit_ml wide-domain — réglé : metric 0 (retrain réussi)
- [ ] Finaliser PAPER.md → LaTeX (paper/main.tex drafté) → arXiv cs.NE

## Phase 3 — Produit & revenus (mois 1+)
- [ ] Deploy dashboard Fly/Railway + Stripe metered sur /api/spear/discover
- [ ] Landing page — NE PAS utiliser l'ancienne story ×1840 (strawman retiré, cf. AUDIT-2026-09.md §7). Angle honnête : 33 kernels exacts auditables + remplacement de solveurs réels (×1.7–×33)
- [ ] Pack Fab/Unity « Verified Math Kernels » ($14.99) depuis le kit
- [ ] Démo MCU ESP32 des noyaux MISRA-C

## Phase 4 — Frontières recherche (fond continu)
| Frontière | Arme | Statut |
|---|---|---|
| gemv4 kernel exact | scaffold + passes profondes | convergence active (1.6e-7 @ 17u vs 7u) |
| huber constantes exactes | raffinement ciblé scaffold | proche |
| bessel au-delà de L2/L4 | seed non-mutable / contrainte coût | à tester |
| eigen slimming | fitness = MSE + λ·coût | résiste sans ça |
| primitive erfc servie | probit directe plus courte | design |
| logsumexp n-logits | généralisation LSE | design |

## Dette technique absorbable
- [x] Archive fast-slot cost-sorted dans le loop (ancien TODO « ponytail »)
      — implémentée 2026-09-06 : gauss_shader fast 7u, implied_vol L2 ×54.8
- kv_cache hors cost-model par design → documenter dans benchmarks.ts
- probe-f32 généralisé en audit permanent inter-backends
- Nettoyer scripts debug restants

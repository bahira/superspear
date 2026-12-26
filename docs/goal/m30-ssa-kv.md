# #30 - SSA Top-4% KV : état vérifié et faisabilité

## Ce qui existe (vérifié sur disque)

| Preuve | Fichier | Contenu |
|---|---|---|
| Expérience SSA | `XENO-2765/benchmarks/frontier/bench_frontier_2026.c:478-665` | SSA Top-4% mesurée dans un bench frontière |
| Résultat | `XENO-2765/docs/archive/RAPPORT-2026-12-09.md:41` | KV sparse SSA Top-4% : **7,54x** plus rapide que le dense à **71,90 % de RAM** |

## Ce qui manque pour fermer l'issue

L'issue demande de porter SSA dans le chemin KV réel et de mesurer la perte de
contexte. Or :

1. Aucune implémentation SSA KV n'existe dans le chemin de production
   (`XENO-2765/core/bf16/xeno_loopkv_v2.c` implémente l'éviction SPEAR 4.5*S+A+R,
   pas SSA).
2. La mesure de perte de contexte que demande l'issue n'est pas faite : le 7,54x
   est un speedup de bench, pas une courbe qualité/longueur de contexte.
3. Le portage toucherait le stockage KV réel, l'attention paged, et le harness
   Qwen - plusieurs jours de travail C + validation GPU/CPU.

## Verdict

**Non livrable dans cette session** : pas de port partiel qui serait honnête.
L'issue reste ouverte. Prochaine étape minimale : extraire la boucle SSA du bench
frontière en fonction réutilisable, la brancher derrière un flag dans le chemin
KV, puis mesurer top-1/PPL à 4k/16k/32k tokens contre le dense.

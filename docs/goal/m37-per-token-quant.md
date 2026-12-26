# #37 - Quantization asymétrique per-token : état vérifié et faisabilité

## Ce qui existe (vérifié sur disque)

| Preuve | Fichier | Contenu |
|---|---|---|
| Quant actuelle | `XENO-2765/benchmarks/xeno_int8_gemv.c:70` (`quant7`) | **symétrique** par token : un scale dérivé du max |x|, 7 bits pour éviter la saturation des paires `maddubs` |
| Fallback AVX2 | `XENO-2765/benchmarks/xeno_int8_gemv.c:14-15` | maddubs+madd bit-identique au VNNI grâce au 7-bit |
| Statut | `XENO-2765/TOP10.md:36` | per-token **asymétrique** listée comme encore ouverte |

Aucune trace d'une quantization asymétrique (zero-point) per-token dans les repos
locaux : la variante 8bsh du harness est un scale par canal d'entrée
(SmoothQuant), pas un zero-point par token.

## Ce qu'un vrai portage demande

1. `quant7` -> `quant_asym` : `scale = (max - min) / 127`, `zp = round(-min / scale)`,
   stocker `xsum` corrigé du zero-point.
2. Correction dans le GEMV : `acc - zp * sum(w_row * wscale)` (terme zero-point
   par ligne, précalculable par rangée de poids).
3. Ré-encoder les paires `maddubs` : avec 8 bits + zero-point, la borne de
   saturation int16 n'est plus garantie -> soit rester à 7 bits utiles, soit
   découper en 4-bit nibbles.
4. Re-mesurer top-1/PPL (`bench_int8_ppl.py`) et la vitesse (`bench_qwen05b_lowend.py`)
   contre la version symétrique : sans ce comparatif, aucun gain ne peut être
   affirmé.

## Verdict

**Non livrable dans cette session** : c'est du code C de production dans
XENO-2765, avec un harness de mesure complet à revalider. L'issue reste ouverte.

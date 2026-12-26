# SPEAR C99 exports

Generate standalone C99 translation units from the versioned task ledger. The exporter reuses SPEAR's existing `toMisraC` backend and `lintMisraC`; it does not introduce a second expression-lowering implementation.

## Generate

```sh
npx tsx scripts/export-c99.ts
npx tsx scripts/export-c99.ts --fast
npx tsx scripts/export-c99.ts silu gelu
npx tsx scripts/export-c99.ts --fast --out build/c99 silu gelu
```

Output defaults to `dist/c99/`: one `.c` file per selected kernel and a `manifest.json`. The manifest records task ID, source ledger file, slot, and ordered scalar parameters.

## Compile

```sh
gcc -std=c99 -O2 -Wall -Wextra -pedantic dist/c99/silu.c -lm -c -o silu.o
```

Generated functions are named `spear_<task-id>`. Each translation unit carries the shared backend's `float32_t` typedef and `<math.h>` dependency. The generated kernel has no heap allocation and no runtime dependency on Node, Rust, WASM, or SuperSpear.

## Numerical contract

The C99 backend emits binary32 operations on supported GCC targets. It is not bit-equivalent to the f64 interpreter or Rust backend in general. Run the existing export audit and task-specific parity tests before deployment. This source exporter and its static lint are not formal MISRA certification.

## Fused SiLU / BF16 SwiGLU kernels (#11)

Hand-written, header-only: `c99/spear_fused.h`, measured by `c99/test_fused.c`.

- `spear_silu_ref(x)` - scalar C99 fallback, `x / (1 + expf(-x))`.
- `spear_silu_fast(x)` - OPT-IN approximation: exp2 range reduction plus a
  degree-6 polynomial for `2^f` on [-0.5, 0.5]; overflow/underflow mirrors `expf`.
- `spear_silu_array(in, out, n, fast)` - 8-wide AVX2+FMA only when the CPU
  reports both at runtime (`spear_have_avx2()`), scalar otherwise.
- `spear_f32_to_bf16` / `spear_bf16_to_f32` - round-to-nearest-even on the
  16 dropped bits.
- `spear_swiglu_bf16(gate, up, out, n, fast)` - bf16 in, f32 accumulation,
  one bf16 rounding out, tail handled scalar (any n).

Reproducible command (repo root):

```sh
gcc -std=c99 -O3 -ffp-contract=off -mavx2 -mfma -Wall -Wextra -pedantic \
    c99/test_fused.c -lm -o build/test_fused && ./build/test_fused
```

Measured 2026-12-26 (Windows x86-64, AVX2+FMA CPU, gcc 15.2.0, flags above):

| metric | value |
|---|---|
| dense grid [-30,30], 200001 points: max abs | 1.27e-6 |
| RMSE | 2.21e-7 |
| max ULP (fast vs double->f32) | 29 |
| AVX2 vs double reference, max abs | 1.27e-6 |
| BF16 round-trip (65536 values) | exact |
| SwiGLU tails n=1..17, AVX2 vs scalar bf16 | 17/17 bit-match |
| SwiGLU 1000 elements, AVX2 vs scalar bf16 | 1000/1000 bit-match |

The ULP peak is range-reduction cancellation (`t - k`) growing with |x|; the
polynomial alone is ~1.2e-7 relative. `-O2` on this gcc/MinGW hits a codegen
bug (aligned ymm spill on a 16-byte-aligned frame) and crashes the harness,
which is why the documented flag is `-O3`.

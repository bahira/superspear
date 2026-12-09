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

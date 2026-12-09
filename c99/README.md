# SPEAR C99 exports

Generate small, standalone C99 translation units from the versioned ledger.
The exporter reuses SPEAR's existing `toMisraC` code generator, so numerical
rails and expression lowering stay aligned with the audited export path.

## Generate

```sh
# All champion kernels
npx tsx scripts/export-c99.ts

# Only deploy-approved fast slots
npx tsx scripts/export-c99.ts --fast

# Selected tasks, optionally into a custom directory
npx tsx scripts/export-c99.ts silu gelu
npx tsx scripts/export-c99.ts --fast --out=build/c99 silu gelu
```

Output defaults to `dist/c99/` (ignored build output): one `.c` file per
kernel plus `manifest.json`. Each source is a self-contained C99 translation
unit with its own `float32_t` typedef and `<math.h>` dependency.

## Compile

```sh
gcc -std=c99 -O3 -Wall -Wextra -pedantic dist/c99/silu.c -lm -c -o silu.o
# or, for a quick executable smoke test, add a small main() and link with -lm
```

The generated functions are named `spear_<task-id>`. Inputs are scalar
`float32_t` parameters, in first-occurrence order in the expression tree.
No heap allocation or runtime dependency on Node, Rust, WASM or SPEAR is needed.

## Important

- `--fast` exports only records whose ledger marks `fast.deploy: true`.
- C99 `float` is IEEE-754 binary32 on the supported GCC targets; it is not
  equivalent to the f64 Rust kernel. Re-run the numerical parity audit before
  deploying a kernel on a new target.
- This is a source exporter, not a claim of formal MISRA certification.
  The existing `scripts/export-audit.ts` remains the authoritative compile,
  lint and C/WASM parity check.

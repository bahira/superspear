# Changelog

## 1.12.2

- README: documented the `speed_audit` MCP tool (one-call bottleneck audit over the 8 cost-profile domains). No kernel or API change.

## 1.12.1

- Regenerated index.js from the current ledger (the 1.12.0 tarball shipped an older bundle): 143 audited kernels, 79 fast slots after the slow-slot cull.

## 1.12.0

- Regenerated from the hall-of-fame ledger: 143 audited kernels (was 92), 90 fast slots (was 56).
- New kernel domains: ML serving, finance, audio/DSP, graphics, astrophysics, queueing, information theory and more.
- `meta.cert` exposes the certified slack bounds (`minSlack` / `maxSlack`) when a kernel carries a certificate.
- C export manifest is now signed (AST hash, backend, flags, contract).

## 1.11.3

- Fixed `precise.c` / `fast.c` float literals: integer constants were emitted as `1f` (invalid C/CUDA), now `1.0f`.
- Synced npm package with `1.11.3` release line (`package.json`, root, lockfile).
- Derived `js` from `eval.toString()` via `V()` helper (~30% smaller bundle).
- Added `LICENSE`, npm metadata (`repository`, `homepage`, `bugs`, `keywords`, `author`, `engines.node`, `publishConfig`), kernel catalog table in `README.md`, CJS + `stats` smoke tests, and `--provenance` publish verification.

## 1.11.2

- `spear-kernels/stats` published and typed (`stats.d.ts`).
- Reduced bundle size via `V()` helper.

## 1.11.1

- Updated funding metadata to Ko-fi (`https://ko-fi.com/bahira`).

## 1.11.0

- Initial kernel bundle generated from the SPEAR hall-of-fame ledger.

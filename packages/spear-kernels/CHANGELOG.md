# Changelog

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

# SPEAR — symbolic regression that exports numerical kernels

SPEAR is an open-source symbolic regression engine. It searches for closed-form
mathematical expressions with seeded genetic programming and Pareto selection, then
exports them as WebAssembly, C99 and Python/PyTorch kernels. Every result is tracked
in a versioned ledger that records accuracy against computational cost.

The published package ships 92 kernels. Use it when you want a fast, inspectable
approximation of a function you can read, rather than a black-box fit.

[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Quick start

```sh
npm install spear-kernels
```

```js
import { kernels, kernelIds } from "spear-kernels";

kernelIds.length;                        // 92 published kernels
kernels.silu.precise.eval(2);            // 1.7615941559557646
kernels.sigmoid.fast?.eval(3);           // fast slot, when one exists
kernels.gaussian_cdf.meta.speedupVsExact;
```

Every kernel exposes `precise.{js,eval,c,py,wasmBase64}`, an optional `fast` variant,
and a `meta` block. A full WebAssembly example is in
[`packages/spear-kernels/README.md`](packages/spear-kernels/README.md#webassembly-backend).

## What is verified

| Claim | How it is checked |
|---|---|
| Kernel accuracy | Per-task ledger with seeded replay; 111 tasks registered, 92 audited as kernels |
| Cross-runtime parity | WASM↔JS, C99↔WASM, and JS/WASM/C/PyTorch operator parity in CI |
| C export is portable | MISRA-C export compiled with gcc, then compared against WASM output |
| Rust runtime matches | `cargo test --release` VM and cost parity |
| Results are reproducible | Documented seeds and replay instructions |

Accuracy on the audited ledger: 61 tasks solved to MSE < 1e-30 (44 at exactly zero),
75 at ≤ 1e-12, 78 at ≤ 1e-8, with 56 validated fast slots.

## Limits

- Accuracy is measured on the benchmark domains in the ledger. Extrapolation outside
  them is not guaranteed.
- Fast approximations trade accuracy for speed; the `meta` block states the trade.
- Operation-count estimates, wall-clock timings and comparisons against iterative
  algorithms are separate measurements and should be read separately.
- Results are benchmark-specific, not a claim of general symbolic discovery.

## Browser bot

[`packages/browser-bot`](packages/browser-bot) is a second, independent MCP server in
this repo: an agent-facing bot that performs real tasks on real websites through
[Pomerado](https://github.com/Pomerado/pomerado), the MIT-licensed integration minter.

Give it a URL and a task in plain language. The first call explores the site in Chromium
and saves a deterministic integration (asking for a login, a one-time code or a choice
when it needs one); later calls replay it, with no model and no key. Writes need an
explicit `approved_by_user` flag, results are typed JSON, and a failed action is never
retried behind your back.

```sh
cd packages/browser-bot && npm install && node bin/browser-bot.mjs doctor
```

Tools: `browser_do`, `browser_mint`, `browser_run`, `browser_list`, `browser_describe`,
`browser_forget`, `browser_doctor`, `get_job`, `provide_input`, `cancel_job`. Setup for
Claude Code, Codex, Cursor, VS Code and the command line, plus the limits (bot protection,
20-minute mints, per-site integrations), are in the
[package README](packages/browser-bot/README.md).

## Links

- [Project site](https://bahira.github.io/superspear/)
- [npm package](https://www.npmjs.com/package/spear-kernels)
- [Full research reference](RESEARCH-REFERENCE.md)

## License

MIT.

## Ecosystem

Part of a four-repo pipeline (superspear -> SpearVM -> brainlab -> experiments). See [SYNERGIES.md](SYNERGIES.md); siblings: [SpearVM](https://github.com/bahira/SpearVM), [brainlab](https://github.com/bahira/brainlab), [experiments](https://github.com/bahira/experiments), [superspear](https://github.com/bahira/superspear).

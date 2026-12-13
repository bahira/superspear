# spear-kernels

Every closed-form kernel discovered by the [SPEAR](https://github.com/bahira/superspear) symbolic
regression engine, published as a zero-dependency, fully self-contained package.
Each kernel ships four interchangeable backends plus metadata:

| Field | What it is |
|---|---|
| `precise.js` / `precise.eval` | standalone JS arrow-function (source string / compiled) |
| `precise.c` | CUDA C `__device__` source |
| `precise.py` | PyTorch source |
| `precise.wasmBase64` | compiled f64 WebAssembly module |
| `fast` | algebraic-only variant when one was discovered |
| `meta` | `metric`, `level`, `formulaCost`, `exactCost`, `speedupVsExact`, `vsIterative` |

## Usage

```js
import { kernels, kernelIds } from "spear-kernels";

kernelIds;                       // list of all kernel ids

kernels.silu.precise.eval(2);    // ~1.762 (SiLU approximant)

if (kernels.sigmoid.fast) {
  kernels.sigmoid.fast.eval(3);  // algebraic fast path
}

kernels.gaussian_cdf.meta.speedupVsExact; // metadata access
```

### WebAssembly backend

```js
const bytes = Uint8Array.from(atob(kernels.silu.precise.wasmBase64), (c) => c.charCodeAt(0));
// Every import the WASM backend can emit (env.*), matching src/lib/spear/wasm.ts.
const erf = (x) => {
  const s = x < 0 ? -1 : 1, ax = Math.abs(x), t = 1 / (1 + 0.3275911 * ax);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax));
};
const env = {
  exp: Math.exp,
  sin: Math.sin,
  cos: Math.cos,
  atan: Math.atan,
  asin: (v) => Math.asin(Math.max(-1, Math.min(1, v))),
  log: (v) => Math.log(v > 1e-30 ? v : 1e-30),
  tanh: Math.tanh,
  acos: (v) => Math.acos(Math.max(-1, Math.min(1, v))),
  erf,
};
const { instance } = await WebAssembly.instantiate(bytes, { env });
instance.exports.spear(2); // same protected-division semantics as the JS backend
```

Division is **protected** exactly like the engine: denominators floored at
±1e-4 (sign-preserving), results clamped to ±1e4. Discovered formulas rely on
these rails — do not swap in bare `/`.

The WASM module needs a `WebAssembly` runtime with f64 support (every browser,
Node ≥ 16, Bun, Deno). It imports only the `env.*` functions listed above
(`exp`, `sin`, `cos`, `atan`, `asin`, `log`, `tanh`, `acos`, `erf`); a compiled
kernel imports just the ones its formula uses. The C source targets CUDA
(`__device__`) and the Python source targets PyTorch.

## API

From `index.d.ts`:

| Export | Type | What it is |
|---|---|---|
| `kernels` | `Record<string, Kernel>` | every kernel by id |
| `kernelIds` | `string[]` | the ids, in the published order |
| default export | `Record<string, Kernel>` | same object as `kernels` |

`Kernel` = `{ id, precise: KernelVariant, fast?: KernelVariant, meta: KernelMeta }`.

`KernelVariant` = `{ js: string, eval: (...args: number[]) => number, c: string, py: string, wasmBase64: string }`.

`KernelMeta` = `{ metric, level, formulaCost, exactCost, speedupVsExact, vsIterative }`
(all `number | null`; `metric` is the fitness, lower is better; `level ≥ 2`
marks a validated fast slot).

## Statistics helpers

The optional `spear-kernels/stats` subpath exposes statistical, telecom, risk,
and scoring helpers without adding runtime dependencies:

```js
import { cdf, probit, berBpsk, portfolioVar } from "spear-kernels/stats";

cdf(0);                         // approximately 0.5
probit(0.975);                  // standard-normal quantile
berBpsk(10);                    // BPSK BER at 10 dB SNR
portfolioVar([{ mu: 0.01, sigma: 0.1, size: 1 }]);
```

## Support

If SPEAR kernels save you compute time, you can support continued research at
[Ko-fi](https://ko-fi.com/bahira). The package funding metadata points to the
same page.

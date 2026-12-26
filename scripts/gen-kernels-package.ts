// Generates packages/spear-kernels — a self-contained npm package exposing
// every kernel from spear-hall-of-fame.json as plain JS + CUDA C + PyTorch +
// WASM (base64) with metadata. Run: npx tsx scripts/gen-kernels-package.ts
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import {
  parseNode,
  toC,
  toPython,
  type SerializedNode,
  type SpearNode,
} from "../src/lib/spear/engine";
import { collectWasmVars, toWasmBytes } from "../src/lib/spear/wasm";

interface LedgerSpeed {
  formulaCost?: number;
  exactCost?: number;
  speedup?: number;
  vsIterative?: number;
}

interface LedgerEntry {
  metric?: number;
  level?: number;
  formula?: string;
  speed?: LedgerSpeed;
  tree?: SerializedNode;
  fast?: { speed?: LedgerSpeed; tree?: SerializedNode };
  fastTree?: SerializedNode;
}

// ---------------------------------------------------------------- AST -> JS

// erf (Abramowitz-Stegun 7.1.26, |err|<1.5e-7) � source JS inline pour les
// arrows g�n�r�es: Math.erf n'existe pas et le package doit rester standalone.
// M�mes constantes que src/lib/spear/math-utils.ts.
const ERF_JS_SRC = `(x) => { const s = x < 0 ? -1 : 1; const ax = Math.abs(x); const t = 1 / (1 + 0.3275911 * ax); return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax)); }`;

function astToJs(node: SpearNode): string {
  const walk = (nd: SpearNode): string => {
    switch (nd.op) {
      case "var": return nd.name;
      case "const": return JSON.stringify(nd.value);
      case "add": return `(${walk(nd.children[0])} + ${walk(nd.children[1])})`;
      case "sub": return `(${walk(nd.children[0])} - ${walk(nd.children[1])})`;
      case "mul": return `(${walk(nd.children[0])} * ${walk(nd.children[1])})`;
      // protected division — bit-faithful to evaluateNode: denominator floored
      // at ±1e-4 (sign preserved), result clamped ±1e4.
      case "pdiv": {
        const a = walk(nd.children[0]);
        const b = walk(nd.children[1]);
        const db = `((${b}) < 1e-4 && (${b}) > -1e-4 ? ((${b}) >= 0 ? 1e-4 : -1e-4) : (${b}))`;
        return `Math.min(1e4, Math.max(-1e4, (${a}) / ${db}))`;
      }
      case "relu": return `Math.max(0, ${walk(nd.children[0])})`;
      case "abs": return `Math.abs(${walk(nd.children[0])})`;
      case "neg": return `(-${walk(nd.children[0])})`;
      case "sq": { const a = walk(nd.children[0]); return `(${a}) * (${a})`; }
      case "cube": { const a = walk(nd.children[0]); return `(${a}) * (${a}) * (${a})`; }
      case "sqrt": return `Math.sqrt(Math.abs(${walk(nd.children[0])}))`;
      case "max": return `Math.max(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      case "min": return `Math.min(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      // clamp matches evaluateNode and every other backend (C/Py/WASM)
      case "exp": return `Math.exp(Math.max(-50, Math.min(50, ${walk(nd.children[0])})))`;
      case "sin": return `Math.sin(${walk(nd.children[0])})`;
      case "cos": return `Math.cos(${walk(nd.children[0])})`;
      case "atan": return `Math.atan(${walk(nd.children[0])})`;
      case "asin": return `Math.asin(Math.max(-1, Math.min(1, ${walk(nd.children[0])})))`;
      case "tanh": return `Math.tanh(${walk(nd.children[0])})`;
      case "acos": return `Math.acos(Math.max(-1, Math.min(1, ${walk(nd.children[0])})))`;
      case "erf": return `__erf(${walk(nd.children[0])})`;
      case "log": return `Math.log(Math.max(1e-30, ${walk(nd.children[0])}))`;
      default: throw new Error(`astToJs: op inconnu "${nd.op}"`);
    }
  };
  const vars = collectWasmVars(node);
  const body = walk(node);
  // erf n'existe pas en JS: on inline la d�finition (A&S 7.1.26, m�me impl que
  // math-utils/engine/wasm) dans l'arrow g�n�r�e pour rester standalone.
  if (body.includes("__erf")) {
    return `((${vars.join(", ")}) => { const __erf = ${ERF_JS_SRC}; return ${body}; })`;
  }
  return `((${vars.join(", ")}) => ${body})`;
}

interface Variant {
  js: string;
  c: string;
  py: string;
  wasmBase64: string;
}

function buildVariant(node: SpearNode): Variant {
  return {
    js: astToJs(node),
    c: toC(node),
    py: toPython(node),
    wasmBase64: Buffer.from(toWasmBytes(node)).toString("base64"),
  };
}

// Variant factory: `js` is the arrow's own source, so the payload stores the
// function once instead of shipping the same expression as string + code
// (~290 KB of the old bundle was that duplicate).
const VARIANT_HELPER =
  "const V = (evalFn, c, py, wasmBase64) => ({ eval: evalFn, js: evalFn.toString(), c, py, wasmBase64 });\n";

function emitVariant(v: Variant): string {
  return `V(${v.js}, ${JSON.stringify(v.c)}, ${JSON.stringify(v.py)}, ${JSON.stringify(v.wasmBase64)})`;
}

// ---------------------------------------------------------------- generate
const here = import.meta.dirname ?? ".";
const root = join(here, "..");
const pkgDir = join(root, "packages", "spear-kernels");
const ledger = JSON.parse(readFileSync(join(root, "spear-hall-of-fame.json"), "utf8")) as Record<string, LedgerEntry>;

const skipped: string[] = [];
const blocks: string[] = [];
let fastCount = 0;

for (const [id, entry] of Object.entries(ledger)) {
  if (!entry.tree) { skipped.push(id); continue; }
  const precise = buildVariant(parseNode(entry.tree));
  const fastSrc = entry.fastTree ?? entry.fast?.tree ?? null;
  let fastBlock = "";
  if (fastSrc) {
    fastCount++;
    fastBlock = `    fast: ${emitVariant(buildVariant(parseNode(fastSrc)))},\n`;
  }
  const s = entry.speed ?? {};
  blocks.push([
    `  "${id}": {`,
    `    id: "${id}",`,
    `    precise: ${emitVariant(precise)},`,
    fastBlock +
    `    meta: {`,
    `      metric: ${JSON.stringify(entry.metric ?? null)},`,
    `      level: ${JSON.stringify(entry.level ?? null)},`,
    `      formulaCost: ${JSON.stringify(s.formulaCost ?? null)},`,
    `      exactCost: ${JSON.stringify(s.exactCost ?? null)},`,
    `      speedupVsExact: ${JSON.stringify(s.speedup ?? null)},`,
    `      vsIterative: ${JSON.stringify(s.vsIterative ?? null)},`,
    `      cert: ${JSON.stringify((entry as { cert?: unknown }).cert ?? null)},`,
    `    },`,
    `  },`,
  ].join("\n"));
}

const ids = Object.keys(ledger).filter((id) => !skipped.includes(id));
mkdirSync(pkgDir, { recursive: true });

const header = "// Auto-generated by scripts/gen-kernels-package.ts — DO NOT EDIT.\n";
writeFileSync(
  join(pkgDir, "index.js"),
  header +
  "// Self-contained runtime: the arrow functions below ARE the kernels.\n" +
  VARIANT_HELPER +
  "export const kernels = {\n" + blocks.join("\n") + "\n};\n\n" +
  `export const kernelIds = ${JSON.stringify(ids)};\n\n` +
  "export default kernels;\n",
);

writeFileSync(
  join(pkgDir, "index.cjs"),
  header +
  "'use strict';\n" +
  VARIANT_HELPER +
  "const kernels = {\n" + blocks.join("\n") + "\n};\n\n" +
  `const kernelIds = ${JSON.stringify(ids)};\n\n` +
  "module.exports = { kernels, kernelIds, default: kernels };\n",
);

// npm only auto-includes a LICENSE that sits in the package directory, and the
// repo keeps its single copy at the root.
writeFileSync(join(pkgDir, "LICENSE"), readFileSync(join(root, "LICENSE"), "utf8"));

writeFileSync(join(pkgDir, "index.d.ts"), `/** One executable bundle for a discovered formula. */
export interface KernelVariant {
  /** Standalone arrow-function source, e.g. \`"((x) => ...)"\`. */
  js: string;
  /** The same arrow, precompiled and ready to call. */
  eval: (...args: number[]) => number;
  /** CUDA C (\`__device__\`) source. */
  c: string;
  /** PyTorch (\`torch.*\`) source. */
  py: string;
  /** Compiled WebAssembly binary (f64 params -> f64 result), base64-encoded. */
  wasmBase64: string;
}

export interface KernelMeta {
  /** Fitness achieved by the discovered formula (lower is better). */
  metric: number | null;
  level: number | null;
  formulaCost: number | null;
  exactCost: number | null;
  speedupVsExact: number | null;
  vsIterative: number | null;
  /** One-sided certified-envelope tasks only: signed slack of the bound. */
  cert: { minSlack: number; maxSlack: number } | null;
}

export interface Kernel {
  id: string;
  precise: KernelVariant;
  fast?: KernelVariant;
  meta: KernelMeta;
}

export declare const kernels: Record<string, Kernel>;
export declare const kernelIds: string[];
declare const _default: Record<string, Kernel>;
export default _default;
`);

// version: synchronisée avec le déposé npm. Le script lit la version courante
// depuis le déposé si dispo, sinon on garde la dernière connue.
writeFileSync(join(pkgDir, "package.json"), JSON.stringify({
  name: "spear-kernels",
  version: "1.12.2",
  description: "Closed-form kernels discovered by the SPEAR symbolic regression engine, shipped as JS, CUDA C, PyTorch and WebAssembly.",
  license: "MIT",
  author: "bahira",
  keywords: ["symbolic-regression", "kernels", "wasm", "webassembly", "cuda", "pytorch", "gpu", "math"],
  repository: {
    type: "git",
    url: "git+https://github.com/bahira/superspear.git",
    directory: "packages/spear-kernels",
  },
  homepage: "https://bahira.github.io/superspear/",
  bugs: { url: "https://github.com/bahira/superspear/issues" },
  engines: { node: ">=16" },
  type: "module",
  main: "./index.cjs",
  module: "./index.js",
  types: "./index.d.ts",
  exports: {
    ".": {
      types: "./index.d.ts",
      import: "./index.js",
      require: "./index.cjs",
    },
    "./stats": { types: "./stats.d.ts", import: "./stats.js" },
    "./package.json": "./package.json",
  },
  files: ["index.js", "index.cjs", "index.d.ts", "stats.js", "stats.d.ts", "README.md", "CHANGELOG.md"],
  sideEffects: false,
  funding: { type: "individual", url: "https://ko-fi.com/bahira" },
  publishConfig: { access: "public" },
}, null, 2) + "\n");

const kernelRows = ids.map((id) => {
  const entry = ledger[id];
  const fast = !!(entry.fastTree ?? entry.fast?.tree);
  const sp = entry.speed?.speedup;
  return `| \`${id}\` | ${fast ? "yes" : "—"} | ${sp == null ? "—" : `×${sp.toFixed(2)}`} |`;
}).join("\n");

writeFileSync(join(pkgDir, "stats.d.ts"), "/** Statistical and risk helpers built on the SPEAR kernels. */\nexport interface PortfolioPosition {\n  mu: number;\n  sigma: number;\n  size: number;\n}\nexport interface PortfolioRisk {\n  alpha: number;\n  var: number;\n  cvar: number;\n}\nexport declare const pdf: (x: number) => number;\nexport declare const cdf: (x: number) => number;\nexport declare const probit: (p: number) => number;\nexport declare const qfunc: (x: number) => number;\nexport declare const berBpsk: (snrDb: number) => number;\nexport declare const berQam: (m: number, snrDb: number) => number;\nexport declare const varNormal: (mu: number, sigma: number, alpha?: number) => number;\nexport declare function portfolioVar(positions: PortfolioPosition[], scenarios?: number[]): PortfolioRisk[];\nexport declare const pValue: (z: number) => number;\nexport declare function bonferroni(zScores: number[], familyAlpha?: number): Array<{ z: number; p: number; significant: boolean }>;\nexport declare const conversionProb: (score: number) => number;\ndeclare const stats: {\n  pdf: typeof pdf; cdf: typeof cdf; probit: typeof probit; qfunc: typeof qfunc;\n  berBpsk: typeof berBpsk; berQam: typeof berQam; varNormal: typeof varNormal;\n  portfolioVar: typeof portfolioVar; pValue: typeof pValue; bonferroni: typeof bonferroni;\n  conversionProb: typeof conversionProb;\n};\nexport default stats;\n");

writeFileSync(join(pkgDir, "README.md"), `# spear-kernels

[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![kernels](https://img.shields.io/badge/kernels-${ids.length}-brightgreen.svg)](#kernels-${ids.length}-audited)
[![fast slots](https://img.shields.io/badge/fast%20slots-${fastCount}-brightgreen.svg)](#kernels-${ids.length}-audited)
[![dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](package.json)

Every closed-form kernel discovered by the [SPEAR](https://github.com/bahira/superspear) symbolic
regression engine, published as a zero-dependency, fully self-contained package.
Each kernel ships four interchangeable backends plus metadata:

| Field | What it is |
|---|---|
| \`precise.js\` / \`precise.eval\` | standalone JS arrow-function (source derived from \`eval\` at load) |
| \`precise.c\` | CUDA C \`\_\_device\_\_\` source |
| \`precise.py\` | PyTorch source |
| \`precise.wasmBase64\` | compiled f64 WebAssembly module |
| \`fast\` | algebraic-only variant when one was discovered |
| \`meta\` | \`metric\`, \`level\`, \`formulaCost\`, \`exactCost\`, \`speedupVsExact\`, \`vsIterative\`, \`cert\` |

\`precise\` is the lowest-error champion. \`fast\` is the cheapest form that passed
level-2 validation, when one was discovered: an explicit accuracy/latency choice.

## Quick start

\`\`\`js
import { kernels, kernelIds } from "spear-kernels";

kernelIds;                       // list of all kernel ids

kernels.silu.precise.eval(2);    // ~1.762 (SiLU approximant)

if (kernels.sigmoid.fast) {
  kernels.sigmoid.fast.eval(3);  // algebraic fast path
}

kernels.gaussian_cdf.meta.speedupVsExact; // metadata access
\`\`\`

### WebAssembly backend

\`\`\`js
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
\`\`\`

Division is **protected** exactly like the engine: denominators floored at
±1e-4 (sign-preserving), results clamped to ±1e4. Discovered formulas rely on
these rails — do not swap in bare \`/\`.

The WASM module needs a \`WebAssembly\` runtime with f64 support (every browser,
Node ≥ 16, Bun, Deno). It imports only the \`env.*\` functions listed above
(\`exp\`, \`sin\`, \`cos\`, \`atan\`, \`asin\`, \`log\`, \`tanh\`, \`acos\`, \`erf\`); a compiled
kernel imports just the ones its formula uses. The C source targets CUDA
(\`__device__\`) and the Python source targets PyTorch.

## Speed audit (MCP)

The \`spear-mcp\` server exposes \`speed_audit\`: one call returns a kernel's full
cost profile (energy, WCET critical path, cache working set, throughput/ILP,
numerical stability, GPU hierarchy, I/O compression, power/thermal), the nearest
hall-of-fame champions with their fast slots, a single bottleneck verdict and
ordered recommendations. Point any MCP client at the server, then ask:
*"audit silu"* or *"optimise this kernel: \`sin(x) * exp(-x / 3)\`"*. Static and
deterministic — cost units, never a wall-clock claim.

## Kernels (${ids.length} audited)

| Kernel | fast variant | speedup vs exact law |
|---|---|---|
${kernelRows}

## API

From \`index.d.ts\`:

| Export | Type | What it is |
|---|---|---|
| \`kernels\` | \`Record<string, Kernel>\` | every kernel by id |
| \`kernelIds\` | \`string[]\` | the ids, in the published order |
| default export | \`Record<string, Kernel>\` | same object as \`kernels\` |

\`Kernel\` = \`{ id, precise: KernelVariant, fast?: KernelVariant, meta: KernelMeta }\`.

\`KernelVariant\` = \`{ js: string, eval: (...args: number[]) => number, c: string, py: string, wasmBase64: string }\`.

\`KernelMeta\` = \`{ metric, level, formulaCost, exactCost, speedupVsExact, vsIterative }\`
(all \`number | null\`; \`metric\` is the fitness, lower is better; \`level ≥ 2\`
marks a validated fast slot).

## Statistics helpers

The optional \`spear-kernels/stats\` subpath exposes statistical, telecom, risk,
and scoring helpers without adding runtime dependencies:

\`\`\`js
import { cdf, probit, berBpsk, portfolioVar } from "spear-kernels/stats";

cdf(0);                         // approximately 0.5
probit(0.975);                  // standard-normal quantile
berBpsk(10);                    // BPSK BER at 10 dB SNR
portfolioVar([{ mu: 0.01, sigma: 0.1, size: 1 }]);
\`\`\`

## Support

If SPEAR kernels save you compute time, you can support continued research at
[Ko-fi](https://ko-fi.com/bahira). The package funding metadata points to the
same page.

## License

MIT.
`);

console.log(`spear-kernels generated: ${ids.length} kernels (${ids.length} precise, ${fastCount} fast)`);
console.log(`skipped: ${skipped.length ? skipped.join(", ") : "none"}`);

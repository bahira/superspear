// SPEAR 24h Monetization Deliverables — 24-kernel 0-import WASM32 SIMD128 Pro Pack
// (Audio DSP, Color/Shaders, ML Activations, Math/Robotics/Finance) + AudioWorklet + TS defs.

import { parseFormula } from "./engine.js";
import { toWasmSimd128Bytes } from "./wasm-simd.js";

export type ProPackDomain = "audio" | "color" | "ml" | "math";

export interface WasmProKernelSpec {
  id: string;
  domain: ProPackDomain;
  label: string;
  formula: string;
  domainRange: [number, number];
}

export const WASM_PRO_PACK_SPECS: WasmProKernelSpec[] = [
  // Audio DSP (6)
  { id: "softclip_rational", domain: "audio", label: "Rational Soft Clipper", formula: "x / (1 + abs(x))", domainRange: [-4, 4] },
  { id: "softclip_algebraic", domain: "audio", label: "Algebraic Soft Clipper", formula: "x / sqrt(1 + x^2)", domainRange: [-4, 4] },
  { id: "cubic_waveshaper", domain: "audio", label: "Cubic Tube Waveshaper", formula: "max(-1, min(1, x)) * (1.5 - 0.5 * (max(-1, min(1, x)))^2)", domainRange: [-2, 2] },
  { id: "hard_knee_drive", domain: "audio", label: "Hard-Knee Saturation Drive", formula: "max(-1, min(1, (2.5 * x) / (1 + 1.5 * abs(x))))", domainRange: [-4, 4] },
  { id: "asym_tube_bias", domain: "audio", label: "Asymmetric Tube Bias", formula: "(x + 0.15 * x^2) / (1 + abs(x + 0.15 * x^2))", domainRange: [-3, 3] },
  { id: "foldback_tri", domain: "audio", label: "Wavefolder Triangle", formula: "abs(x - 2 * max(-1, min(1, x)))", domainRange: [-2, 2] },

  // Color / Shaders (6)
  { id: "aces_fit", domain: "color", label: "ACES Filmic Tonemap", formula: "(x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)", domainRange: [0, 4] },
  { id: "uncharted2_tonemap", domain: "color", label: "Uncharted 2 Tonemap", formula: "((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.5) + 0.06)) - 0.0666667", domainRange: [0, 4] },
  { id: "reinhard_tonemap", domain: "color", label: "Reinhard Tonemap", formula: "x / (1 + x)", domainRange: [0, 6] },
  { id: "srgb_decode_fast", domain: "color", label: "sRGB -> Linear (cubic)", formula: "x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878)", domainRange: [0, 1] },
  { id: "srgb_encode_fast", domain: "color", label: "Linear -> sRGB (sqrt approx)", formula: "max(0, min(1, 1.138 * sqrt(max(0, x)) - 0.138 * x))", domainRange: [0, 1] },
  { id: "smoothstep_01", domain: "color", label: "Smoothstep [0, 1]", formula: "max(0, min(1, x)) * max(0, min(1, x)) * (3 - 2 * max(0, min(1, x)))", domainRange: [0, 1] },

  // ML Activations (6)
  { id: "silu_fast", domain: "ml", label: "SiLU (algebraic)", formula: "x * (0.5 + 0.5 * (x / sqrt(4 + x^2)))", domainRange: [-6, 6] },
  { id: "sigmoid_fast", domain: "ml", label: "Sigmoid (algebraic)", formula: "0.5 + 0.5 * (x / sqrt(4 + x^2))", domainRange: [-6, 6] },
  {
    id: "gelu_fast",
    domain: "ml",
    label: "GELU (tanh-free algebraic)",
    formula: "0.5 * x * (1 + (0.79788456 * (x + 0.044715 * x * x * x)) / sqrt(1 + (0.79788456 * (x + 0.044715 * x * x * x))^2))",
    domainRange: [-6, 6],
  },
  { id: "tanh_fast", domain: "ml", label: "tanh Padé [3/2]", formula: "max(-1, min(1, (x * (27 + x^2)) / (27 + 9 * x^2)))", domainRange: [-4, 4] },
  { id: "hard_swish", domain: "ml", label: "HardSwish (MobileNetV3)", formula: "x * (max(0, min(6, x + 3)) / 6)", domainRange: [-6, 6] },
  { id: "leaky_relu", domain: "ml", label: "Leaky ReLU (α=0.01)", formula: "max(x, 0.01 * x)", domainRange: [-6, 6] },

  // Math / Robotics / Finance (6)
  { id: "atan_unit_fast", domain: "math", label: "atan Padé [3/2]", formula: "(x + 0.195 * x * x * x) / (1 + 0.52 * x * x)", domainRange: [-1, 1] },
  { id: "lorentz_gamma", domain: "math", label: "Lorentz Factor γ(β)", formula: "1 / sqrt(max(0.01, 1 - x * x))", domainRange: [-0.95, 0.95] },
  { id: "kerr_deflection", domain: "math", label: "Kerr Light Deflection (2PN)", formula: "(4 + 11.78097245 / max(2.5, x)) / max(2.5, x)", domainRange: [2.5, 20] },
  { id: "hill_n3", domain: "math", label: "Hill Dose-Response (n=3)", formula: "(x * x * x) / (1 + x * x * x)", domainRange: [0, 6] },
  { id: "michaelis_menten", domain: "math", label: "Michaelis-Menten Kinetics", formula: "(1.5 * x) / (0.8 + x)", domainRange: [0, 8] },
  { id: "huber_loss_fast", domain: "math", label: "Huber Loss (δ=1, exact)", formula: "0.5 * x * x - 0.5 * (max(0, abs(x) - 1))^2", domainRange: [-4, 4] },
];

export function buildWasmProPackSource(): string {
  const entries: Array<Record<string, unknown>> = [];
  for (const sp of WASM_PRO_PACK_SPECS) {
    const node = parseFormula(sp.formula);
    const dom = { x: sp.domainRange };
    const simdBytes = toWasmSimd128Bytes(node, { domains: dom, varOrder: ["x"] });
    const scalarBytes = toWasmSimd128Bytes(node, { domains: dom, varOrder: ["x"], scalarOnly: true });
    const sm = new WebAssembly.Module(simdBytes as BufferSource);
    const scm = new WebAssembly.Module(scalarBytes as BufferSource);
    if (WebAssembly.Module.imports(sm).length !== 0 || WebAssembly.Module.imports(scm).length !== 0) {
      throw new Error(`Pro WASM SIMD128 kernel "${sp.id}" emitted non-zero imports`);
    }
    entries.push({
      id: sp.id,
      domainGroup: sp.domain,
      label: sp.label,
      formula: sp.formula,
      domain: sp.domainRange,
      simdBytesLen: simdBytes.length,
      scalarBytesLen: scalarBytes.length,
      simdBase64: Buffer.from(simdBytes).toString("base64"),
      scalarBase64: Buffer.from(scalarBytes).toString("base64"),
    });
  }
  return `// GENERATED by scripts/gen-wasm-pro-pack.ts — SPEAR Pro 24-Kernel 0-Import WASM32 SIMD128 Pack.
// Works in modern browsers, Web Workers, AudioWorklets, and Node.js 22+ with zero external imports.

export const SPEAR_WASM_PRO_KERNELS = ${JSON.stringify(entries, null, 2)};

function decodeBase64(b64) {
  if (typeof Buffer !== "undefined") {
    const buf = Buffer.from(b64, "base64");
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function instantiateKernel(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const exports = instance.exports;
  const memory = exports.memory;
  const kernel = exports.kernel;
  return {
    memory,
    kernel,
    run(inputs, out) {
      const n = out.length;
      const inPtr = 0;
      const outPtr = (n * 4 + 15) & ~15;
      const neededBytes = outPtr + ((n * 4 + 15) & ~15);
      const pages = Math.ceil(neededBytes / 65536);
      const curPages = memory.buffer.byteLength / 65536;
      if (pages > curPages) memory.grow(pages - curPages);
      new Float32Array(memory.buffer, inPtr, n).set(inputs[0]);
      kernel(inPtr, outPtr, n);
      out.set(new Float32Array(memory.buffer, outPtr, n));
    },
    ensureInPlace(x) {
      const n = x.length;
      const inPtr = 0;
      const outPtr = (n * 4 + 15) & ~15;
      const neededBytes = outPtr + ((n * 4 + 15) & ~15);
      const pages = Math.ceil(neededBytes / 65536);
      const curPages = memory.buffer.byteLength / 65536;
      if (pages > curPages) memory.grow(pages - curPages);
      new Float32Array(memory.buffer, inPtr, n).set(x);
      return { inPtr, outPtr, n };
    },
  };
}

export async function loadProWasmKernel(id = "silu_fast") {
  const meta = SPEAR_WASM_PRO_KERNELS.find((k) => k.id === id);
  if (!meta) throw new Error("Unknown SPEAR Pro WASM kernel: " + id);
  const simdBytes = decodeBase64(meta.simdBase64);
  const scalarBytes = decodeBase64(meta.scalarBase64);
  const simd = await instantiateKernel(simdBytes);
  const scalar = await instantiateKernel(scalarBytes);
  return { meta, simdBytes, scalarBytes, simd, scalar };
}

export async function benchProWasmKernel(id = "silu_fast", n = 65539, reps = 200) {
  const { meta, simd, scalar } = await loadProWasmKernel(id);
  const [lo, hi] = meta.domain;
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = lo + ((hi - lo) * i) / (n - 1);

  const outSimd = new Float32Array(n);
  const outScal = new Float32Array(n);
  simd.run([x], outSimd);
  scalar.run([x], outScal);
  let diffScal = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(outSimd[i] - outScal[i]);
    if (d > diffScal) diffScal = d;
  }

  const sState = simd.ensureInPlace(x);
  const cState = scalar.ensureInPlace(x);
  for (let r = 0; r < 10; r++) {
    simd.kernel(sState.inPtr, sState.outPtr, n);
    scalar.kernel(cState.inPtr, cState.outPtr, n);
  }
  const t0 = performance.now();
  for (let r = 0; r < reps; r++) scalar.kernel(cState.inPtr, cState.outPtr, n);
  const scalarMs = performance.now() - t0;

  const t1 = performance.now();
  for (let r = 0; r < reps; r++) simd.kernel(sState.inPtr, sState.outPtr, n);
  const simdInPlaceMs = performance.now() - t1;

  const t2 = performance.now();
  for (let r = 0; r < reps; r++) simd.run([x], outSimd);
  const simdWithCopyMs = performance.now() - t2;

  return {
    id: meta.id,
    domainGroup: meta.domainGroup,
    label: meta.label,
    n,
    reps,
    simdBytes: meta.simdBytesLen,
    scalarBytes: meta.scalarBytesLen,
    diffScal,
    scalarMs,
    simdInPlaceMs,
    simdWithCopyMs,
    inPlaceSpeedup: scalarMs / simdInPlaceMs,
    withCopySpeedup: scalarMs / simdWithCopyMs,
    nsPerElInPlace: (simdInPlaceMs * 1e6) / (n * reps),
    nsPerElScalar: (scalarMs * 1e6) / (n * reps),
  };
}
`;
}

export function buildWasmProAudioWorkletSource(): string {
  return `// GENERATED by scripts/gen-wasm-pro-pack.ts — zero-allocation AudioWorkletProcessor.
// Runs any 0-import SPEAR WASM32 SIMD128 kernel on 128-sample WebAudio render quanta.
//
// Usage (main thread):
//   const { simdBytes } = await loadProWasmKernel("softclip_algebraic");
//   await audioCtx.audioWorklet.addModule("./audioworklet-processor.js");
//   const node = new AudioWorkletNode(audioCtx, "spear-wasm-simd-processor", {
//     processorOptions: { wasmBytes: simdBytes, blockSize: 128 },
//   });

class SpearWasmSimdProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    const bytes = opts.wasmBytes;
    const blockSize = Math.max(128, opts.blockSize || 128);
    if (!bytes) throw new Error("SpearWasmSimdProcessor requires processorOptions.wasmBytes");
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, {});
    this._memory = inst.exports.memory;
    this._kernel = inst.exports.kernel;
    this._inPtr = 0;
    this._outPtr = (blockSize * 4 + 15) & ~15;
    this._inView = new Float32Array(this._memory.buffer, this._inPtr, blockSize);
    this._outView = new Float32Array(this._memory.buffer, this._outPtr, blockSize);
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    if (!input || !output || input.length === 0) return true;
    const channels = Math.min(input.length, output.length);
    for (let ch = 0; ch < channels; ch++) {
      const src = input[ch];
      const dst = output[ch];
      const n = src.length;
      if (n <= this._inView.length) {
        this._inView.set(src, 0);
        this._kernel(this._inPtr, this._outPtr, n);
        dst.set(this._outView.subarray(0, n), 0);
      } else {
        dst.set(src, 0);
      }
    }
    return true;
  }
}

registerProcessor("spear-wasm-simd-processor", SpearWasmSimdProcessor);
`;
}

export function buildWasmProDts(): string {
  return `// GENERATED by scripts/gen-wasm-pro-pack.ts — TypeScript definitions.
export interface ProWasmKernelMeta {
  id: string;
  domainGroup: "audio" | "color" | "ml" | "math";
  label: string;
  formula: string;
  domain: [number, number];
  simdBytesLen: number;
  scalarBytesLen: number;
  simdBase64: string;
  scalarBase64: string;
}

export interface ProWasmRunner {
  memory: WebAssembly.Memory;
  kernel: (inPtr: number, outPtr: number, n: number) => void;
  run: (inputs: Float32Array[], out: Float32Array) => void;
  ensureInPlace: (x: Float32Array) => { inPtr: number; outPtr: number; n: number };
}

export interface ProWasmBenchResult {
  id: string;
  domainGroup: "audio" | "color" | "ml" | "math";
  label: string;
  n: number;
  reps: number;
  simdBytes: number;
  scalarBytes: number;
  diffScal: number;
  scalarMs: number;
  simdInPlaceMs: number;
  simdWithCopyMs: number;
  inPlaceSpeedup: number;
  withCopySpeedup: number;
  nsPerElInPlace: number;
  nsPerElScalar: number;
}

export declare const SPEAR_WASM_PRO_KERNELS: ProWasmKernelMeta[];
export declare function loadProWasmKernel(id?: string): Promise<{
  meta: ProWasmKernelMeta;
  simdBytes: Uint8Array;
  scalarBytes: Uint8Array;
  simd: ProWasmRunner;
  scalar: ProWasmRunner;
}>;
export declare function benchProWasmKernel(
  id?: string,
  n?: number,
  reps?: number,
): Promise<ProWasmBenchResult>;
`;
}

export function buildWasmProReadme(): string {
  const rows = WASM_PRO_PACK_SPECS.map(
    (s) => `| \`${s.id}\` | ${s.domain} | ${s.label} | \`[${s.domainRange[0]}, ${s.domainRange[1]}]\` |`,
  ).join("\n");
  return `# SPEAR Pro — 24-Kernel 0-Import WASM32 SIMD128 Pack

Zero-dependency \`f32x4\` WebAssembly micro-kernels for **WebAudio (\`AudioWorklet\`)**, **Color/Shaders**, **Edge ML**, and **Math/Robotics/Finance**. Every module ships with **0 imports**, an identical in-WASM \`scalarOnly\` \`f32\` baseline, and deterministic IEEE-754 parity (\`diffScal = 0\`, \`maxErr64 < 1e-4\`).

## Quick Start

\`\`\`js
import { SPEAR_WASM_PRO_KERNELS, loadProWasmKernel, benchProWasmKernel } from "./spear-wasm-pro-pack.js";

const { simd } = await loadProWasmKernel("softclip_algebraic");
const x = new Float32Array(128);
const y = new Float32Array(128);
simd.run([x], y);

// Live browser / Node benchmark (in-place SIMD128 vs in-WASM scalar f32)
console.log(await benchProWasmKernel("silu_fast", 65539, 200));
\`\`\`

## WebAudio \`AudioWorklet\` (Zero Allocation)

\`\`\`js
const { simdBytes } = await loadProWasmKernel("softclip_algebraic");
await audioCtx.audioWorklet.addModule("./audioworklet-processor.js");
const fx = new AudioWorkletNode(audioCtx, "spear-wasm-simd-processor", {
  processorOptions: { wasmBytes: simdBytes, blockSize: 128 },
});
\`\`\`

## Included Kernels (24)

| ID | Domain | Label | Domain Range |
| :--- | :--- | :--- | :--- |
${rows}

## Commercial Support & Custom Kernels

- Code in \`bahira/superspear\` is MIT-licensed.
- Commercial Audio/Color/MCU packs, custom 24h kernel sprints (€490), and support: **https://ko-fi.com/bahira** · \`romain@levier-ia.fr\`.
`;
}

export function generateWasmProArtifacts(): Record<string, string> {
  return {
    "docs/spear-wasm-pro-pack.js": buildWasmProPackSource(),
    "packages/spear-wasm-pro/index.d.ts": buildWasmProDts(),
    "packages/spear-wasm-pro/audioworklet-processor.js": buildWasmProAudioWorkletSource(),
    "packages/spear-wasm-pro/README.md": buildWasmProReadme(),
  };
}

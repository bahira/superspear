# SPEAR Pro — 24-Kernel 0-Import WASM32 SIMD128 Pack

Zero-dependency `f32x4` WebAssembly micro-kernels for **WebAudio (`AudioWorklet`)**, **Color/Shaders**, **Edge ML**, and **Math/Robotics/Finance**. Every module ships with **0 imports**, an identical in-WASM `scalarOnly` `f32` baseline, and deterministic IEEE-754 parity (`diffScal = 0`, `maxErr64 < 1e-4`).

## Quick Start

```js
import { SPEAR_WASM_PRO_KERNELS, loadProWasmKernel, benchProWasmKernel } from "./spear-wasm-pro-pack.js";

const { simd } = await loadProWasmKernel("softclip_algebraic");
const x = new Float32Array(128);
const y = new Float32Array(128);
simd.run([x], y);

// Live browser / Node benchmark (in-place SIMD128 vs in-WASM scalar f32)
console.log(await benchProWasmKernel("silu_fast", 65539, 200));
```

## WebAudio `AudioWorklet` (Zero Allocation)

```js
const { simdBytes } = await loadProWasmKernel("softclip_algebraic");
await audioCtx.audioWorklet.addModule("./audioworklet-processor.js");
const fx = new AudioWorkletNode(audioCtx, "spear-wasm-simd-processor", {
  processorOptions: { wasmBytes: simdBytes, blockSize: 128 },
});
```

## Included Kernels (24)

| ID | Domain | Label | Domain Range |
| :--- | :--- | :--- | :--- |
| `softclip_rational` | audio | Rational Soft Clipper | `[-4, 4]` |
| `softclip_algebraic` | audio | Algebraic Soft Clipper | `[-4, 4]` |
| `cubic_waveshaper` | audio | Cubic Tube Waveshaper | `[-2, 2]` |
| `hard_knee_drive` | audio | Hard-Knee Saturation Drive | `[-4, 4]` |
| `asym_tube_bias` | audio | Asymmetric Tube Bias | `[-3, 3]` |
| `foldback_tri` | audio | Wavefolder Triangle | `[-2, 2]` |
| `aces_fit` | color | ACES Filmic Tonemap | `[0, 4]` |
| `uncharted2_tonemap` | color | Uncharted 2 Tonemap | `[0, 4]` |
| `reinhard_tonemap` | color | Reinhard Tonemap | `[0, 6]` |
| `srgb_decode_fast` | color | sRGB -> Linear (cubic) | `[0, 1]` |
| `srgb_encode_fast` | color | Linear -> sRGB (sqrt approx) | `[0, 1]` |
| `smoothstep_01` | color | Smoothstep [0, 1] | `[0, 1]` |
| `silu_fast` | ml | SiLU (algebraic) | `[-6, 6]` |
| `sigmoid_fast` | ml | Sigmoid (algebraic) | `[-6, 6]` |
| `gelu_fast` | ml | GELU (tanh-free algebraic) | `[-6, 6]` |
| `tanh_fast` | ml | tanh Padé [3/2] | `[-4, 4]` |
| `hard_swish` | ml | HardSwish (MobileNetV3) | `[-6, 6]` |
| `leaky_relu` | ml | Leaky ReLU (α=0.01) | `[-6, 6]` |
| `atan_unit_fast` | math | atan Padé [3/2] | `[-1, 1]` |
| `lorentz_gamma` | math | Lorentz Factor γ(β) | `[-0.95, 0.95]` |
| `kerr_deflection` | math | Kerr Light Deflection (2PN) | `[2.5, 20]` |
| `hill_n3` | math | Hill Dose-Response (n=3) | `[0, 6]` |
| `michaelis_menten` | math | Michaelis-Menten Kinetics | `[0, 8]` |
| `huber_loss_fast` | math | Huber Loss (δ=1, exact) | `[-4, 4]` |

## Commercial Support & Custom Kernels

- Code in `bahira/superspear` is MIT-licensed.
- Commercial Audio/Color/MCU packs, custom 24h kernel sprints (€490), and support: **https://ko-fi.com/bahira** · `romain@levier-ia.fr`.

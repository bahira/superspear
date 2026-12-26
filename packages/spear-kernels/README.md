# spear-kernels

[![npm](https://img.shields.io/npm/v/spear-kernels)](https://www.npmjs.com/package/spear-kernels)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![kernels](https://img.shields.io/badge/kernels-143-brightgreen.svg)](#kernels-143-audited)
[![fast slots](https://img.shields.io/badge/fast%20slots-79-brightgreen.svg)](#kernels-143-audited)
[![dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](package.json)

Every closed-form kernel discovered by the [SPEAR](https://github.com/bahira/superspear) symbolic
regression engine, published as a zero-dependency, fully self-contained package.
Each kernel ships four interchangeable backends plus metadata:

| Field | What it is |
|---|---|
| `precise.js` / `precise.eval` | standalone JS arrow-function (source derived from `eval` at load) |
| `precise.c` | CUDA C `__device__` source |
| `precise.py` | PyTorch source |
| `precise.wasmBase64` | compiled f64 WebAssembly module |
| `fast` | algebraic-only variant when one was discovered |
| `meta` | `metric`, `level`, `formulaCost`, `exactCost`, `speedupVsExact`, `vsIterative`, `cert` |

`precise` is the lowest-error champion. `fast` is the cheapest form that passed
level-2 validation, when one was discovered: an explicit accuracy/latency choice.

## Quick start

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

## Speed audit (MCP)

The `spear-mcp` server exposes `speed_audit`: one call returns a kernel's full
cost profile (energy, WCET critical path, cache working set, throughput/ILP,
numerical stability, GPU hierarchy, I/O compression, power/thermal), the nearest
hall-of-fame champions with their fast slots, a single bottleneck verdict and
ordered recommendations. Point any MCP client at the server, then ask:
*"audit silu"* or *"optimise this kernel: `sin(x) * exp(-x / 3)`"*. Static and
deterministic — cost units, never a wall-clock claim.

## Kernels (143 audited)

| Kernel | fast variant | speedup vs exact law |
|---|---|---|
| `silu` | yes | ×1.31 |
| `gelu` | yes | ×1.92 |
| `sigmoid` | yes | ×1.31 |
| `kv_cache` | — | — |
| `free_fall` | — | ×0.67 |
| `kepler` | yes | ×0.60 |
| `gaussian_cdf` | yes | ×1.48 |
| `damped_pendulum` | yes | — |
| `rl_distillation` | yes | ×1.62 |
| `lambert_w` | yes | ×0.73 |
| `rc_circuit` | yes | ×0.96 |
| `gaussian_kernel` | yes | ×0.96 |
| `diffusion_beta` | yes | — |
| `bilinear_interp` | yes | ×0.50 |
| `european_call` | yes | ×0.03 |
| `temporal_grad` | — | ×1.00 |
| `lorentz` | — | ×0.89 |
| `hill` | — | ×1.03 |
| `kerr` | yes | — |
| `lennard_jones` | — | ×1.00 |
| `damped_oscillation` | yes | ×1.00 |
| `logistic_growth` | yes | ×1.02 |
| `softplus` | yes | ×1.00 |
| `kdv_soliton` | yes | ×1.00 |
| `kerr_spin` | yes | — |
| `pendulum_hybrid` | — | — |
| `eigen3_sym` | yes | ×1.73 |
| `ik_reach` | yes | ×1.00 |
| `idm_following` | — | ×1.55 |
| `gemv4` | — | ×1.00 |
| `rope_rot` | — | ×0.98 |
| `gauss_shader` | yes | ×1.57 |
| `ema_smooth` | yes | ×1.00 |
| `smoothstep` | yes | ×1.25 |
| `srgb_gamma` | yes | ×1.38 |
| `tanh_sat` | yes | ×1.00 |
| `atan_unit` | yes | ×1.00 |
| `srgb_decode` | yes | ×1.03 |
| `erf_prob` | yes | ×1.30 |
| `huber_loss` | yes | ×0.56 |
| `cosh_curve` | yes | ×1.02 |
| `bessel_j0` | — | ×0.37 |
| `bessel_j1` | — | ×0.59 |
| `blackbody_r` | yes | ×1.49 |
| `aces_fit` | yes | ×0.62 |
| `logsumexp2` | yes | ×1.01 |
| `probit_quantile` | yes | ×0.03 |
| `pmt_finance` | yes | ×0.52 |
| `blackbody_g` | — | ×0.35 |
| `blackbody_b` | yes | ×0.81 |
| `bessel_j2` | yes | ×0.26 |
| `logit_ml` | — | ×1.08 |
| `kelly_criterion` | — | ×1.03 |
| `rsi_momentum` | — | ×1.04 |
| `implied_vol` | yes | — |
| `michaelis_menten` | — | ×1.04 |
| `temperature_softmax` | yes | ×1.01 |
| `doppler_effect` | yes | ×1.04 |
| `stefan_boltzmann` | — | ×0.75 |
| `mm1_queue_wait` | — | ×1.04 |
| `grover_amplitude` | — | ×0.96 |
| `concurrence_pure` | — | ×1.40 |
| `chsh_correlation` | — | ×0.95 |
| `legendre_p2` | — | ×1.67 |
| `laguerre_l2` | yes | ×2.00 |
| `asin_hard` | yes | ×0.96 |
| `qfi_dephasing` | — | ×0.79 |
| `amp_damp_fid` | yes | ×1.02 |
| `loschmidt_rate` | — | — |
| `bessel_i0e` | yes | — |
| `elliptic_k` | — | ×0.13 |
| `kepler_solver` | yes | — |
| `fast_exp_alu` | yes | ×0.92 |
| `fresnel_schlick` | — | ×1.33 |
| `rayleigh_phase` | yes | ×0.21 |
| `smootherstep` | — | ×0.75 |
| `fog_exp2` | — | ×0.96 |
| `back_ease_out` | yes | ×1.22 |
| `light_falloff_punctual` | yes | ×1.67 |
| `bias_slope` | — | ×1.00 |
| `uncharted2_tonemap` | yes | — |
| `mish` | yes | ×1.00 |
| `rope_freq` | — | ×1.00 |
| `bilateral_weight` | yes | ×1.50 |
| `bs_d1_sigma` | — | ×0.82 |
| `mel_scale` | — | ×1.62 |
| `bs_d2_sigma` | yes | ×1.57 |
| `a_weighting` | — | ×0.97 |
| `layernorm_scale` | — | ×0.50 |
| `swiglu_fused` | yes | ×1.00 |
| `kv_bytes_token` | — | — |
| `arrhenius_lnk` | — | — |
| `ggx_distribution` | — | — |
| `fp8_e4m3_decode` | yes | — |
| `slerp_weight` | — | — |
| `distance_modulus` | — | ×1.00 |
| `spring_settle` | — | — |
| `sqrt_lo` | — | — |
| `alpha_bar_cosine` | yes | — |
| `bm25_term` | — | — |
| `haversine_angle` | — | — |
| `dew_point` | yes | — |
| `cobb_douglas` | — | — |
| `log_win` | — | — |
| `ppo_clip` | yes | — |
| `adjusted_r2` | yes | — |
| `sha_ch` | — | — |
| `wind_power_mw` | yes | — |
| `elo_expectation` | yes | — |
| `moe_gate2` | yes | — |
| `biquad_lp_b0` | — | — |
| `sir_incidence` | — | — |
| `midi_to_hz` | yes | — |
| `exp_win_hi` | — | — |
| `dpo_logit` | yes | ×4.78 |
| `solar_elevation` | yes | ×1.14 |
| `repetition_penalty` | yes | ×0.83 |
| `hh_gate_m` | yes | — |
| `pursuit_curvature` | yes | ×1.19 |
| `airmass` | — | — |
| `web_mercator` | yes | ×8.63 |
| `bs_delta` | yes | ×4.80 |
| `cfg_rescale` | yes | ×0.58 |
| `nf4_dequant` | — | ×2.50 |
| `edit_distance` | — | — |
| `polyblep_saw` | — | — |
| `chacha_qr` | — | — |
| `gini` | — | ×1.88 |
| `gae_advantage` | yes | ×5.75 |
| `h2o_score` | yes | ×0.57 |
| `roc_auc` | — | ×2.67 |
| `oklab_L` | yes | ×2.19 |
| `montgomery_red` | — | — |
| `moe_aux_loss` | — | — |
| `radix_hit` | — | ×1.00 |
| `ece` | — | — |
| `rounded_box_sdf` | yes | — |
| `colebrook_f` | yes | — |
| `minp_renorm` | yes | ×1.00 |
| `jaro_winkler` | — | — |
| `goertzel_mag` | — | — |
| `simplex_noise` | — | ×2.13 |
| `karplus_gain` | yes | — |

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

## License

MIT.

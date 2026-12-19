# Top 50 - new task domains to farm with discovers

What the repo covers today (90 tasks, 7 domain files): LLM ops/activations, quantum,
finance, graphics/color, physics (classic ODEs and laws), rendering, audio.

What is NOT covered at all: diffusion/generative models, RL and alignment, MoE routing,
quantization, serving/KV, text similarity and IR, ML statistics, DSP, robotics/control,
geospatial, cryptography, biology, chemistry, astronomy, climatology/weather, energy,
music theory, UI animation, economics extras, games/probability.

Each item below is ONE new task idea, with its exact law, why it matters and an effort
tag: **S** = closed form, **M** = needs an iterative/DP reference or a trace, **L** = needs
a substantial reference implementation. Items marked `[new domain]` would get their own
file under `src/lib/spear/tasks/domains/`.

Farming one task means: TaskDef + dataset + exact law + domain + an audit pass
(`audit-scaffolds --strict`, `audit-champions --strict`), then a discover run judged with
`bench-multiseed.ts` (mean±std over seeds, not best-of-seeds).

## Top 50

**Shipped (batch 1, registry 90 → 111):** `alpha_bar_cosine` (diffusion), `ppo_clip` (RL),
`moe_gate2` (MoE), `fp8_e4m3_decode` (quantization), `kv_bytes_token` (serving),
`bm25_term` (text), `adjusted_r2` (stats), `biquad_lp_b0` (DSP), `slerp_weight` (robotics),
`ggx_distribution` (graphics), `haversine_angle` (geospatial), `sha_ch` (crypto),
`sir_incidence` (biology), `arrhenius_lnk` (chemistry), `distance_modulus` (astronomy),
`dew_point` (weather), `wind_power_mw` (energy), `midi_to_hz` (music),
`spring_settle` (UI), `cobb_douglas` (economics), `elo_expectation` (games).
They are registered and deterministic; as of the 2026-12-19 farm pass every one has a
ledger champion (seed 4242, weakest re-farmed on 4 seeds).

**Shipped (batch 2, registry 111 → 122):** `dpo_logit` (RL), `repetition_penalty`
(sampling), `pursuit_curvature` (robotics), `web_mercator` (geo), `solar_elevation` +
`airmass` (astronomy), `hh_gate_m` (biology), `bs_delta` (finance) in
`domains/expanded.ts`, farmed with seed 4242 (2 L5 solves, fast slots everywhere).

**Shipped (batch 3, registry 122 → 143):** the remaining 21 ideas in
`domains/top50-rest.ts` (CFG rescale, GAE, MoE aux loss, min-p, NF4, H2O, radix hit,
Jaro-Winkler, Levenshtein, ROC AUC, ECE, Goertzel, PolyBLEP, Oklab L, rounded-box SDF,
simplex+fbm, ChaCha QR, Montgomery, Colebrook, Karplus-Strong gain, Gini) - several
multi-variable with iterative/DP references. The Top-50 list is now fully shipped.

| # | Domain | Task idea | Exact law (sketch) | Why | Effort |
|---|--------|-----------|--------------------|-----|--------|
| 1 | Diffusion `[new domain]` | Cosine noise schedule | ᾱ(t) = cos²((t+0.008)/1.008 · π/2) | The schedule every modern diffusion model uses; nowhere in the repo | S |
| 2 | Diffusion | DDIM deterministic step | x̂₀ = (x_t − √(1−ᾱ_t) ε̂)/√ᾱ_t ; x_{t−1} = √ᾱ_{t−1} x̂₀ + √(1−ᾱ_{t−1}) ε̂ | Sampler core, pure algebra | S |
| 3 | Diffusion | CFG rescale | x = x_cfg · std(x_cond)/std(x_cfg) | The trick that stops over-saturation; std is a sqrt of a mean square | S |
| 4 | RL `[new domain]` | PPO clipped objective | min(r·A, clip(r, 1−ε, 1+ε)·A) | Half the LLM post-training stack, untested here | S |
| 5 | RL | GAE advantage | A_t = δ_t + γλ A_{t+1}, δ_t = r_t + γV_{t+1} − V_t | Recursive; good stress for a loop-free exact law | S |
| 6 | RL | DPO logit | −log σ(β[log(π_θ(y_w)/π_ref(y_w)) − log(π_θ(y_l)/π_ref(y_l))]) | The cheap alignment objective | S |
| 7 | MoE `[new domain]` | Top-k router gate | g_i = softmax(topk(logits))ᵢ, y = Σ g_i E_i(x) | Qwen4 is MoE; the repo has zero routing tasks | S |
| 8 | MoE | Load-balancing aux loss | L = E · Σ_e f_e · P_e (f = dispatch fraction, P = mean gate prob) | Standard training loss, closed form | S |
| 9 | Sampling | Min-p cutoff | keep token i iff p_i ≥ p_min · max_j p_j | Newest sampler knob in the wild | S |
| 10 | Sampling | Repetition penalty | logit_i /= c if logit_i > 0 else logit_i ·= c, for seen tokens | Every inference stack has it, with a sign branch | S |
| 11 | Quantization `[new domain]` | NF4 dequant | level = 16 quantiles of N(0,1) on [−1,1]; w = level[i] · absmax/scale | The 4-bit format behind QLoRA | S |
| 12 | Quantization | FP8 e4m3 decode | v = (−1)^s · 2^{e−7} · (1 + m/8) (no inf, NaN at 0x7F/0xFF) | Every Blackwell-class kernel path | S |
| 13 | Serving `[new domain]` | KV bytes per token + MFU | 2·L·H_kv·d·b bytes; MFU = achieved FLOP/s ÷ peak | Sizing math every serving question starts from | S |
| 14 | Serving | H2O KV eviction score | cumulative attention mass per token + a recent window (xeno variant 4.5·S + A + R) | Pairs with XENO-TOP50 #22 / issue #28 | M |
| 15 | Serving | Prefix-cache radix hit | longest common prefix depth in the radix tree × block size | Pure integer DP | M |
| 16 | NLP text `[new domain]` | Jaro-Winkler | sim = (m/|s1| + m/|s2| + (m − t/2)/m)/3, then + ℓ·0.1·(1−sim) | Fuzzy matching, no math domain yet | M |
| 17 | NLP text | BM25 term score | Σ IDF(q)·f(k1+1)/(f + k1(1−b + b·|d|/avgdl)), IDF = ln(1+(N−n+0.5)/(n+0.5)) | The RAG baseline everyone measures against | S |
| 18 | NLP text | Levenshtein distance | dp[i][j] = min(dp[i−1][j]+1, dp[i][j−1]+1, dp[i−1][j−1]+[a≠b]) | Classic DP; a real stress test for loop-free codegen | M |
| 19 | Stats `[new domain]` | ROC AUC (trapezoid) | Σ (TPR_i + TPR_{i−1})/2 · (FPR_i − FPR_{i−1}) | The metric behind every classifier claim | M |
| 20 | Stats | NDCG@k | Σ (2^rel − 1)/log2(i+1), normalized by the ideal ranking | Ranking quality, feeds the RAG story | S |
| 21 | Stats | ECE | Σ (n_b/N)·|acc_b − conf_b| | Calibration; cheap and very visual | S |
| 22 | DSP `[new domain]` | RBJ biquad low-pass | ω = 2πf/fs, α = sin ω/(2Q); b0 = (1−cos ω)/2, b1 = 1−cos ω, b2 = b0, a0 = 1+α, a1 = −2cos ω, a2 = 1−α | The one filter every audio code path needs | S |
| 23 | DSP | Goertzel magnitude | s_n = x_n + 2cos ω s_{n−1} − s_{n−2}; |X|² = s_N² + s_{N−1}² − 2cos ω s_N s_{N−1} | DTMF/pitch detection without an FFT | S |
| 24 | DSP | PolyBLEP sawtooth | y = 2t − 1 − blep(t, dt) with the piecewise polynomial residual | Band-limited oscillators; piecewise branch | S |
| 25 | Robotics `[new domain]` | Quaternion slerp | (sin((1−t)θ) q0 + sin(tθ) q1)/sin θ, θ = acos(dot), shortest-path sign flip | Every 3D pose pipeline | S |
| 26 | Robotics | Pure-pursuit curvature | κ = 2 sin α / L_d | Closed-form path tracking | S |
| 27 | Graphics | Oklab conversion | linear RGB → LMS (M1) → cbrt → Lab (M2); L = 0.2105 l' + 0.7936 m' − 0.0041 s' | Perceptually uniform color; the repo only has sRGB/ACES | S |
| 28 | Graphics | GGX + Smith BRDF | D = α²/(π((n·h)²(α²−1)+1)²); G = Smith-Schlick; F = Schlick | The PBR core; `fresnel_schlick` exists, the rest does not | S |
| 29 | Graphics | Rounded-box SDF + smooth min | d = length(max(|p|−b+r, 0)) − r; smin = min(a,b) − h²/4k, h = max(k−|a−b|, 0) | Shader workhorses, tiny and branchy | S |
| 30 | Graphics | Simplex noise 2D + fbm | 3-corner simplex contribution, 4 octaves with gain 0.5, lacunarity 2 | Procedural content; no noise task exists | M |
| 31 | Geospatial `[new domain]` | Haversine + initial bearing | a = sin²(Δφ/2) + cos φ1 cos φ2 sin²(Δλ/2); atan2 for the bearing | Map math, entirely new | S |
| 32 | Geospatial | Web-Mercator + tile index | y = ln(tan(π/4 + φ/2)); tile = floor((lon+180)/360 · 2^z) | GIS pipelines | S |
| 33 | Geospatial | Solar elevation (NOAA) | δ = asin(sin ε sin λ); sin h = sin φ sin δ + cos φ cos δ cos H | Sunrise/irradiance questions | M |
| 34 | Crypto `[new domain]` | ChaCha quarter round | a += b; d ^= a; d <<<= 16 (and the three others) | The PRNG behind many systems; integer modular ops | S |
| 35 | Crypto | SHA-256 compression primitives | Ch = (x∧y)⊕(¬x∧z); Maj; Σ0 = rotr2⊕rotr13⊕rotr22 | Bitwise kernels, a whole new op family | S |
| 36 | Crypto | Montgomery reduction | m = (T mod R) · N' mod R; t = (T + mN)/R | Big-integer multiply without division | M |
| 37 | Biology `[new domain]` | SIR infection + recovery | dS/dt = −βSI/N; dI/dt = βSI/N − γI | The epidemic model; pairs with `logistic_growth` | S |
| 38 | Biology | Hodgkin-Huxley gating | m∞ = α_m/(α_m+β_m) with α_m = 0.1(V+40)/(1−e^{−(V+40)/10}) | Biology's most famous nonlinearity | M |
| 39 | Chemistry `[new domain]` | Arrhenius + Nernst | k = A e^{−Ea/(RT)}; E = E° − (RT/nF) ln Q | Reaction kinetics and electrochem | S |
| 40 | Astronomy `[new domain]` | Magnitude/flux + distance modulus | m = −2.5 log10(F/F0); μ = m − M = 5 log10(d/10pc) | Astronomical photometry | S |
| 41 | Astronomy | Airmass (Kasten-Young) | 1/(sin h + 0.50572 (h + 6.07995)^{−1.6364}) | Observation planning | S |
| 42 | Fluid/Thermo | Colebrook friction factor | 1/√f = −2 log10(ε/(3.7D) + 2.51/(Re√f)) | Iterative implicit law, a real solve target | L |
| 43 | Weather `[new domain]` | Dew point + heat index | Magnus γ = ln(RH/100) + aT/(b+T); T_d = bγ/(a−γ); Rothfusz formula | Everyday meteorology | S |
| 44 | Energy `[new domain]` | Wind-turbine power + Betz | P = ½ρAv³ Cp, Cp_max = 16/27 | Renewable energy basics | S |
| 45 | Music | MIDI↔Hz + circle of fifths | f = 440·2^{(n−69)/12}; pitch class = (7·pc) mod 12 | Music theory, a friendly new domain | S |
| 46 | Music | Karplus-Strong string | y[n] = 0.5(y[n−N] + y[n−N−1]) · decay | Physical modeling, a delay-line recurrence | M |
| 47 | UI `[new domain]` | Damped spring + cubic-bezier solver | x(t) = e^{−ζωt}(A cos ω_d t + B sin ω_d t); bezier via Newton on x(t) | Frontend animation math | M |
| 48 | Finance extras | Black-Scholes greeks | Δ = N(d1); Γ = n(d1)/(Sσ√T); ν = S n(d1)√T | Extends `european_call`; high practical value | S |
| 49 | Economics | Gini coefficient | G = 1 − Σ (2(i−1)+1)·x_i / (n Σ x) over sorted x | Inequality metric, feeds the finance domain | M |
| 50 | Games/probability | Elo expectation + update | E = 1/(1 + 10^{(R_b−R_a)/400}); R_a' = R_a + K(S − E) | Chess, matchmaking, rating systems | S |

## Suggested first batch (10 tasks, 5 new domain files)

The smallest slice that proves the pattern end to end:

- `diffusion.ts`: #1 cosine schedule, #2 DDIM step
- `rl.ts`: #4 PPO clip, #5 GAE
- `moe.ts`: #7 top-k gate
- `graphics.ts`: #27 Oklab, #29 rounded-box SDF
- `geo.ts`: #31 haversine
- `music.ts`: #45 MIDI↔Hz
- `stats.ts`: #19 ROC AUC

All are S/M effort, all have a closed-form exact law, and none needs external data.

## Cost and risks

- Each new task needs a dataset builder and a domain for the probes; a wrong domain makes
  parity numbers lie (the kepler conditioning case already showed this).
- Farming is `budget × seeds` minutes: a 90-task registry at 5 seeds is already ~85 min per
  full pass, so judge new tasks with a fixed subset and `bench-multiseed.ts`.
- `[new domain]` files also touch `src/lib/spear/tasks/index.ts` (one import + one line).
- Results stay in the honest-band style: report mean±std across seeds, never one lucky run.

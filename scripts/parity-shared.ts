// Shared numerical-parity helpers for the C99 export audits.
// One source of truth for the per-kernel budgets, the deterministic probe grid
// and the relative-error metric, so export-audit and test-c99-export cannot
// drift apart.

/**
 * Per-kernel float32-vs-float64 parity budgets (relative). Default is 1e-4.
 *
 * What the audits compare: the MISRA-C export is `float` (f32, MISRA dir 4.5
 * fixed-width) while the WASM reference backend is entirely f64. So a non-zero
 * gap is EXPECTED — it is the float width, not an export defect. f32 carries
 * ~7 significant digits (~6e-8 relative), and error grows with the depth of
 * the expression and with any argument reduction inside libm calls.
 *
 * Verified directly: recompiling `smoothstep` as f32 and f64 side by side in C
 * gives 1.4e-7 on its [0,1] domain, confirming the emitted C is faithful and
 * the residual is float width alone.
 *
 * Entries below exceed the default for a documented numerical reason, so
 * widening a budget stays a reviewable act instead of a silent threshold bump.
 */
export const PARITY_BUDGET: Record<string, number> = {
  // cos() of an argument near 1024: f32 rounding of the argument is amplified
  // by trigonometric argument reduction (measured 1.9e-5 argument error ->
  // 3.0e-6 output error, growing with the argument).
  rope_freq: 1e-3,
  // Deep polynomial/transcendental chains evaluated over wide output ranges
  // (cosh_curve peaks ~1.7e3, mel_scale ~2.8e3 mels): f32 rounding accumulates
  // across the expression, staying ~4 orders of magnitude below the values
  // themselves.
  cosh_curve: 1e-3,
  mel_scale: 1e-3,
  smoothstep: 1e-3,
  srgb_decode: 1e-3,
  // Wall-assault champions (PR #2) are cancellation-limited: near-perfect in
  // f64, ~4 digits gone in f32, because the win comes from *subtracting*
  // near-equal quantities.
  //   blackbody_b 3.2e-4 — min/max-gated ln branch: 255 − cap leaves little
  //                        headroom above the clamp, so f32 rounding of the
  //                        gate argument is amplified by the switch itself.
  //   bessel_j2  1.4e-4 — J₂ = (2/x)·J₁ − J₀ recurrence: textbook
  //                        catastrophic cancellation as x → 0.
  //   blackbody_r 1.1e-4 — exp(−0.133·log(max(T/100,66) − 60)) subtracts 60
  //                        from T/100 before the log, losing digits at the
  //                        cold end where the argument approaches 0.06.
  // Same physics as the entries above, same bucket: documented, not waved
  // through. f32 consumers must read test-f32-degradation.ts before shipping
  // any of these three as an "exact" kernel.
  blackbody_b: 1e-3,
  bessel_j2: 1e-3,
  blackbody_r: 1e-3,
  // The C exporter rounds every constant to 6 decimals. diffusion_beta is a
  // squared cosine whose output crosses zero, so that absolute rounding is
  // normalised by max(1e-3, |out|) and reaches 1.8e-4. A double-precision build
  // of the SAME emitted C still differs from the WASM reference by 1.07e-4,
  // i.e. this is constant rounding, not f32 width: no budget below 1e-4 can be
  // met near the zero crossing.
  diffusion_beta: 1e-3,
  // Multi-variable regression task: the export audit samples every variable in
  // the task-wide band [0.3, 60] (min/max over all inputs), while the physical
  // ranges are r∈[10,60] m, v∈[3,25] m/s, cp∈[0.3,0.59]. Probing cp and v an
  // order of magnitude outside their envelope pushes the champion's
  // multiplicative chain (v²·r·cp·(r·v)) out of its fitted region, where the
  // wide dynamic range amplifies f32 rounding: measured 1.5e-4, MISRA✓ gcc✓.
  // Conditioning of the probe grid, not an export defect.
  wind_power_mw: 1e-3,
  // The audited search snapshot contains a rational champion whose denominator
  // (-0.0565 + 0.010836·x²) has two real zeros INSIDE the probe band, at
  // x ≈ ±2.28: f32 and f64 land on different sides of a near-pole, so the gap
  // measures the pole, not the export. MISRA✓, gcc✓. Measured 3.3e-2.
  elo_expectation: 5e-2,
  // The exact law has a removable singularity at V = -40:
  //   alpha_m = 0.1u/(1-e^{-u/10}), u = V+40
  // Probed near it, 1-e^{-u/10} cancels in f32. Measured relative error of the
  // law ITSELF, f32 vs f64: 2.2e-4 at u=1e-3, 1.4e-3 at u=1e-4, 1.3e-2 at
  // u=1e-5. The farmed champions are also piecewise min/max: near a kink f32
  // rounding flips the selected branch, a finite jump independent of the
  // export (8.8e-3 on one run, 2.8e-2 on another). MISRA✓, gcc✓, f64
  // WASM↔JS exact.
  hh_gate_m: 5e-2,
  // Deep f32 chains on the Top-50 batch-3 tasks, just over the default:
  // moe_aux_loss 1.1e-4 (nested multiplies over four inputs), jaro_winkler
  // 2.7e-4 (three protected divisions). MISRA✓, gcc✓; the f64 WASM↔JS path is
  // exact, so the gap is float width accumulated across the chain.
  moe_aux_loss: 1e-3,
  jaro_winkler: 1e-3,
  // Piecewise max/abs champion: next to the kink f32 rounding selects a
  // different branch than f64, a finite jump independent of the export.
  // MISRA✓, gcc✓, f64 WASM↔JS exact. Measured 1.04e-4 (C99 export audit) and
  // 1.0e-4 (WASM parity audit).
  rounded_box_sdf: 1e-3,
};

export function budgetFor(id: string): number {
  return PARITY_BUDGET[id] ?? 1e-4;
}

/** Deterministic PRNG (mulberry32): same seed ⇒ same probe grid, forever. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * `count` probe points, each variable sampled INDEPENDENTLY across [lo, hi].
 * The previous audit gave every variable the same value on every call, which
 * never exercised the cross terms of a multi-variable kernel.
 */
export function sampleGrid(nVars: number, lo: number, hi: number, count: number, seed: number): number[][] {
  const rand = mulberry32(seed);
  return Array.from({ length: count }, () => Array.from({ length: nVars }, () => lo + (hi - lo) * rand()));
}

/**
 * Relative C↔reference error, normalised by max(1e-3, |ref|) so large outputs
 * (mel_scale ~2840, cosh_curve ~1740) do not turn f32 width into a fake defect,
 * while near-zero outputs still get a meaningful denominator.
 * Returns null when both sides are non-finite (same-side overflow: nothing to
 * compare); returns Infinity when only one side is.
 */
export function parityError(c: number, ref: number): number | null {
  const cFinite = Number.isFinite(c);
  const refFinite = Number.isFinite(ref);
  if (!cFinite && !refFinite) return null;
  if (!cFinite || !refFinite) return Infinity;
  return Math.abs(c - ref) / Math.max(1e-3, Math.abs(ref));
}

import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import { evaluateScalar, type SpearNode } from "../../engine";
import * as S from "../shared";

// Top-50 batch 3 (docs/NEW-DOMAINS-TOP50.md): the 21 remaining ideas, several of
// them multi-variable or with an iterative/DP reference - exactly the "M" cases
// the list calls a stress test for loop-free codegen.

const verifyAt =
  (law: (v: Record<string, Float64Array>, i: number) => number, point: Record<string, number>, tol = 0.05) =>
  (node: SpearNode): string | null => {
    const c = evaluateScalar(node, point);
    const arrs = Object.fromEntries(Object.entries(point).map(([k, val]) => [k, Float64Array.of(val)]));
    const e = law(arrs, 0);
    return Number.isFinite(c) && Math.abs(c - e) <= tol * Math.abs(e) + 1e-9 ? `${c.toFixed(4)} (exact ${e.toFixed(4)})` : null;
  };

// ---- 2D simplex noise + fbm (deterministic permutation) ----
const F2 = 0.5 * (Math.sqrt(3) - 1);
const G2 = (3 - Math.sqrt(3)) / 6;
const GRAD2 = [[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]];
const PERM = new Uint8Array(512);
{
  const p = Array.from({ length: 256 }, (_, i) => i);
  let s = 1234567;
  for (let i = 255; i > 0; i--) {
    s = (s * 1103515245 + 12345) % 2147483648;
    const j = s % (i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  for (let i = 0; i < 512; i++) PERM[i] = p[i & 255];
}
function simplex2(x: number, y: number): number {
  const sk = (x + y) * F2;
  const i = Math.floor(x + sk);
  const j = Math.floor(y + sk);
  const tk = (i + j) * G2;
  const x0 = x - (i - tk);
  const y0 = y - (j - tk);
  const i1 = x0 > y0 ? 1 : 0;
  const j1 = x0 > y0 ? 0 : 1;
  const corner = (xx: number, yy: number, gi: number): number => {
    let t = 0.5 - xx * xx - yy * yy;
    if (t < 0) return 0;
    t *= t;
    const g = GRAD2[gi & 7];
    return t * t * (g[0] * xx + g[1] * yy);
  };
  const ii = i & 255;
  const jj = j & 255;
  return 70 * (
    corner(x0, y0, PERM[ii + PERM[jj]]) +
    corner(x0 - i1 + G2, y0 - j1 + G2, PERM[ii + i1 + PERM[jj + j1]]) +
    corner(x0 - 1 + 2 * G2, y0 - 1 + 2 * G2, PERM[ii + 1 + PERM[jj + 1]])
  );
}
const fbm2 = (x: number, y: number): number => simplex2(x, y) + 0.5 * simplex2(2 * x, 2 * y) + 0.25 * simplex2(4 * x, 4 * y);

// ---- Colebrook: implicit friction factor, solved by fixed point ----
const colebrook = (Re: number, rr: number): number => {
  let f = 0.02;
  for (let k = 0; k < 8; k++) {
    const inv = -2 * Math.log10(rr / 3.7 + 2.51 / (Re * Math.sqrt(f)));
    f = 1 / (inv * inv);
  }
  return f;
};

const invMod = (a: number, m: number): number => {
  let [or, r] = [a % m, m];
  let [os, s] = [1, 0];
  while (r !== 0) {
    const q = Math.floor(or / r);
    [or, r] = [r, or - q * r];
    [os, s] = [s, os - q * s];
  }
  return ((os % m) + m) % m;
};
const rotl = (v: number, n: number): number => ((v << n) | (v >>> (32 - n))) >>> 0;

export function defs(): TaskDef[] {
  return [
    // #3 Diffusion - CFG rescale: x = x_cfg * std(cond)/std(cfg), std as sqrt(ms).
    buildRegressionTask({
      id: "cfg_rescale",
      title: "Diffusion · rescale CFG",
      subtitle: "x_cfg·√(ms_cond/ms_cfg), ms ∈ [0.5,4]",
      groundTruth: "x = x_cfg · σ(x_cond)/σ(x_cfg)",
      rows: 400,
      varNames: ["xcfg", "msc", "msf"],
      build: () => S.sampleGrid("cfg_rescale", [
        { name: "xcfg", lo: 0.5, hi: 2 },
        { name: "msc", lo: 0.5, hi: 4 },
        { name: "msf", lo: 0.5, hi: 4 },
      ], 400, (v, i) => v.xcfg[i] * Math.sqrt(v.msc[i] / v.msf[i])),
      trueLaw: (v, i) => v.xcfg[i] * Math.sqrt(v.msc[i] / v.msf[i]),
      exactCost: 7, // sqrt 2 + div 4 + mul 1
      verify: verifyAt((v, i) => v.xcfg[i] * Math.sqrt(v.msc[i] / v.msf[i]), { xcfg: 1.2, msc: 2, msf: 1 }),
    }),
    // #5 RL - GAE over an 8-step horizon with constant delta: geometric sum.
    buildRegressionTask({
      id: "gae_advantage",
      title: "RL · avantage GAE",
      subtitle: "δ·Σ(γλ)^k, horizon 8, γλ ∈ [0.5,0.99]",
      groundTruth: "A_t = δ_t + γλ·A_{t+1} ⇒ A = δ(1−(γλ)^8)/(1−γλ)",
      rows: 400,
      varNames: ["delta", "gi"],
      build: () => S.sampleGrid("gae_advantage", [
        { name: "delta", lo: -2, hi: 2 },
        { name: "gi", lo: 0.5, hi: 0.99 },
      ], 400, (v, i) => v.delta[i] * (1 - v.gi[i] ** 8) / (1 - v.gi[i])),
      trueLaw: (v, i) => v.delta[i] * (1 - v.gi[i] ** 8) / (1 - v.gi[i]),
      exactCost: 46, // pow 40 + sub + div 4 + mul
      verify: verifyAt((v, i) => v.delta[i] * (1 - v.gi[i] ** 8) / (1 - v.gi[i]), { delta: 1, gi: 0.9 }),
    }),
    // #8 MoE - load-balancing auxiliary loss, 2 experts.
    buildRegressionTask({
      id: "moe_aux_loss",
      title: "MoE · perte d'équilibrage",
      subtitle: "E·(f₁P₁+(1−f₁)(1−P₁)), 2 experts",
      groundTruth: "L = E · Σ_e f_e · P_e",
      rows: 400,
      varNames: ["E", "f1", "P1"],
      build: () => S.sampleGrid("moe_aux_loss", [
        { name: "E", lo: 2, hi: 32 },
        { name: "f1", lo: 0.1, hi: 0.9 },
        { name: "P1", lo: 0.1, hi: 0.9 },
      ], 400, (v, i) => v.E[i] * (v.f1[i] * v.P1[i] + (1 - v.f1[i]) * (1 - v.P1[i]))),
      trueLaw: (v, i) => v.E[i] * (v.f1[i] * v.P1[i] + (1 - v.f1[i]) * (1 - v.P1[i])),
      exactCost: 8, // 4 mul + 4 add
      verify: verifyAt((v, i) => v.E[i] * (v.f1[i] * v.P1[i] + (1 - v.f1[i]) * (1 - v.P1[i])), { E: 8, f1: 0.5, P1: 0.5 }),
    }),
    // #9 Sampling - min-p cutoff then renormalise over the two survivors.
    buildRegressionTask({
      id: "minp_renorm",
      title: "Sampling · min-p renormalisé",
      subtitle: "relu(p−t)/(relu(p−t)+relu(q−t)), t=pmin·max(p,q)",
      groundTruth: "keep iff p_i ≥ p_min·max_j p_j, then renormalise",
      rows: 400,
      varNames: ["p", "q", "pmin"],
      build: () => S.sampleGrid("minp_renorm", [
        { name: "p", lo: 0.2, hi: 0.9 },
        { name: "q", lo: 0.05, hi: 0.6 },
        { name: "pmin", lo: 0.05, hi: 0.5 },
      ], 400, (v, i) => {
        const t = v.pmin[i] * Math.max(v.p[i], v.q[i]);
        const rp = Math.max(v.p[i] - t, 0);
        const rq = Math.max(v.q[i] - t, 0);
        return rp + rq > 1e-12 ? rp / (rp + rq) : 0.5;
      }),
      trueLaw: (v, i) => {
        const t = v.pmin[i] * Math.max(v.p[i], v.q[i]);
        const rp = Math.max(v.p[i] - t, 0);
        const rq = Math.max(v.q[i] - t, 0);
        return rp + rq > 1e-12 ? rp / (rp + rq) : 0.5;
      },
      exactCost: 11, // max + mul + 2 relu + 2 sub + add + div 4
      verify: verifyAt((v, i) => {
        const t = v.pmin[i] * Math.max(v.p[i], v.q[i]);
        const rp = Math.max(v.p[i] - t, 0);
        const rq = Math.max(v.q[i] - t, 0);
        return rp + rq > 1e-12 ? rp / (rp + rq) : 0.5;
      }, { p: 0.6, q: 0.3, pmin: 0.2 }),
    }),
    // #11 Quantization - NF4 symmetric dequant.
    buildRegressionTask({
      id: "nf4_dequant",
      title: "Quantification · déquant NF4",
      subtitle: "w = q·absmax/7, q ∈ [−8,7]",
      groundTruth: "w = level · absmax / scale",
      rows: 400,
      varNames: ["q", "absmax"],
      build: () => S.sampleGrid("nf4_dequant", [
        { name: "q", lo: -8, hi: 7 },
        { name: "absmax", lo: 0.1, hi: 2 },
      ], 400, (v, i) => v.q[i] * v.absmax[i] / 7),
      trueLaw: (v, i) => v.q[i] * v.absmax[i] / 7,
      exactCost: 5, // mul + div 4
      verify: verifyAt((v, i) => v.q[i] * v.absmax[i] / 7, { q: 3, absmax: 1.5 }),
    }),
    // #14 Serving - H2O eviction score (xeno variant).
    buildRegressionTask({
      id: "h2o_score",
      title: "Serving · score d'éviction H2O",
      subtitle: "4.5·S + A + R (masse cumulée, attention, fenêtre récente)",
      groundTruth: "score = 4.5·S + A + R",
      rows: 400,
      varNames: ["S", "A", "R"],
      build: () => S.sampleGrid("h2o_score", [
        { name: "S", lo: 0, hi: 1 },
        { name: "A", lo: 0, hi: 1 },
        { name: "R", lo: 0, hi: 1 },
      ], 400, (v, i) => 4.5 * v.S[i] + v.A[i] + v.R[i]),
      trueLaw: (v, i) => 4.5 * v.S[i] + v.A[i] + v.R[i],
      exactCost: 4, // 2 mul + 2 add
      verify: verifyAt((v, i) => 4.5 * v.S[i] + v.A[i] + v.R[i], { S: 0.5, A: 0.3, R: 0.2 }),
    }),
    // #15 Serving - prefix-cache radix hit: tokens saved.
    buildRegressionTask({
      id: "radix_hit",
      title: "Serving · hit de préfixe radix",
      subtitle: "profondeur·taille de bloc",
      groundTruth: "tokens sauvés = depth · block_size",
      rows: 400,
      varNames: ["depth", "block"],
      build: () => S.sampleGrid("radix_hit", [
        { name: "depth", lo: 1, hi: 64 },
        { name: "block", lo: 4, hi: 64 },
      ], 400, (v, i) => v.depth[i] * v.block[i]),
      trueLaw: (v, i) => v.depth[i] * v.block[i],
      exactCost: 1,
      verify: verifyAt((v, i) => v.depth[i] * v.block[i], { depth: 8, block: 16 }),
    }),
    // #16 NLP - Jaro-Winkler similarity.
    buildRegressionTask({
      id: "jaro_winkler",
      title: "Texte · Jaro-Winkler",
      subtitle: "m, longueurs, transpositions, préfixe",
      groundTruth: "sim = (m/|s1| + m/|s2| + (m−t/2)/m)/3, puis + ℓ·0.1·(1−sim)",
      rows: 400,
      varNames: ["m", "l1", "l2", "t", "ell"],
      build: () => S.sampleGrid("jaro_winkler", [
        { name: "m", lo: 1, hi: 8 },
        { name: "l1", lo: 8, hi: 16 },
        { name: "l2", lo: 8, hi: 16 },
        { name: "t", lo: 0, hi: 4 },
        { name: "ell", lo: 0, hi: 4 },
      ], 400, (v, i) => {
        const sim = (v.m[i] / v.l1[i] + v.m[i] / v.l2[i] + (v.m[i] - v.t[i] / 2) / v.m[i]) / 3;
        return sim + v.ell[i] * 0.1 * (1 - sim);
      }),
      trueLaw: (v, i) => {
        const sim = (v.m[i] / v.l1[i] + v.m[i] / v.l2[i] + (v.m[i] - v.t[i] / 2) / v.m[i]) / 3;
        return sim + v.ell[i] * 0.1 * (1 - sim);
      },
      exactCost: 22, // 3 div (12) + adds/muls
      verify: verifyAt((v, i) => {
        const sim = (v.m[i] / v.l1[i] + v.m[i] / v.l2[i] + (v.m[i] - v.t[i] / 2) / v.m[i]) / 3;
        return sim + v.ell[i] * 0.1 * (1 - sim);
      }, { m: 4, l1: 10, l2: 12, t: 1, ell: 2 }),
    }),
    // #18 NLP - Levenshtein DP over 3-symbol strings.
    buildRegressionTask({
      id: "edit_distance",
      title: "Texte · distance de Levenshtein",
      subtitle: "DP 3×3 sur chaînes de symboles {0,1,2}",
      groundTruth: "dp[i][j] = min(dp[i−1][j]+1, dp[i][j−1]+1, dp[i−1][j−1]+[a≠b])",
      rows: 400,
      varNames: ["a0", "a1", "a2", "b0", "b1", "b2"],
      build: () => {
        const g = S.sampleGrid("edit_distance", [
          { name: "a0", lo: 0, hi: 2.999 }, { name: "a1", lo: 0, hi: 2.999 }, { name: "a2", lo: 0, hi: 2.999 },
          { name: "b0", lo: 0, hi: 2.999 }, { name: "b1", lo: 0, hi: 2.999 }, { name: "b2", lo: 0, hi: 2.999 },
        ], 400, (v, i) => {
          const a = [v.a0[i], v.a1[i], v.a2[i]].map(Math.floor);
          const b = [v.b0[i], v.b1[i], v.b2[i]].map(Math.floor);
          let prev = [0, 1, 2, 3];
          for (let r = 1; r <= 3; r++) {
            const cur = [r, 0, 0, 0];
            for (let c = 1; c <= 3; c++) cur[c] = Math.min(prev[c] + 1, cur[c - 1] + 1, prev[c - 1] + (a[r - 1] === b[c - 1] ? 0 : 1));
            prev = cur;
          }
          return prev[3];
        });
        return g;
      },
      trueLaw: (v, i) => {
        const a = [v.a0[i], v.a1[i], v.a2[i]].map(Math.floor);
        const b = [v.b0[i], v.b1[i], v.b2[i]].map(Math.floor);
        let prev = [0, 1, 2, 3];
        for (let r = 1; r <= 3; r++) {
          const cur = [r, 0, 0, 0];
          for (let c = 1; c <= 3; c++) cur[c] = Math.min(prev[c] + 1, cur[c - 1] + 1, prev[c - 1] + (a[r - 1] === b[c - 1] ? 0 : 1));
          prev = cur;
        }
        return prev[3];
      },
      exactCost: 50, // 9 DP cells x ~5 ops
      verify: (node) => {
        const c = evaluateScalar(node, { a0: 0, a1: 1, a2: 2, b0: 0, b1: 2, b2: 2 });
        return Number.isFinite(c) && Math.abs(c - 1) < 0.5 ? `d=${c.toFixed(2)} (exact 1)` : null;
      },
    }),
    // #19 Stats - ROC AUC by the trapezoid rule on a 3-point curve.
    buildRegressionTask({
      id: "roc_auc",
      title: "Stats · ROC AUC (trapèzes)",
      subtitle: "courbe à 3 points (0,0),(f1,t1),(1,1)",
      groundTruth: "Σ (TPR_i + TPR_{i−1})/2 · ΔFPR",
      rows: 400,
      varNames: ["t1", "f1"],
      build: () => S.sampleGrid("roc_auc", [
        { name: "t1", lo: 0, hi: 1 },
        { name: "f1", lo: 0, hi: 1 },
      ], 400, (v, i) => (v.t1[i] * v.f1[i]) / 2 + ((v.t1[i] + 1) * (1 - v.f1[i])) / 2),
      trueLaw: (v, i) => (v.t1[i] * v.f1[i]) / 2 + ((v.t1[i] + 1) * (1 - v.f1[i])) / 2,
      exactCost: 8, // 3 mul + 2 add + muls by 0.5
      verify: verifyAt((v, i) => (v.t1[i] * v.f1[i]) / 2 + ((v.t1[i] + 1) * (1 - v.f1[i])) / 2, { t1: 0.8, f1: 0.3 }),
    }),
    // #21 Stats - expected calibration error, 2 equal-weight bins.
    buildRegressionTask({
      id: "ece",
      title: "Stats · ECE (2 bins)",
      subtitle: "½|a₁−c₁| + ½|a₂−c₂|",
      groundTruth: "ECE = Σ (n_b/N)·|acc_b − conf_b|",
      rows: 400,
      varNames: ["a1", "c1", "a2", "c2"],
      build: () => S.sampleGrid("ece", [
        { name: "a1", lo: 0, hi: 1 }, { name: "c1", lo: 0, hi: 1 },
        { name: "a2", lo: 0, hi: 1 }, { name: "c2", lo: 0, hi: 1 },
      ], 400, (v, i) => 0.5 * Math.abs(v.a1[i] - v.c1[i]) + 0.5 * Math.abs(v.a2[i] - v.c2[i])),
      trueLaw: (v, i) => 0.5 * Math.abs(v.a1[i] - v.c1[i]) + 0.5 * Math.abs(v.a2[i] - v.c2[i]),
      exactCost: 7, // 2 abs + 2 sub + 2 mul + add
      verify: verifyAt((v, i) => 0.5 * Math.abs(v.a1[i] - v.c1[i]) + 0.5 * Math.abs(v.a2[i] - v.c2[i]), { a1: 0.9, c1: 0.7, a2: 0.4, c2: 0.6 }),
    }),
    // #23 DSP - Goertzel magnitude squared.
    buildRegressionTask({
      id: "goertzel_mag",
      title: "DSP · magnitude Goertzel",
      subtitle: "|X|² = s_N² + s_{N−1}² − 2cos ω·s_N·s_{N−1}",
      groundTruth: "|X|² = s_N² + s_{N−1}² − 2cos(ω)·s_N·s_{N−1}",
      rows: 400,
      varNames: ["sN", "sP", "w"],
      build: () => S.sampleGrid("goertzel_mag", [
        { name: "sN", lo: -2, hi: 2 },
        { name: "sP", lo: -2, hi: 2 },
        { name: "w", lo: 0.2, hi: 3.1 },
      ], 400, (v, i) => v.sN[i] * v.sN[i] + v.sP[i] * v.sP[i] - 2 * Math.cos(v.w[i]) * v.sN[i] * v.sP[i]),
      trueLaw: (v, i) => v.sN[i] * v.sN[i] + v.sP[i] * v.sP[i] - 2 * Math.cos(v.w[i]) * v.sN[i] * v.sP[i],
      exactCost: 26, // cos 20 + 4 mul + 2 add
      verify: verifyAt((v, i) => v.sN[i] * v.sN[i] + v.sP[i] * v.sP[i] - 2 * Math.cos(v.w[i]) * v.sN[i] * v.sP[i], { sN: 1, sP: 0.5, w: 1 }),
    }),
    // #24 DSP - PolyBLEP sawtooth residual.
    buildRegressionTask({
      id: "polyblep_saw",
      title: "DSP · sawtooth PolyBLEP",
      subtitle: "y = 2t−1 − blep(t, dt), t ∈ [0,1]",
      groundTruth: "y = 2t − 1 − blep(t, dt)",
      rows: 400,
      varNames: ["t", "dt"],
      build: () => S.sampleGrid("polyblep_saw", [
        { name: "t", lo: 0, hi: 1 },
        { name: "dt", lo: 0.01, hi: 0.2 },
      ], 400, (v, i) => {
        const t = v.t[i], dt = v.dt[i];
        let b = 0;
        if (t < dt) { const x = t / dt; b = x + x - x * x - 1; }
        else if (t > 1 - dt) { const x = (t - 1) / dt; b = x * x + x + x + 1; }
        return 2 * t - 1 - b;
      }),
      trueLaw: (v, i) => {
        const t = v.t[i], dt = v.dt[i];
        let b = 0;
        if (t < dt) { const x = t / dt; b = x + x - x * x - 1; }
        else if (t > 1 - dt) { const x = (t - 1) / dt; b = x * x + x + x + 1; }
        return 2 * t - 1 - b;
      },
      exactCost: 14, // div 4 + ~8 ops + branch
      verify: verifyAt((v, i) => {
        const t = v.t[i], dt = v.dt[i];
        let b = 0;
        if (t < dt) { const x = t / dt; b = x + x - x * x - 1; }
        else if (t > 1 - dt) { const x = (t - 1) / dt; b = x * x + x + x + 1; }
        return 2 * t - 1 - b;
      }, { t: 0.5, dt: 0.1 }),
    }),
    // #27 Graphics - Oklab lightness.
    buildRegressionTask({
      id: "oklab_L",
      title: "Graphique · Oklab L",
      subtitle: "RGB linéaire → LMS → cbrt → L",
      groundTruth: "L = 0.2105·l' + 0.7936·m' − 0.0041·s', l = M1·rgb, l' = cbrt(l)",
      rows: 400,
      varNames: ["r", "g", "b"],
      build: () => S.sampleGrid("oklab_L", [
        { name: "r", lo: 0, hi: 1 }, { name: "g", lo: 0, hi: 1 }, { name: "b", lo: 0, hi: 1 },
      ], 400, (v, i) => {
        const l = 0.4122214708 * v.r[i] + 0.5363325363 * v.g[i] + 0.0514459929 * v.b[i];
        const m = 0.2119034982 * v.r[i] + 0.6806995451 * v.g[i] + 0.1073969566 * v.b[i];
        const s = 0.0883024619 * v.r[i] + 0.2817188376 * v.g[i] + 0.6299787005 * v.b[i];
        return 0.2104542553 * Math.cbrt(l) + 0.793617785 * Math.cbrt(m) - 0.0040720468 * Math.cbrt(s);
      }),
      trueLaw: (v, i) => {
        const l = 0.4122214708 * v.r[i] + 0.5363325363 * v.g[i] + 0.0514459929 * v.b[i];
        const m = 0.2119034982 * v.r[i] + 0.6806995451 * v.g[i] + 0.1073969566 * v.b[i];
        const s = 0.0883024619 * v.r[i] + 0.2817188376 * v.g[i] + 0.6299787005 * v.b[i];
        return 0.2104542553 * Math.cbrt(l) + 0.793617785 * Math.cbrt(m) - 0.0040720468 * Math.cbrt(s);
      },
      exactCost: 140, // 3 cbrt (~pow 40) + 9 mul + 6 add + 3 mul + 2 add
      verify: verifyAt((v, i) => {
        const l = 0.4122214708 * v.r[i] + 0.5363325363 * v.g[i] + 0.0514459929 * v.b[i];
        const m = 0.2119034982 * v.r[i] + 0.6806995451 * v.g[i] + 0.1073969566 * v.b[i];
        const s = 0.0883024619 * v.r[i] + 0.2817188376 * v.g[i] + 0.6299787005 * v.b[i];
        return 0.2104542553 * Math.cbrt(l) + 0.793617785 * Math.cbrt(m) - 0.0040720468 * Math.cbrt(s);
      }, { r: 0.5, g: 0.4, b: 0.3 }),
    }),
    // #29 Graphics - rounded-box SDF, 1D slice.
    buildRegressionTask({
      id: "rounded_box_sdf",
      title: "Graphique · SDF boîte arrondie",
      subtitle: "max(|x|−b+r,0) − r",
      groundTruth: "d = length(max(|p|−b+r, 0)) − r (1D)",
      rows: 400,
      varNames: ["x", "b", "r"],
      build: () => S.sampleGrid("rounded_box_sdf", [
        { name: "x", lo: -2, hi: 2 },
        { name: "b", lo: 0.2, hi: 1.5 },
        { name: "r", lo: 0.05, hi: 0.2 },
      ], 400, (v, i) => Math.max(Math.abs(v.x[i]) - v.b[i] + v.r[i], 0) - v.r[i]),
      trueLaw: (v, i) => Math.max(Math.abs(v.x[i]) - v.b[i] + v.r[i], 0) - v.r[i],
      exactCost: 5, // abs + sub + add + max + sub
      verify: verifyAt((v, i) => Math.max(Math.abs(v.x[i]) - v.b[i] + v.r[i], 0) - v.r[i], { x: 0.3, b: 1, r: 0.1 }),
    }),
    // #30 Graphics - 2D simplex noise + fbm (3 octaves).
    buildRegressionTask({
      id: "simplex_noise",
      title: "Graphique · bruit simplex + fbm",
      subtitle: "simplex 2D, 3 octaves gain 0.5",
      groundTruth: "fbm(x,y) = Σ 0.5^k · simplex(2^k·x, 2^k·y)",
      rows: 400,
      varNames: ["x", "y"],
      build: () => S.sampleGrid("simplex_noise", [
        { name: "x", lo: -3, hi: 3 }, { name: "y", lo: -3, hi: 3 },
      ], 400, (v, i) => fbm2(v.x[i], v.y[i])),
      trueLaw: (v, i) => fbm2(v.x[i], v.y[i]),
      exactCost: 100, // 3 simplex corners x 3 octaves, many ops
      verify: verifyAt((v, i) => fbm2(v.x[i], v.y[i]), { x: 0.4, y: -0.7 }),
    }),
    // #34 Crypto - ChaCha quarter round, low word normalised.
    buildRegressionTask({
      id: "chacha_qr",
      title: "Crypto · quart de tour ChaCha",
      subtitle: "a+=b; d^=a; d<<<=16; … sur 16 bits",
      groundTruth: "QR(a,b,c,d) = a' = a+b (mod 2³²)",
      rows: 400,
      varNames: ["a", "b", "c", "d"],
      build: () => S.sampleGrid("chacha_qr", [
        { name: "a", lo: 0, hi: 65535 }, { name: "b", lo: 0, hi: 65535 },
        { name: "c", lo: 0, hi: 65535 }, { name: "d", lo: 0, hi: 65535 },
      ], 400, (v, i) => {
        let a = v.a[i] | 0, b = v.b[i] | 0, c = v.c[i] | 0, d = v.d[i] | 0;
        a = (a + b) | 0; d = rotl(d ^ a, 16);
        c = (c + d) | 0; b = rotl(b ^ c, 12);
        a = (a + b) | 0; d = rotl(d ^ a, 8);
        c = (c + d) | 0; b = rotl(b ^ c, 7);
        return a >>> 0;
      }),
      trueLaw: (v, i) => {
        let a = v.a[i] | 0, b = v.b[i] | 0, c = v.c[i] | 0, d = v.d[i] | 0;
        a = (a + b) | 0; d = rotl(d ^ a, 16);
        c = (c + d) | 0; b = rotl(b ^ c, 12);
        a = (a + b) | 0; d = rotl(d ^ a, 8);
        c = (c + d) | 0; b = rotl(b ^ c, 7);
        return a >>> 0;
      },
      exactCost: 12,
      verify: (node) => {
        const c = evaluateScalar(node, { a: 1, b: 2, c: 3, d: 4 });
        return Number.isFinite(c) && c > 0 ? `a'=${c.toFixed(0)}` : null;
      },
    }),
    // #36 Crypto - Montgomery reduction.
    buildRegressionTask({
      id: "montgomery_red",
      title: "Crypto · réduction Montgomery",
      subtitle: "t = (T + m·N)/R, R = 2¹⁶",
      groundTruth: "m = (T mod R)·N' mod R; t = (T + mN)/R",
      rows: 400,
      varNames: ["T", "N"],
      build: () => S.sampleGrid("montgomery_red", [
        { name: "T", lo: 0, hi: 65535 }, { name: "N", lo: 3, hi: 255 },
      ], 400, (v, i) => {
        const T = Math.floor(v.T[i]);
        const n = 1 + 2 * Math.floor(v.N[i] / 2);
        const R = 65536;
        const nInv = invMod(n, R);
        const m = ((T % R) * nInv) % R;
        return (T + m * n) / R;
      }),
      trueLaw: (v, i) => {
        const T = Math.floor(v.T[i]);
        const n = 1 + 2 * Math.floor(v.N[i] / 2);
        const R = 65536;
        const nInv = invMod(n, R);
        const m = ((T % R) * nInv) % R;
        return (T + m * n) / R;
      },
      exactCost: 20,
      verify: (node) => {
        const c = evaluateScalar(node, { T: 1234, N: 101 });
        return Number.isFinite(c) && c >= 0 ? `t=${c.toFixed(2)}` : null;
      },
    }),
    // #42 Fluid - Colebrook friction factor (implicit, fixed-point reference).
    buildRegressionTask({
      id: "colebrook_f",
      title: "Fluide · facteur de frottement Colebrook",
      subtitle: "1/√f = −2log₁₀(ε/3.7D + 2.51/(Re√f))",
      groundTruth: "Colebrook-White, résolu par point fixe (8 itérations)",
      rows: 400,
      varNames: ["Re", "rr"],
      build: () => S.sampleGrid("colebrook_f", [
        { name: "Re", lo: 4000, hi: 1e7 }, { name: "rr", lo: 1e-4, hi: 0.05 },
      ], 400, (v, i) => colebrook(v.Re[i], v.rr[i])),
      trueLaw: (v, i) => colebrook(v.Re[i], v.rr[i]),
      exactCost: 230, // 8 fixed-point iterations x (log 20 + sqrt + div 4 + ops)
      verify: verifyAt((v, i) => colebrook(v.Re[i], v.rr[i]), { Re: 1e5, rr: 0.01 }, 0.1),
    }),
    // #46 Music - Karplus-Strong loop gain per period.
    buildRegressionTask({
      id: "karplus_gain",
      title: "Musique · gain Karplus-Strong",
      subtitle: "decay·(0.5+0.5cos ω)",
      groundTruth: "g = decay · (1+cos ω)/2 par période de délai",
      rows: 400,
      varNames: ["w", "decay"],
      build: () => S.sampleGrid("karplus_gain", [
        { name: "w", lo: 0.05, hi: 3.1 }, { name: "decay", lo: 0.9, hi: 0.999 },
      ], 400, (v, i) => v.decay[i] * (0.5 + 0.5 * Math.cos(v.w[i]))),
      trueLaw: (v, i) => v.decay[i] * (0.5 + 0.5 * Math.cos(v.w[i])),
      exactCost: 24, // cos 20 + 2 mul + add
      verify: verifyAt((v, i) => v.decay[i] * (0.5 + 0.5 * Math.cos(v.w[i])), { w: 1, decay: 0.95 }),
    }),
    // #49 Economics - Gini coefficient over 3 sorted values.
    buildRegressionTask({
      id: "gini",
      title: "Économie · coefficient de Gini",
      subtitle: "n=3, G = 1 − Σ(2(i−1)+1)x_i/(nΣx)",
      groundTruth: "G = 1 − Σ (2(i−1)+1)·x_(i) / (n Σx)",
      rows: 400,
      varNames: ["x1", "x2", "x3"],
      build: () => S.sampleGrid("gini", [
        { name: "x1", lo: 1, hi: 10 }, { name: "x2", lo: 1, hi: 10 }, { name: "x3", lo: 1, hi: 10 },
      ], 400, (v, i) => {
        const s = [v.x1[i], v.x2[i], v.x3[i]].sort((p, q) => p - q);
        return 1 - (s[0] + 3 * s[1] + 5 * s[2]) / (3 * (s[0] + s[1] + s[2]));
      }),
      trueLaw: (v, i) => {
        const s = [v.x1[i], v.x2[i], v.x3[i]].sort((p, q) => p - q);
        return 1 - (s[0] + 3 * s[1] + 5 * s[2]) / (3 * (s[0] + s[1] + s[2]));
      },
      exactCost: 15, // sort 3 (3 min/max) + 3 mul + 3 add + div 4 + sub
      verify: verifyAt((v, i) => {
        const s = [v.x1[i], v.x2[i], v.x3[i]].sort((p, q) => p - q);
        return 1 - (s[0] + 3 * s[1] + 5 * s[2]) / (3 * (s[0] + s[1] + s[2]));
      }, { x1: 2, x2: 8, x3: 5 }),
    }),
  ];
}

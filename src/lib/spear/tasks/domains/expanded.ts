import type { TaskDef } from "../types";
import { buildActivationTask } from "../factories";
import { erfImpl } from "../shared";

// Top-50 batch 2 (docs/NEW-DOMAINS-TOP50.md): the remaining ideas that reduce
// to a clean single-variable law, one scalar slice each. Domain files stay the
// organising unit; this file groups one farming batch across several domains.
export function defs(): TaskDef[] {
  const phi = 0.85; // observer latitude (rad) for the solar-elevation slice
  const dec = 0.41; // solar declination (rad)
  const d2r = Math.PI / 180;

  return [
    // RL #6 - DPO logit: -log sigmoid(beta * (logpi_w - logpi_l)), x = the log-ratio gap.
    buildActivationTask({
      id: "dpo_logit",
      title: "RL · logit DPO",
      subtitle: "−log σ(β·x), β=0.1, x ∈ [−20,20]",
      fn: (x) => Math.log1p(Math.exp(-0.1 * x)),
      lo: -20,
      hi: 20,
      groundTruth: "−log σ(β·x) = softplus(−β·x), β = 0.1",
      exactCost: 43, // exp (20) + log (20) + mul + add + neg
    }),
    // Sampling #10 - repetition penalty: sign branch on the logit.
    buildActivationTask({
      id: "repetition_penalty",
      title: "Sampling · pénalité de répétition",
      subtitle: "x/c si x>0 sinon c·x, c=1.2, x ∈ [−4,4]",
      fn: (x) => (x > 0 ? x / 1.2 : x * 1.2),
      lo: -4,
      hi: 4,
      groundTruth: "pen(x) = x/c si x>0, sinon x·c (c = 1.2)",
      exactCost: 5, // branch + div + mul
    }),
    // Robotics #26 - pure-pursuit curvature: kappa = 2 sin(alpha) / L_d.
    buildActivationTask({
      id: "pursuit_curvature",
      title: "Robotique · courbure pure-pursuit",
      subtitle: "κ(α)=2·sin α/L_d, L_d=3, α ∈ [−1.2,1.2]",
      fn: (a) => (2 * Math.sin(a)) / 3,
      lo: -1.2,
      hi: 1.2,
      groundTruth: "κ = 2·sin α / L_d, L_d = 3",
      exactCost: 25, // sin (20) + div (4) + mul
    }),
    // Geospatial #32 - Web-Mercator northing.
    buildActivationTask({
      id: "web_mercator",
      title: "Géo · Mercator",
      subtitle: "y(φ)=ln tan(π/4+φ/2), φ ∈ [−1.2,1.2] rad",
      fn: (p) => Math.log(Math.tan(Math.PI / 4 + p / 2)),
      lo: -1.2,
      hi: 1.2,
      groundTruth: "y = ln tan(π/4 + φ/2)",
      exactCost: 69, // sin (20) + cos (20) + div (4) + log (20) + ops
    }),
    // Astronomy #33 - solar elevation: sin h = sin φ sin δ + cos φ cos δ cos H.
    buildActivationTask({
      id: "solar_elevation",
      title: "Astronomie · élévation solaire",
      subtitle: "sin h(H)=sin φ sin δ + cos φ cos δ cos H, H ∈ [−π,π]",
      fn: (H) => Math.sin(phi) * Math.sin(dec) + Math.cos(phi) * Math.cos(dec) * Math.cos(H),
      lo: -Math.PI,
      hi: Math.PI,
      groundTruth: "sin h = sin φ sin δ + cos φ cos δ cos H (φ=0.85, δ=0.41)",
      exactCost: 25, // cos (20) + 3 mul + 2 add
    }),
    // Biology #38 - Hodgkin-Huxley m-infinity gate.
    buildActivationTask({
      id: "hh_gate_m",
      title: "Biologie · porte HH m∞",
      subtitle: "m∞(V)=αm/(αm+βm), V ∈ [−60,20] mV",
      fn: (V) => {
        const u = V + 40;
        const am = Math.abs(u) < 1e-9 ? 1 : (0.1 * u) / (1 - Math.exp(-u / 10)); // limit at V=-40 is 1
        const bm = 4 * Math.exp(-(V + 65) / 18);
        return am / (am + bm);
      },
      lo: -60,
      hi: 20,
      groundTruth: "m∞ = αm/(αm+βm); αm = 0.1(V+40)/(1−e^{−(V+40)/10}), βm = 4e^{−(V+65)/18}",
      exactCost: 52, // 2 exp (40) + 2 div (8) + ops
    }),
    // Astronomy #41 - Kasten-Young airmass.
    buildActivationTask({
      id: "airmass",
      title: "Astronomie · airmass Kasten-Young",
      subtitle: "X(h)=1/(sin h + 0.50572·(h+6.07995)^−1.6364), h ∈ [5°,90°]",
      fn: (h) => 1 / (Math.sin(h * d2r) + 0.50572 * Math.pow(h + 6.07995, -1.6364)),
      lo: 5,
      hi: 90,
      groundTruth: "X = 1/(sin h + 0.50572·(h+6.07995)^−1.6364), h en degrés",
      exactCost: 67, // sin (20) + pow (40) + div (4) + ops
    }),
    // Finance #48 - Black-Scholes delta at the money-centered slice.
    buildActivationTask({
      id: "bs_delta",
      title: "Finance · delta Black-Scholes",
      subtitle: "Δ(S)=N(d1), d1=(ln(S/K)+σ²T/2)/(σ√T), K=100, σ=0.2, T=1",
      fn: (S) => {
        const d1 = (Math.log(S / 100) + 0.02) / 0.2;
        return 0.5 * (1 + erfImpl(d1 / Math.SQRT2));
      },
      lo: 60,
      hi: 140,
      groundTruth: "Δ = N(d1) = 0.5(1+erf(d1/√2)), d1 = (ln(S/K) + (r+σ²/2)T)/(σ√T), r=0",
      exactCost: 48, // erf (20) + log (20) + div (4) + ops
    }),
  ];
}

import { makeNode } from "../../engine";
import type { TaskDef } from "../types";
import { buildCertifiedTask } from "../factories";
import { V, C, grid } from "../shared";

/** Log-spaced samples: every decade of a wide domain is covered. */
function logGrid(points: number, lo: number, hi: number): Float64Array {
  const out = new Float64Array(points);
  const a = Math.log(lo);
  const b = Math.log(hi);
  for (let i = 0; i < points; i++) out[i] = Math.exp(a + ((b - a) * i) / (points - 1));
  return out;
}

/**
 * One-sided tasks: a candidate is a certified envelope, not an approximation.
 * They feed the bound-consuming papers (XPv4 / MPPI / Schrödinger-Flow):
 * exp(-s) over the 28-nat pruning window, sqrt for the triangle bound, ln for
 * the partition/entropy read-out.
 */
export function defs(): TaskDef[] {
  return [
    buildCertifiedTask({
      id: "exp_win_hi",
      title: "Certified · borne sup. de exp(-s)",
      subtitle: "Boltzmann / softmax sur s ∈ [0, 28] (Δ_cut = 28)",
      groundTruth: "exp(-s)",
      varName: "s",
      xs: grid(400, 0, 28),
      fn: (s) => Math.exp(-s),
      side: "upper",
      exactRefNode: makeNode("exp", { children: [makeNode("neg", { children: [V("s")] })] }),
      baseline: {
        name: "1/(1+s)",
        node: makeNode("pdiv", { children: [C(1), makeNode("add", { children: [V("s"), C(1)] })] }),
        note: "borne sup. classique: e^s ≥ 1+s => e^-s ≤ 1/(1+s)",
      },
    }),
    buildCertifiedTask({
      id: "sqrt_lo",
      title: "Certified · borne inf. de sqrt(x)",
      subtitle: "Borne triangle XPv4 UB_ball,L2 sur x ∈ [0.25, 4]",
      groundTruth: "sqrt(x)",
      varName: "x",
      xs: grid(400, 0.25, 4),
      fn: Math.sqrt,
      side: "lower",
      exactRefNode: makeNode("sqrt", { children: [V("x")] }),
      baseline: {
        name: "2x/(1+x)",
        node: makeNode("pdiv", { children: [makeNode("mul", { children: [C(2), V("x")] }), makeNode("add", { children: [V("x"), C(1)] })] }),
        note: "borne inf. exacte: (x-1)² ≥ 0 => 2x/(1+x) ≤ sqrt(x)",
      },
    }),
    buildCertifiedTask({
      id: "log_win",
      title: "Certified · borne inf. de ln(m)",
      subtitle: "ln Z / entropie sur m ∈ [1, e²⁸] ; la borne sup. est le miroir -lo(1/m)",
      groundTruth: "ln(m)",
      varName: "m",
      xs: logGrid(400, 1, Math.exp(28)),
      fn: Math.log,
      side: "lower",
      exactRefNode: makeNode("log", { children: [V("m")] }),
      baseline: {
        name: "2(m-1)/(m+1)",
        node: makeNode("pdiv", {
          children: [
            makeNode("mul", { children: [C(2), makeNode("sub", { children: [V("m"), C(1)] })] }),
            makeNode("add", { children: [V("m"), C(1)] }),
          ],
        }),
        note: "borne inf. classique de ln (artanh), exacte pour m ≥ 1",
      },
    }),
  ];
}

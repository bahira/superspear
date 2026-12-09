import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // RBJ biquad low-pass, b0 coefficient normalised by a0:
  // b0 = (1−cosω)/2, a0 = 1+α, α = sinω/(2Q).
  const law = (v: Record<string, Float64Array>, i: number): number => {
    const w = v.w[i];
    const q = v.q[i];
    const alpha = Math.sin(w) / (2 * q);
    return ((1 - Math.cos(w)) / 2) / (1 + alpha);
  };
  return [
    buildRegressionTask({
      id: "biquad_lp_b0",
      title: "DSP · biquad passe-bas (b0/a0, RBJ)",
      subtitle: "((1−cosω)/2)/(1+sinω/(2Q)) sur ω∈[0.05,3], Q∈[0.5,5]",
      groundTruth: "b0/a0 = ((1−cosω)/2) / (1 + sinω/(2Q))",
      rows: 400,
      varNames: ["w", "q"],
      build: () => S.sampleGrid("biquad_lp_b0", [
        { name: "w", lo: 0.05, hi: 3 },
        { name: "q", lo: 0.5, hi: 5 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const w = 0.5;
        const q = 2;
        const exact = ((1 - Math.cos(w)) / 2) / (1 + Math.sin(w) / (2 * q));
        const c = evaluateScalar(node, { w, q });
        return Number.isFinite(c) && Math.abs(c - exact) / exact < 0.05 ? `b0/a0(0.5,2) = ${c.toFixed(5)} (exact ${exact.toFixed(5)})` : null;
      },
    }),
  ];
}

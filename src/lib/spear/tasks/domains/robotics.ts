import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Quaternion slerp weight of the first rotation: sin((1−t)θ)/sinθ.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    Math.sin((1 - v.t[i]) * v.th[i]) / Math.sin(v.th[i]);
  return [
    buildRegressionTask({
      id: "slerp_weight",
      title: "Robotique · poids slerp (quaternions)",
      subtitle: "sin((1−t)θ)/sinθ sur t∈[0,1], θ∈[0.1,3]",
      groundTruth: "w₀ = sin((1−t)θ)/sinθ",
      rows: 400,
      varNames: ["t", "th"],
      build: () => S.sampleGrid("slerp_weight", [
        { name: "t", lo: 0, hi: 1 },
        { name: "th", lo: 0.1, hi: 3 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { t: 0, th: 1 });
        return Number.isFinite(c) && Math.abs(c - 1) < 0.02 ? `w₀(0,1) = ${c.toFixed(4)} (exact 1.0000)` : null;
      },
    }),
  ];
}

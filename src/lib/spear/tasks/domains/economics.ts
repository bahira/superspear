import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Cobb-Douglas production: Y = K^α·L^(1−α). Variable exponents force exp/log.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    Math.pow(v.K[i], v.a[i]) * Math.pow(v.L[i], 1 - v.a[i]);
  return [
    buildRegressionTask({
      id: "cobb_douglas",
      title: "Économie · Cobb-Douglas",
      subtitle: "KᵅL^(1−α) sur K,L∈[1,100], α∈[0.2,0.8]",
      groundTruth: "Y = K^α·L^(1−α)",
      rows: 400,
      varNames: ["K", "L", "a"],
      build: () => S.sampleGrid("cobb_douglas", [
        { name: "K", lo: 1, hi: 100 },
        { name: "L", lo: 1, hi: 100 },
        { name: "a", lo: 0.2, hi: 0.8 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { K: 4, L: 9, a: 0.5 });
        return Number.isFinite(c) && Math.abs(c - 6) < 0.05 ? `Y(4,9,0.5) = ${c.toFixed(4)} (exact 6.0000)` : null;
      },
    }),
  ];
}

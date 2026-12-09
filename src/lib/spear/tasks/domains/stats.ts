import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Adjusted R²: the correction every model report applies for the number of predictors.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    1 - (1 - v.r2[i]) * (v.n[i] - 1) / (v.n[i] - v.p[i] - 1);
  return [
    buildRegressionTask({
      id: "adjusted_r2",
      title: "Stats · R² ajusté",
      subtitle: "1−(1−R²)(n−1)/(n−p−1) sur R²∈[0,0.9], n∈[20,200], p∈[1,5]",
      groundTruth: "R²_adj = 1 − (1−R²)(n−1)/(n−p−1)",
      rows: 400,
      varNames: ["r2", "n", "p"],
      build: () => S.sampleGrid("adjusted_r2", [
        { name: "r2", lo: 0, hi: 0.9 },
        { name: "n", lo: 20, hi: 200 },
        { name: "p", lo: 1, hi: 5 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { r2: 0.5, n: 100, p: 4 });
        return Number.isFinite(c) && Math.abs(c - (1 - 0.5 * 99 / 95)) < 0.01 ? `R²_adj(0.5,100,4) = ${c.toFixed(4)} (exact ${(1 - 0.5 * 99 / 95).toFixed(4)})` : null;
      },
    }),
  ];
}

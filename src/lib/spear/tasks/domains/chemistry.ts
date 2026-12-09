import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Arrhenius rate in log space: ln k = ln A − Ea/(R·T), A = 1e13, R = 8.314.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    29.9336062089 - v.Ea[i] / (8.314 * v.T[i]);
  return [
    buildRegressionTask({
      id: "arrhenius_lnk",
      title: "Chimie · Arrhenius ln k",
      subtitle: "lnA−Ea/(RT) sur Ea∈[5e4,1.5e5], T∈[300,1000] K",
      groundTruth: "ln k = ln A − Ea/(R·T)",
      rows: 400,
      varNames: ["Ea", "T"],
      build: () => S.sampleGrid("arrhenius_lnk", [
        { name: "Ea", lo: 5e4, hi: 1.5e5 },
        { name: "T", lo: 300, hi: 1000 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { Ea: 1e5, T: 500 });
        const exact = 29.9336062089 - 1e5 / (8.314 * 500);
        return Number.isFinite(c) && Math.abs(c - exact) < 0.5 ? `ln k = ${c.toFixed(3)} (exact ${exact.toFixed(3)})` : null;
      },
    }),
  ];
}

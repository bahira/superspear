import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Wind turbine output in MW: P = ½·ρ·π·r²·v³·Cp / 1e6, ρ = 1.225.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    (0.5 * 1.225 * Math.PI * v.r[i] * v.r[i] * v.v[i] ** 3 * v.cp[i]) / 1e6;
  return [
    buildRegressionTask({
      id: "wind_power_mw",
      title: "Énergie · puissance éolienne (MW)",
      subtitle: "½ρπr²v³Cp sur r∈[10,60] m, v∈[3,25] m/s, Cp∈[0.3,0.59]",
      groundTruth: "P = ½ρπr²v³Cp",
      rows: 400,
      varNames: ["r", "v", "cp"],
      build: () => S.sampleGrid("wind_power_mw", [
        { name: "r", lo: 10, hi: 60 },
        { name: "v", lo: 3, hi: 25 },
        { name: "cp", lo: 0.3, hi: 0.59 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { r: 50, v: 10, cp: 0.45 });
        const exact = (0.5 * 1.225 * Math.PI * 2500 * 1000 * 0.45) / 1e6;
        return Number.isFinite(c) && Math.abs(c - exact) / exact < 0.05 ? `P = ${c.toFixed(3)} MW (exact ${exact.toFixed(3)})` : null;
      },
    }),
  ];
}

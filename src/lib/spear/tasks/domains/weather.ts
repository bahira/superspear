import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Magnus dew point: γ = ln(RH/100) + aT/(b+T), Td = bγ/(a−γ), a = 17.27, b = 237.7.
  const law = (v: Record<string, Float64Array>, i: number): number => {
    const g = Math.log(v.rh[i] / 100) + (17.27 * v.T[i]) / (237.7 + v.T[i]);
    return (237.7 * g) / (17.27 - g);
  };
  return [
    buildRegressionTask({
      id: "dew_point",
      title: "Météo · point de rosée (Magnus)",
      subtitle: "Td=237.7γ/(17.27−γ), γ=ln(RH/100)+17.27T/(237.7+T)",
      groundTruth: "Td = bγ/(a−γ) avec γ = ln(RH/100)+aT/(b+T)",
      rows: 400,
      varNames: ["T", "rh"],
      build: () => S.sampleGrid("dew_point", [
        { name: "T", lo: -10, hi: 40 },
        { name: "rh", lo: 10, hi: 100 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { T: 20, rh: 100 });
        return Number.isFinite(c) && Math.abs(c - 20) < 1 ? `Td(20°C,100%) = ${c.toFixed(1)} (exact 20.0)` : null;
      },
    }),
  ];
}

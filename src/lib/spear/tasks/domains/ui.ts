import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Critically-underdamped spring: x(t) = e^(−ζωt)·cos(ω√(1−ζ²)·t), x(0)=1.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    Math.exp(-v.z[i] * v.w[i] * v.t[i]) * Math.cos(v.w[i] * Math.sqrt(1 - v.z[i] * v.z[i]) * v.t[i]);
  return [
    buildRegressionTask({
      id: "spring_settle",
      title: "UI · ressort amorti",
      subtitle: "e^(−ζωt)cos(ω√(1−ζ²)t) sur t∈[0,2], ζ∈[0.1,0.9], ω∈[1,10]",
      groundTruth: "x(t) = e^(−ζωt)·cos(ω_d·t), ω_d = ω√(1−ζ²)",
      rows: 400,
      varNames: ["t", "z", "w"],
      build: () => S.sampleGrid("spring_settle", [
        { name: "t", lo: 0, hi: 2 },
        { name: "z", lo: 0.1, hi: 0.9 },
        { name: "w", lo: 1, hi: 10 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { t: 0, z: 0.5, w: 2 });
        return Number.isFinite(c) && Math.abs(c - 1) < 0.02 ? `x(0) = ${c.toFixed(4)} (exact 1.0000)` : null;
      },
    }),
  ];
}

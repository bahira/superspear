import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // SIR incidence: dI/dt = βSI/N − γI with N = 1000.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    (v.beta[i] * v.S[i] * v.I[i]) / 1000 - v.gamma[i] * v.I[i];
  return [
    buildRegressionTask({
      id: "sir_incidence",
      title: "Biologie · incidence SIR",
      subtitle: "dI/dt=βSI/N−γI (N=1000) sur β∈[0.1,0.5], S∈[100,990], I∈[1,100], γ∈[0.05,0.2]",
      groundTruth: "dI/dt = β·S·I/N − γ·I",
      rows: 400,
      varNames: ["beta", "S", "I", "gamma"],
      build: () => S.sampleGrid("sir_incidence", [
        { name: "beta", lo: 0.1, hi: 0.5 },
        { name: "S", lo: 100, hi: 990 },
        { name: "I", lo: 1, hi: 100 },
        { name: "gamma", lo: 0.05, hi: 0.2 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { beta: 0.3, S: 500, I: 10, gamma: 0.1 });
        const exact = (0.3 * 500 * 10) / 1000 - 0.1 * 10;
        return Number.isFinite(c) && Math.abs(c - exact) < 0.01 ? `dI/dt = ${c.toFixed(4)} (exact ${exact.toFixed(4)})` : null;
      },
    }),
  ];
}

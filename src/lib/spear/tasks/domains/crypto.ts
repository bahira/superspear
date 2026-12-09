import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // SHA-256 round primitives lifted to reals: Ch(x,y,z) = x·y + (1−x)·z is
  // exact on bits and smooth in between, so the shape is searchable.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    v.x[i] * v.y[i] + (1 - v.x[i]) * v.z[i];
  return [
    buildRegressionTask({
      id: "sha_ch",
      title: "Crypto · primitive Ch (SHA-256)",
      subtitle: "x·y+(1−x)·z sur x,y,z ∈ [0,1] — le choix conditionnel bit à bit",
      groundTruth: "Ch(x,y,z) = (x ∧ y) ⊕ (¬x ∧ z)",
      rows: 400,
      varNames: ["x", "y", "z"],
      build: () => S.sampleGrid("sha_ch", [
        { name: "x", lo: 0, hi: 1 },
        { name: "y", lo: 0, hi: 1 },
        { name: "z", lo: 0, hi: 1 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c1 = evaluateScalar(node, { x: 1, y: 0.7, z: 0.2 });
        const c0 = evaluateScalar(node, { x: 0, y: 0.7, z: 0.2 });
        return Number.isFinite(c1) && Math.abs(c1 - 0.7) < 0.02 && Math.abs(c0 - 0.2) < 0.02
          ? `Ch(1,·)=${c1.toFixed(3)} (exact 0.7000), Ch(0,·)=${c0.toFixed(3)} (exact 0.2000)`
          : null;
      },
    }),
  ];
}

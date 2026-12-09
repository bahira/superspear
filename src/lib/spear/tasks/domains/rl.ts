import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // PPO clipped surrogate: the objective behind most LLM post-training.
  const law = (v: Record<string, Float64Array>, i: number): number => {
    const r = v.r[i];
    const a = v.A[i];
    return Math.min(r * a, Math.min(1.2, Math.max(0.8, r)) * a);
  };
  return [
    buildRegressionTask({
      id: "ppo_clip",
      title: "RL · objectif PPO clippé",
      subtitle: "min(r·A, clip(r,0.8,1.2)·A) sur r∈[0.5,1.5], A∈[−2,2]",
      groundTruth: "L = min(r·A, clip(r, 1−ε, 1+ε)·A), ε=0.2",
      rows: 400,
      varNames: ["r", "A"],
      build: () => S.sampleGrid("ppo_clip", [
        { name: "r", lo: 0.5, hi: 1.5 },
        { name: "A", lo: -2, hi: 2 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { r: 1.5, A: 1 });
        return Number.isFinite(c) && Math.abs(c - 1.2) < 0.05 ? `clip(1.5)·1 = ${c.toFixed(4)} (exact 1.2000)` : null;
      },
    }),
  ];
}

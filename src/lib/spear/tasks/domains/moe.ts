import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Top-2 gate weight of an MoE router: softmax over the two selected logits.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    Math.exp(v.x[i]) / (Math.exp(v.x[i]) + Math.exp(v.y[i]));
  return [
    buildRegressionTask({
      id: "moe_gate2",
      title: "MoE · poids de gate top-2",
      subtitle: "softmax(x,y)₁ = eˣ/(eˣ+eʸ) sur x,y ∈ [−3,3]",
      groundTruth: "g₁ = eˣ/(eˣ+eʸ) = σ(x−y)",
      rows: 400,
      varNames: ["x", "y"],
      build: () => S.sampleGrid("moe_gate2", [
        { name: "x", lo: -3, hi: 3 },
        { name: "y", lo: -3, hi: 3 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { x: 1, y: 1 });
        return Number.isFinite(c) && Math.abs(c - 0.5) < 0.02 ? `g₁(1,1) = ${c.toFixed(4)} (exact 0.5000)` : null;
      },
    }),
  ];
}

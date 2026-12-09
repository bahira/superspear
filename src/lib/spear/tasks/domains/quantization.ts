import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // FP8 e4m3 normal-value decode: (1 + m)·2^e. The format behind 8-bit weights.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    (1 + v.m[i]) * Math.pow(2, v.e[i]);
  return [
    buildRegressionTask({
      id: "fp8_e4m3_decode",
      title: "Quantization · décodage FP8 e4m3",
      subtitle: "(1+m)·2ᵉ sur e ∈ [−6,7], m ∈ [0,1)",
      groundTruth: "v = (1 + m)·2ᵉ",
      rows: 400,
      varNames: ["e", "m"],
      build: () => S.sampleGrid("fp8_e4m3_decode", [
        { name: "e", lo: -6, hi: 7 },
        { name: "m", lo: 0, hi: 0.999 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { e: 0, m: 0 });
        return Number.isFinite(c) && Math.abs(c - 1) < 0.01 ? `decode(0,0) = ${c.toFixed(4)} (exact 1.0000)` : null;
      },
    }),
  ];
}

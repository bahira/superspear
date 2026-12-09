import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // BM25 term score (k1 = 1.2, b = 0.75), the RAG baseline everyone compares to.
  const law = (v: Record<string, Float64Array>, i: number): number => {
    const f = v.f[i];
    const norm = 1 - 0.75 + 0.75 * (v.dl[i] / v.avgdl[i]);
    return (f * 2.2) / (f + 1.2 * norm);
  };
  return [
    buildRegressionTask({
      id: "bm25_term",
      title: "Texte · score BM25 d'un terme",
      subtitle: "f(k₁+1)/(f+k₁(1−b+b·|d|/avgdl)) sur f∈[0,20], dl∈[50,500], avgdl∈[100,300]",
      groundTruth: "BM25 = f·2.2 / (f + 1.2·(0.25 + 0.75·dl/avgdl))",
      rows: 400,
      varNames: ["f", "dl", "avgdl"],
      build: () => S.sampleGrid("bm25_term", [
        { name: "f", lo: 0, hi: 20 },
        { name: "dl", lo: 50, hi: 500 },
        { name: "avgdl", lo: 100, hi: 300 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { f: 0, dl: 100, avgdl: 100 });
        return Number.isFinite(c) && Math.abs(c) < 1e-6 ? `BM25(f=0) = ${c.toExponential(2)} (exact 0)` : null;
      },
    }),
  ];
}

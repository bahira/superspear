import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // KV cache size per token in MiB: 2 (K and V) · layers · kv heads · head dim · bytes per element.
  const law = (v: Record<string, Float64Array>, i: number): number =>
    (v.L[i] * v.H[i] * v.d[i] * v.b[i]) / 512;
  return [
    buildRegressionTask({
      id: "kv_bytes_token",
      title: "Serving · KV cache par token",
      subtitle: "2·L·H·d·b octets → MiB sur L∈[8,32], H∈[4,16], d∈[32,128], b∈{1,2}",
      groundTruth: "MiB/token = L·H·d·b / 512",
      rows: 400,
      varNames: ["L", "H", "d", "b"],
      build: () => S.sampleGrid("kv_bytes_token", [
        { name: "L", lo: 8, hi: 32 },
        { name: "H", lo: 4, hi: 16 },
        { name: "d", lo: 32, hi: 128 },
        { name: "b", lo: 1, hi: 2 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { L: 16, H: 8, d: 64, b: 2 });
        return Number.isFinite(c) && Math.abs(c - 4) < 0.01 ? `16·8·64·2/512 = ${c.toFixed(4)} (exact 4.0000)` : null;
      },
    }),
  ];
}

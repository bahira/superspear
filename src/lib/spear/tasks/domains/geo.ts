import { evaluateScalar } from "../../engine";
import type { TaskDef } from "../types";
import { buildRegressionTask } from "../factories";
import * as S from "../shared";

export function defs(): TaskDef[] {
  // Haversine central angle between two points on a sphere (radians).
  const law = (v: Record<string, Float64Array>, i: number): number => {
    const dLat = (v.lat2[i] - v.lat1[i]) / 2;
    const dLon = v.dlon[i] / 2;
    const a = Math.sin(dLat) ** 2 + Math.cos(v.lat1[i]) * Math.cos(v.lat2[i]) * Math.sin(dLon) ** 2;
    return 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  };
  return [
    buildRegressionTask({
      id: "haversine_angle",
      title: "Géospatial · angle haversine",
      subtitle: "2·atan2(√a,√(1−a)), a=sin²(Δφ/2)+cosφ₁cosφ₂sin²(Δλ/2)",
      groundTruth: "c = 2·atan2(√a, √(1−a))",
      rows: 400,
      varNames: ["lat1", "lat2", "dlon"],
      build: () => S.sampleGrid("haversine_angle", [
        { name: "lat1", lo: -1.4, hi: 1.4 },
        { name: "lat2", lo: -1.4, hi: 1.4 },
        { name: "dlon", lo: -3.14, hi: 3.14 },
      ], 400, law),
      trueLaw: law,
      verify: (node) => {
        const c = evaluateScalar(node, { lat1: 0, lat2: 0, dlon: 0 });
        return Number.isFinite(c) && Math.abs(c) < 1e-6 ? `c(0,0,0) = ${c.toExponential(2)} (exact 0)` : null;
      },
    }),
  ];
}

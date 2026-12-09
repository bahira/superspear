import type { TaskDef } from "../types";
import { buildActivationTask } from "../factories";

export function defs(): TaskDef[] {
  return [
    // Distance modulus: m - M = 5·log10(d/10pc). Photometry's core identity.
    buildActivationTask({
      id: "distance_modulus",
      title: "Astronomie · module de distance",
      subtitle: "μ(d)=5·log₁₀(d/10pc) sur [1,1000] pc",
      fn: (d) => 5 * Math.log10(d / 10),
      lo: 1,
      hi: 1000,
      groundTruth: "μ = 5·log₁₀(d/10pc)",
      exactCost: 22, // div + log(20) + mul
    }),
  ];
}

import type { TaskDef } from "../types";
import { buildActivationTask } from "../factories";

export function defs(): TaskDef[] {
  return [
    // Cosine schedule: the alpha-bar every modern diffusion model trains on.
    // Pure algebra once written as cos², so the search can find it exactly.
    buildActivationTask({
      id: "alpha_bar_cosine",
      title: "Diffusion · schedule cosinus ᾱ(t)",
      subtitle: "ᾱ(t)=cos²((t+0.008)/1.008·π/2) sur [0,1] — le schedule des modèles modernes",
      fn: (t) => Math.cos(((t + 0.008) / 1.008) * Math.PI / 2) ** 2,
      lo: 0,
      hi: 1,
      groundTruth: "ᾱ(t) = cos²((t+0.008)/1.008 · π/2)",
      exactCost: 32, // add + div + cos(20) + sq
    }),
  ];
}

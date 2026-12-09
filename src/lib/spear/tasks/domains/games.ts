import type { TaskDef } from "../types";
import { buildActivationTask } from "../factories";

export function defs(): TaskDef[] {
  return [
    // Elo expectation of a player given the rating difference.
    buildActivationTask({
      id: "elo_expectation",
      title: "Jeux · espérance Elo",
      subtitle: "E(d)=1/(1+10^(d/400)) sur d ∈ [−400,400]",
      fn: (d) => 1 / (1 + Math.pow(10, d / 400)),
      lo: -400,
      hi: 400,
      groundTruth: "E(d) = 1/(1+10^(d/400))",
      exactCost: 23, // div + exp(20) + add
    }),
  ];
}

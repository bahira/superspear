import type { TaskDef } from "../types";
import { buildActivationTask } from "../factories";

export function defs(): TaskDef[] {
  return [
    // MIDI note -> frequency, A4 = 440 Hz at note 69. Exponential in the note.
    buildActivationTask({
      id: "midi_to_hz",
      title: "Musique · note MIDI → fréquence",
      subtitle: "f(n)=440·2^((n−69)/12) sur [21,108] (A0..C8)",
      fn: (n) => 440 * Math.pow(2, (n - 69) / 12),
      lo: 21,
      hi: 108,
      groundTruth: "f(n) = 440·2^((n−69)/12)",
      exactCost: 23, // sub + div + exp(20) + mul
    }),
  ];
}

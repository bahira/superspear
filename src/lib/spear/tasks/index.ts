import type { TaskDef } from "./types";
import * as llm from "./domains/llm";
import * as quantum from "./domains/quantum";
import * as finance from "./domains/finance";
import * as graphics from "./domains/graphics";
import * as physics from "./domains/physics";
import * as rendering from "./domains/rendering";
import * as audio from "./domains/audio";
import * as diffusion from "./domains/diffusion";
import * as rl from "./domains/rl";
import * as moe from "./domains/moe";
import * as quantization from "./domains/quantization";
import * as serving from "./domains/serving";
import * as nlpText from "./domains/nlp-text";
import * as stats from "./domains/stats";
import * as dsp from "./domains/dsp";
import * as robotics from "./domains/robotics";
import * as geo from "./domains/geo";
import * as crypto from "./domains/crypto";
import * as biology from "./domains/biology";
import * as chemistry from "./domains/chemistry";
import * as astronomy from "./domains/astronomy";
import * as weather from "./domains/weather";
import * as energy from "./domains/energy";
import * as music from "./domains/music";
import * as ui from "./domains/ui";
import * as economics from "./domains/economics";
import * as games from "./domains/games";
import * as certified from "./domains/certified";
import * as expanded from "./domains/expanded";
import * as top50Rest from "./domains/top50-rest";
export { taskOpProfile } from "./shared";

/** Registre extensible: ajouter un domaine = un fichier + une ligne ici. */
const SOURCES = [
  llm, quantum, finance, graphics, physics, rendering, audio,
  diffusion, rl, moe, quantization, serving, nlpText, stats, dsp, robotics,
  geo, crypto, biology, chemistry, astronomy, weather, energy, music, ui,
  economics, games, certified, expanded, top50Rest,
];

export function buildTasks(): TaskDef[] {
  const all: TaskDef[] = SOURCES.flatMap((m) => m.defs());
  const filter = process.env.SPEAR_TASKS;
  if (!filter) return all;
  const keep = new Set(filter.split(","));
  return all.filter((t) => keep.has(t.id));
}

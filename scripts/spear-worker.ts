// SPEAR worker: stdin JSON Lines in, stdout JSON Lines out (#48).
//
// Language-agnostic by design - any client (Python, C, another Node process)
// can drive it by writing one JSON object per line to stdin. Every response
// echoes the request id; a bad request never kills the worker.
//
//   {"id":1,"cmd":"ping"}                      -> {"id":1,"ok":true,"pong":true}
//   {"id":2,"cmd":"tasks"}                     -> {"id":2,"ok":true,"tasks":["silu",...]}
//   {"id":3,"cmd":"ledger","task":"silu"}      -> {"id":3,"ok":true,"entry":{...}}
//   {"id":4,"cmd":"eval","task":"silu",
//    "vars":{"x":[-1,0,1]}}                    -> {"id":4,"ok":true,"out":[...]}
//   {"id":5,"cmd":"shutdown"}                  -> {"id":5,"ok":true}, then exit 0
//
// Errors: {"id":<id or null>,"ok":false,"error":"..."} and the worker keeps going.
//
// Usage: npx tsx scripts/spear-worker.ts   (or: node --import tsx ...)

import { createInterface } from "node:readline";
import { loadLedger } from "../src/lib/spear/ledger";
import { buildTasks } from "../src/lib/spear/benchmarks";
import { parseNode, evaluateNode, type SpearNode } from "../src/lib/spear/engine";

type Json = Record<string, unknown>;

const send = (obj: Json): void => {
  process.stdout.write(JSON.stringify(obj) + "\n");
};

function handle(req: Json): { reply: Json; stop?: boolean } {
  const id = req.id ?? null;
  switch (req.cmd) {
    case "ping":
      return { reply: { id, ok: true, pong: true } };
    case "tasks":
      return { reply: { id, ok: true, tasks: buildTasks().map((t) => t.id) } };
    case "ledger": {
      const ledger = loadLedger() as Record<string, unknown>;
      const entry = ledger[String(req.task)];
      if (!entry) return { reply: { id, ok: false, error: `unknown task "${req.task}"` } };
      return { reply: { id, ok: true, entry } };
    }
    case "eval": {
      const def = buildTasks().find((t) => t.id === req.task);
      if (!def) return { reply: { id, ok: false, error: `unknown task "${req.task}"` } };
      const ledger = loadLedger() as Record<string, { tree?: unknown }>;
      const tree = ledger[String(req.task)]?.tree;
      if (!tree) return { reply: { id, ok: false, error: `no champion for "${req.task}"` } };
      const node = parseNode(tree as never) as SpearNode;
      const rawVars = (req.vars ?? {}) as Record<string, unknown>;
      const vars: Record<string, Float64Array> = {};
      let n = 0;
      for (const name of [...new Set(def.variables)]) {
        const xs = rawVars[name];
        if (!Array.isArray(xs)) return { reply: { id, ok: false, error: `missing vars.${name} (array)` } };
        const arr = Float64Array.from(xs.map(Number));
        if (arr.some((v) => !Number.isFinite(v))) return { reply: { id, ok: false, error: `vars.${name} must be finite numbers` } };
        if (n !== 0 && arr.length !== n) return { reply: { id, ok: false, error: "all vars must have the same length" } };
        n = arr.length;
        vars[name] = arr;
      }
      if (n === 0) return { reply: { id, ok: false, error: "empty input" } };
      const out = Array.from(evaluateNode(node, vars, n));
      return { reply: { id, ok: true, out } };
    }
    case "shutdown":
      return { reply: { id, ok: true }, stop: true };
    default:
      return { reply: { id, ok: false, error: `unknown cmd "${req.cmd}"` } };
  }
}

const rl = createInterface({ input: process.stdin, terminal: false });
rl.on("line", (line) => {
  const text = line.trim();
  if (text === "") return;
  let req: Json;
  try {
    req = JSON.parse(text) as Json;
    if (typeof req !== "object" || req === null || Array.isArray(req)) throw new Error("request must be a JSON object");
  } catch (err) {
    send({ id: null, ok: false, error: `bad request: ${(err as Error).message}` });
    return;
  }
  try {
    const { reply, stop } = handle(req);
    send(reply);
    if (stop) {
      rl.close();
      process.exitCode = 0;
    }
  } catch (err) {
    send({ id: req.id ?? null, ok: false, error: (err as Error).message });
  }
});

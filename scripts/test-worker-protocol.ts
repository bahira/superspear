// End-to-end test of the SPEAR worker protocol (#48): drives the worker over
// stdin/stdout with JSON Lines exactly like a foreign-language client would.
//
// Usage: npx tsx scripts/test-worker-protocol.ts
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { createInterface } from "node:readline";
import assert from "node:assert/strict";
import { loadLedger } from "../src/lib/spear/ledger";
import { parseNode, evaluateNode } from "../src/lib/spear/engine";

// run the worker through the tsx CLI with the same node binary: no shell, no
// npx prompt, identical on Windows and Linux.
const tsxCli = createRequire(import.meta.url).resolve("tsx/cli");
const child = spawn(process.execPath, [tsxCli, "scripts/spear-worker.ts"], {
  stdio: ["pipe", "pipe", "inherit"],
});
const rl = createInterface({ input: child.stdout! });
const pending = new Map<number, (v: Record<string, unknown>) => void>();
let nextId = 1;

rl.on("line", (line) => {
  const msg = JSON.parse(line) as Record<string, unknown>;
  const id = msg.id as number | null;
  if (id !== null && pending.has(id)) {
    const resolve = pending.get(id)!;
    pending.delete(id);
    resolve(msg);
  }
});

function call(req: Record<string, unknown>): Promise<Record<string, unknown>> {
  const id = nextId++;
  req.id = id;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timeout waiting for id ${id}`)), 30_000);
    pending.set(id, (v) => {
      clearTimeout(timer);
      resolve(v);
    });
    child.stdin!.write(JSON.stringify(req) + "\n");
  });
}

async function main(): Promise<void> {
  console.error("main: start");
  console.error("main: calling ping");
  const ping = await call({ cmd: "ping" });
  console.error("main: ping done");
  assert.equal(ping.ok, true);
  assert.equal(ping.pong, true);

  const tasks = await call({ cmd: "tasks" });
  assert(tasks.ok && Array.isArray(tasks.tasks) && tasks.tasks.includes("silu"), "tasks must list the registry");

  const ledger = await call({ cmd: "ledger", task: "silu" });
  assert.equal(ledger.ok, true);
  const entry = ledger.entry as { formula?: string; tree?: unknown };
  assert(typeof entry.formula === "string");

  const xs = [-1, 0, 1];
  const ev = await call({ cmd: "eval", task: "silu", vars: { x: xs } });
  assert.equal(ev.ok, true);
  const local = evaluateNode(parseNode(entry.tree as never), { x: Float64Array.from(xs) }, xs.length);
  assert.deepEqual(ev.out, Array.from(local), "worker output must match the engine");

  // a bad request never kills the worker
  const bad = await call({ cmd: "nope" });
  assert.equal(bad.ok, false);
  child.stdin!.write("this is not json\n");
  const afterBad = await call({ cmd: "ping" });
  assert.equal(afterBad.ok, true, "worker must survive malformed input");

  const bye = await call({ cmd: "shutdown" });
  assert.equal(bye.ok, true);
  const code = await new Promise<number | null>((resolve) => child.on("exit", (c) => resolve(c)));
  assert.equal(code, 0, "shutdown must exit 0");
  console.log("worker gate: ping, tasks, ledger, eval (engine parity), bad cmd, malformed line, shutdown - all over JSON Lines");
  console.log("PASS: stdin JSON Lines worker protocol verified end-to-end");
}

main().catch((err) => {
  console.error(err);
  child.kill();
  process.exit(1);
});

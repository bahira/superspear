// Asserts the one-sided (certified envelope) tasks keep their contract:
// the exact law is the tightest feasible bound, a classic cheap bound is
// feasible, and a formula that crosses the law is priced above every feasible
// one. Run: npx tsx scripts/test-certified-tasks.ts
import { buildTasks } from "../src/lib/spear/tasks/index";
import { parseFormula } from "../src/lib/spear/engine";

let failed = 0;
const expect = (cond: boolean, msg: string) => {
  console.log(`${cond ? "ok" : "FAIL"}: ${msg}`);
  if (!cond) failed++;
};

const tasks = buildTasks();
const byId = new Map(tasks.map((t) => [t.id, t]));
expect(byId.size === tasks.length, "task ids are unique");

const cases = [
  { id: "exp_win_hi", crossing: "0" },
  { id: "sqrt_lo", crossing: "10" },
  { id: "log_win", crossing: "10" },
];
for (const { id, crossing } of cases) {
  const t = byId.get(id);
  expect(!!t, `${id} is registered`);
  if (!t) continue;
  expect(t.evaluate(t.exactRefNode!).metric === 0, `${id}: the exact law scores 0`);
  const cheap = t.baselines[t.baselines.length - 1];
  expect(cheap.metric < 1e6, `${id}: cheap bound "${cheap.name}" is feasible`);
  expect(t.evaluate(parseFormula(crossing)).metric >= 1e6, `${id}: constant ${crossing} crosses the bound`);
}

if (failed) {
  console.error(`${failed} assertion(s) failed`);
  process.exit(1);
}
console.log("certified tasks: all assertions pass");

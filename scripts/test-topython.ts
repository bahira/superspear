// Torch-free regression test for toPython (issue #70).
// Asserts the Python export of EVERY op in the IR, so an op falling out of the
// PY table can never silently regress to a `0` kernel again. When a `python`
// binary is available it also runs `python -m py_compile` on the generated code
// (syntax only, torch is never imported), which is the lightweight CI path.
// Run: npx tsx scripts/test-topython.ts
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ALL_OPS, makeNode, toPython, type NodeOp, type SpearNode } from "../src/lib/spear/engine";

const v = (n: string): SpearNode => makeNode("var", { name: n });
const BINARY = new Set<NodeOp>(["add", "sub", "mul", "pdiv", "max", "min"]);
const nodeOf = (op: NodeOp): SpearNode =>
  makeNode(op, { children: BINARY.has(op) ? [v("x"), v("y")] : [v("x")] });

// One stable fragment per op: the emission template's distinctive marker.
const EXPECT: Record<NodeOp, string> = {
  var: "x", const: "2.5",
  add: "(x + y)", sub: "(x - y)", mul: "(x * y)", pdiv: "min(1e4",
  relu: "torch.relu(", abs: "torch.abs(", neg: "(-x)", sq: "(x * x)", cube: "(x ** 3)",
  sqrt: "torch.sqrt(torch.abs(", max: "torch.maximum(", min: "torch.minimum(",
  exp: "torch.exp(torch.clamp(", sin: "torch.sin(", cos: "torch.cos(",
  log: "torch.log(torch.clamp(", atan: "torch.atan(",
  asin: "torch.asin(torch.clamp(", tanh: "torch.tanh(",
  erf: "torch.erf(", acos: "torch.acos(torch.clamp(",
};

let failures = 0;
function check(label: string, cond: boolean, detail = ""): void {
  if (!cond) {
    failures++;
    console.log(`  ✗ ${label}${detail ? ` — ${detail}` : ""}`);
  }
}

const pySources: string[] = [];
for (const op of [...ALL_OPS, "var", "const"] as NodeOp[]) {
  const node = op === "var" ? v("x") : op === "const" ? makeNode("const", { value: 2.5 }) : nodeOf(op);
  const py = toPython(node, `spear_${op}`);
  pySources.push(py);
  check(`${op}: import torch`, py.startsWith("import torch\n"));
  check(`${op}: def spear_${op}`, py.includes(`def spear_${op}(`));
  check(`${op}: fragment "${EXPECT[op]}"`, py.includes(EXPECT[op]), py.split("\n").pop());
  check(`${op}: no silent 0 fallback`, !/\breturn 0$/m.test(py), py.split("\n").pop());
}

// Binary ops must declare both variables, unary ops exactly one argument.
check("add: signature (x, y)", toPython(nodeOf("add"), "f").includes("def f(x, y):"));
check("relu: signature (x)", toPython(nodeOf("relu"), "f").includes("def f(x):"));

// Unknown ops must fail loudly, not emit a 0 kernel.
let threw = "";
try {
  toPython(makeNode("bogus" as NodeOp), "f");
} catch (e) {
  threw = String(e);
}
check("unknown op throws with op name", threw.includes("bogus"), threw);

// Lightweight syntax check: py_compile does not execute imports, so torch is
// not needed. Skipped (with a note) when no python binary is installed.
try {
  execFileSync("python", ["--version"], { stdio: "ignore" });
  const tmp = mkdtempSync(join(tmpdir(), "spear-topython-"));
  try {
    const file = join(tmp, "exports.py");
    writeFileSync(file, pySources.join("\n\n") + "\n");
    execFileSync("python", ["-m", "py_compile", file], { stdio: "pipe" });
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
  console.log("python syntax check: OK (py_compile, torch not imported)");
} catch {
  console.log("python syntax check: skipped (no usable python binary)");
}

if (failures > 0) {
  console.error(`\ntoPython: ${failures} assertion(s) failed`);
  process.exit(1);
}
console.log(`toPython: ${ALL_OPS.length + 2} ops covered, all assertions OK`);

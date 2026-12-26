// Regression tests for parseFormula and variance-normalized MCP discover.
//
// 1. Round-trip parses every formula and fast.formula in spear-hall-of-fame.json
//    and checks finite evaluation parity against the stored AST when present.
// 2. Verifies parseFormula fixes: abs(x), nested ising_entropy, (-x + 1),
//    (-x)², 2 * x^2, (x)-2, multiline whitespace, and syntax error guards.
// 3. Drives the bundled spear-mcp server over stdio JSON-RPC to confirm both
//    low-amplitude vaektor_se3_D and nested ising_entropy pass the R² >= 0.9 gate.
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { collectVarNames, evaluateScalar, parseFormula, parseNode } from "../src/lib/spear/engine.js";

const HERE = typeof import.meta.dirname === "string"
  ? import.meta.dirname
  : dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "..");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(`FAIL: ${msg}`);
}

function assertClose(got: number, want: number, tol: number, label: string): void {
  assert(
    Number.isFinite(got) && Math.abs(got - want) <= tol,
    `${label}: got ${got}, want ${want} (tol ${tol})`,
  );
}

function assertThrows(fn: () => unknown, label: string): void {
  let threw = false;
  try {
    fn();
  } catch {
    threw = true;
  }
  assert(threw, `${label}: expected throw`);
}

function testParseFormulaEdgeCases(): void {
  const ising = "log(1 + exp(-2 * abs(x))) + (2 * abs(x) * exp(-2 * abs(x))) / (1 + exp(-2 * abs(x)))";
  const isingNode = parseFormula(ising);
  for (const x of [0, 0.5, 1.5, 3.0, 6.0]) {
    const ax = Math.abs(x);
    const y = Math.exp(-2 * ax);
    const ref = Math.log1p(y) + (2 * ax * y) / (1 + y);
    assertClose(evaluateScalar(isingNode, { x }), ref, 1e-12, `ising_entropy(${x})`);
  }

  assertClose(evaluateScalar(parseFormula("abs(x)"), { x: -3.5 }), 3.5, 1e-15, "abs(-3.5)");
  assertClose(evaluateScalar(parseFormula("(-x + 1)"), { x: 3 }), -2, 1e-15, "(-x + 1)@3");
  assertClose(evaluateScalar(parseFormula("(-x)\u00B2"), { x: 3 }), 9, 1e-15, "(-x)²@3");
  assertClose(evaluateScalar(parseFormula("2 * x^2"), { x: 3 }), 18, 1e-15, "2 * x^2@3");
  assertClose(evaluateScalar(parseFormula("(x)-2"), { x: 5 }), 3, 1e-15, "(x)-2@5");
  assertClose(evaluateScalar(parseFormula("x\u00B2-2"), { x: 3 }), 7, 1e-15, "x²-2@3");
  assertClose(
    evaluateScalar(parseFormula("(\n\tx\t+\n\t2\n) * 3"), { x: 4 }),
    18,
    1e-15,
    "multiline whitespace",
  );
  assertThrows(() => parseFormula(""), "empty formula");
  assertThrows(() => parseFormula("x +"), "dangling operator");
  console.log("PASS: parseFormula edge cases");
}

function testLedgerRoundTrip(): void {
  const ledger = JSON.parse(readFileSync(resolve(ROOT, "spear-hall-of-fame.json"), "utf8")) as Record<string, any>;
  let parsedCount = 0;
  let parityChecked = 0;
  for (const [id, entry] of Object.entries(ledger)) {
    const slots = [
      { label: `${id}.formula`, formula: entry.formula, tree: entry.tree },
      { label: `${id}.fast.formula`, formula: entry.fast?.formula, tree: entry.fast?.tree },
    ];
    for (const s of slots) {
      if (typeof s.formula !== "string" || !s.formula.trim()) continue;
      const ast = parseFormula(s.formula);
      parsedCount++;
      const vars = [...new Set(collectVarNames(ast))];
      if (s.tree) {
        const refAst = parseNode(s.tree);
        const pt: Record<string, number> = {};
        for (const v of vars) pt[v] = 0.7;
        const a = evaluateScalar(ast, pt);
        const b = evaluateScalar(refAst, pt);
        if (Number.isFinite(a) && Number.isFinite(b)) {
          // Displayed formulas round constants to 6 decimals; tolerate display rounding.
          const tol = 1e-3 * (1 + Math.abs(b));
          assert(Math.abs(a - b) <= tol, `${s.label} parity drift: ${a} vs ${b}`);
          parityChecked++;
        }
      }
    }
  }
  assert(parsedCount > 100, `expected >100 parsed ledger formulas, got ${parsedCount}`);
  console.log(`PASS: ledger parseFormula round-trip (${parsedCount} formulas, ${parityChecked} AST parity checks)`);
}

async function testMcpDiscover(): Promise<void> {
  const serverPath = resolve(ROOT, "packages", "spear-mcp", "dist", "server.mjs");
  const proc = spawn(process.execPath, [serverPath], {
    cwd: resolve(ROOT, "packages", "spear-mcp", "dist"),
    stdio: ["pipe", "pipe", "pipe"],
  });

  let nextId = 1;
  let buf = "";
  const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
  proc.stdout.on("data", (chunk: Buffer) => {
    buf += chunk.toString("utf8");
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const line of lines) {
      const t = line.trim();
      if (!t) continue;
      try {
        const msg = JSON.parse(t);
        if (msg.id != null && pending.has(msg.id)) {
          const p = pending.get(msg.id)!;
          pending.delete(msg.id);
          if (msg.error) p.reject(new Error(JSON.stringify(msg.error)));
          else p.resolve(msg.result);
        }
      } catch {}
    }
  });

  const rpc = (method: string, params: unknown) => {
    const id = nextId++;
    return new Promise<any>((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error(`timeout on ${method}`));
      }, 60000);
      pending.set(id, {
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });
  };

  try {
    await rpc("initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "test-parse-and-discover", version: "1.0" },
    });
    proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized", params: {} }) + "\n");

    const cases = [
      {
        id: "vaektor_se3_D",
        formula: "(1 - x * sin(x) / (2 * (1 - cos(x)))) / (x * x)",
        lo: 0.02,
        hi: 3.1,
      },
      {
        id: "ising_entropy",
        formula: "log(1 + exp(-2 * abs(x))) + (2 * abs(x) * exp(-2 * abs(x))) / (1 + exp(-2 * abs(x)))",
        lo: 0.0,
        hi: 6.0,
      },
    ];

    for (const c of cases) {
      const res = await rpc("tools/call", {
        name: "discover",
        arguments: {
          formula: c.formula,
          varName: "x",
          lo: c.lo,
          hi: c.hi,
          rows: 400,
          generations: 80,
          populationSize: 120,
          transcendentals: false,
        },
      });
      const text = res?.content?.[0]?.text ?? "";
      assert(!res?.isError, `MCP discover ${c.id} rejected: ${text}`);
      const data = JSON.parse(text);
      assert(data.r2 >= 0.9, `${c.id}: r2 ${data.r2} < 0.9`);
      assert(data.r2_holdout >= 0.9, `${c.id}: r2_holdout ${data.r2_holdout} < 0.9`);
      console.log(`PASS: MCP discover ${c.id} r2=${data.r2.toFixed(5)} r2_ho=${data.r2_holdout.toFixed(5)} formula=${data.discovered_formula}`);
    }
  } finally {
    proc.kill();
  }
}

async function main(): Promise<void> {
  testParseFormulaEdgeCases();
  testLedgerRoundTrip();
  await testMcpDiscover();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

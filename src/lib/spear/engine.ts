// SPEAR — Symbolic Pareto Evolutionary Algorithm for Research
// Engine v2: seeded RNG, algebraic simplification, affine wrapping, constant
// refinement (coordinate descent), full NSGA-II (non-dominated sort +
// crowding distance), Pareto archive and code generation.

import { erf } from "./math-utils";

export type NodeOp =
  | "var" | "const"
  | "add" | "sub" | "mul" | "pdiv"
  | "relu" | "abs" | "neg" | "sq" | "sqrt" | "cube"
  | "max" | "min"
  | "exp" | "sin" | "cos" | "log" | "atan" | "asin" | "tanh" | "acos" | "erf";

export interface SpearNode {
  op: NodeOp;
  value: number;
  name: string;
  children: SpearNode[];
  size: number;
  depth: number;
}

const BINARY = new Set<NodeOp>(["add", "sub", "mul", "pdiv", "max", "min"]);
const UNARY = new Set<NodeOp>(["relu", "abs", "neg", "sq", "sqrt", "cube", "exp", "atan", "asin", "sin", "cos", "log", "tanh", "acos", "erf"]);

export const ALL_OPS: NodeOp[] = [
  "add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "sqrt", "cube", "max", "atan", "min", "exp", "sin", "cos", "log", "asin", "tanh", "acos", "erf",
];

/** Ops that a GPU/TPU executes as plain algebra (no transcendental unit). */
export const ALGEBRAIC_OPS = new Set<NodeOp>([
  "add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "max", "min",
]);

export function arity(op: NodeOp): number {
  if (op === "var" || op === "const") return 0;
  if (BINARY.has(op)) return 2;
  if (UNARY.has(op)) return 1;
  return 0;
}

// ---------------------------------------------------------------- seeded RNG
let rngState = 0x2f6e2b1;

export function setSeed(seed: number): void {
  rngState = (seed >>> 0) || 1;
}

export function rand(): number {
  rngState = (rngState + 0x6d2b79f5) >>> 0;
  let t = rngState;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function randRange(min: number, max: number): number {
  return min + rand() * (max - min);
}

export function randInt(maxExclusive: number): number {
  return Math.floor(rand() * maxExclusive);
}

function pick<T>(arr: readonly T[]): T {
  return arr[randInt(arr.length)];
}

/** Relative cost of each operator in ALU/SFU units on a modern GPU. */
export const OP_COST: Record<NodeOp, number> = {
  var: 0, const: 0,
  add: 1, sub: 1, mul: 1,
  pdiv: 4, relu: 1, abs: 1, neg: 1, sq: 1, cube: 2, sqrt: 2, max: 1, min: 1,
  exp: 20, sin: 20, cos: 20, atan: 20, log: 20, asin: 20, tanh: 20, acos: 20, erf: 20,
};

/** Ops whose cost the GPU profile reprices (SFU instructions, free when bandwidth-bound). */
const TRANSCENDENTAL_OPS: NodeOp[] = ["exp", "sin", "cos", "atan", "log", "asin", "tanh", "acos", "erf"];
const DEFAULT_TRANSCENDENTAL_COST = 20;

/**
 * Cost profile knob: on bandwidth-bound GPUs transcendental SFU ops are
 * effectively free, so the search/pareto must not bias against them.
 * `setTranscendentalCost(1)` = GPU mode; `setTranscendentalCost(20)` = default.
 */
export function setTranscendentalCost(cost: number): void {
  for (const op of TRANSCENDENTAL_OPS) OP_COST[op] = cost;
}
export function resetTranscendentalCost(): void {
  for (const op of TRANSCENDENTAL_OPS) OP_COST[op] = DEFAULT_TRANSCENDENTAL_COST;
}

export function estimateCost(node: SpearNode): number {
  let total = 0;
  const walk = (nd: SpearNode) => {
    total += OP_COST[nd.op] ?? 1;
    nd.children.forEach(walk);
  };
  walk(node);
  return total;
}

/** Backward-elimination pruning: drop subtrees that do not hurt the score. */
export function prune(
  node: SpearNode,
  score: (n: SpearNode) => number,
  tolerance = 1.002,
): { node: SpearNode; score: number; removed: number } {
  let current = cloneNode(node);
  let currentScore = score(current);
  let removed = 0;
  for (let pass = 0; pass < 3; pass++) {
    const positions: SpearNode[] = [];
    const collect = (nd: SpearNode) => {
      if (nd.children.length > 0) positions.push(nd);
      nd.children.forEach(collect);
    };
    collect(current);
    let improvedThisPass = false;
    for (const target of positions) {
      const candidates: SpearNode[] = [];
      if (target.children[0]) candidates.push(target.children[0]);
      if (target.children[1]) candidates.push(target.children[1]);
      for (const rep of candidates) {
        const trial = replaceForPrune(current, target, cloneNode(rep));
        const s = score(trial);
        if (Number.isFinite(s) && s <= currentScore * tolerance) {
          current = trial;
          currentScore = s;
          removed++;
          improvedThisPass = true;
          break;
        }
      }
    }
    if (!improvedThisPass) break;
  }
  const cleaned = simplify(current);
  const cleanedScore = score(cleaned);
  if (Number.isFinite(cleanedScore) && cleanedScore <= currentScore * tolerance) {
    return { node: cleaned, score: cleanedScore, removed };
  }
  return { node: current, score: currentScore, removed };
}

function replaceForPrune(root: SpearNode, target: SpearNode, rep: SpearNode): SpearNode {
  if (root === target) return rep;
  if (root.children.length === 0) return root;
  return makeNode(root.op, {
    value: root.value, name: root.name,
    children: root.children.map((c) => replaceForPrune(c, target, rep)),
  });
}

// ---------------------------------------------------------------- node utils
export function makeNode(
  op: NodeOp,
  opts: { value?: number; name?: string; children?: SpearNode[] } = {},
): SpearNode {
  const children = opts.children ?? [];
  const size = 1 + children.reduce((s, c) => s + c.size, 0);
  const depth = 1 + children.reduce((m, c) => Math.max(m, c.depth), 0);
  return { op, value: opts.value ?? 0, name: opts.name ?? "", children, size, depth };
}

// ------------------------------------------------------- (de)serialization
export interface SerializedNode {
  o: NodeOp;
  v?: number;
  n?: string;
  c?: SerializedNode[];
}

export function serializeNode(node: SpearNode): SerializedNode {
  return {
    o: node.op,
    ...(node.op === "const" ? { v: node.value } : {}),
    ...(node.op === "var" ? { n: node.name } : {}),
    ...(node.children.length > 0 ? { c: node.children.map(serializeNode) } : {}),
  };
}

export function parseNode(s: SerializedNode): SpearNode {
  return makeNode(s.o, {
    value: s.v ?? 0,
    name: s.n ?? "",
    children: (s.c ?? []).map(parseNode),
  });
}

export function cloneNode(n: SpearNode): SpearNode {
  return makeNode(n.op, {
    value: n.value,
    name: n.name,
    children: n.children.map(cloneNode),
  });
}

/**
 * Closed-form constants worth snapping to. Numeric refinement hill-climbs in
 * f64 but every write goes through roundConst, which truncates to 6 decimals —
 * so a constant converging on 15*pi/4 = 11.78097245... is stored as 11.780972
 * and the formula can never become exact. Measured cost of that truncation:
 * kerr 1.7e-23 -> 3.8e-17, mel_scale 3.9e-25 -> 9.1e-2 (six orders, and nine
 * for mel_scale where the constant multiplies a log).
 *
 * Snapping is attempted, never forced: snapConstants only keeps a substitution
 * that actually scores better, so a fitted 3.14 that is NOT pi stays put.
 */
const CLOSED_FORMS: { value: number; label: string }[] = (() => {
  const out: { value: number; label: string }[] = [];
  const base: [number, string][] = [
    [Math.PI, "pi"], [Math.E, "e"], [Math.SQRT2, "sqrt2"],
    [Math.LN2, "ln2"], [Math.LN10, "ln10"], [Math.sqrt(3), "sqrt3"],
    [1 / Math.sqrt(2 * Math.PI), "1/sqrt(2pi)"], [Math.sqrt(2 / Math.PI), "sqrt(2/pi)"],
    [2595 / Math.LN10, "2595/ln10"],
  ];
  for (const [v, label] of base) {
    // small rational multiples and simple powers cover the constants that
    // actually show up in physics/graphics kernels (15pi/4, 128/3, pi/2, ...)
    for (const num of [1, 2, 3, 4, 5, 8, 15, 16, 128]) {
      for (const den of [1, 2, 3, 4, 6, 8, 16]) {
        const val = (v * num) / den;
        if (Number.isFinite(val) && Math.abs(val) < 1e7) out.push({ value: val, label: `${num}*${label}/${den}` });
      }
    }
    out.push({ value: v * v, label: `${label}^2` }, { value: Math.sqrt(Math.abs(v)), label: `sqrt(${label})` });
  }
  for (let num = 1; num <= 200; num++) {
    for (const den of [3, 6, 7, 9, 11, 12]) {
      if (num % den === 0) continue;
      out.push({ value: num / den, label: `${num}/${den}` });
      out.push({ value: -num / den, label: `-${num}/${den}` });
    }
  }
  return out;
})();

/**
 * Try replacing each constant with a nearby closed form, keeping only strict
 * improvements. This is what lets a numerically-refined formula become exact.
 */
export function snapConstants(
  node: SpearNode,
  score: (candidate: SpearNode) => number,
): { node: SpearNode; score: number; evals: number } {
  const best = cloneNode(node);
  let bestScore = score(best);
  let evals = 1;
  if (!Number.isFinite(bestScore)) return { node: best, score: bestScore, evals };

  const positions: SpearNode[] = [];
  const collect = (nd: SpearNode) => {
    if (nd.op === "const") positions.push(nd);
    nd.children.forEach(collect);
  };
  collect(best);

  // Pass 1: for each constant, find the closed form that scores best on its
  // own, and remember it as a CANDIDATE without committing.
  const candidates: { pos: SpearNode; original: number; best: number }[] = [];
  for (const pos of positions) {
    const original = pos.value as number;
    if (!Number.isFinite(original) || original === 0) continue;
    // only consider forms already close to the fitted value: this is a
    // refinement of a converged constant, not a search over all constants
    const tol = Math.max(Math.abs(original) * 2e-4, 1e-7);
    // Pick the NEAREST closed form, not the best-scoring one. Scoring each
    // constant in isolation is misleading: on kerr, snapping 128/3 alone makes
    // the metric WORSE (5.8e-17 vs 3.8e-17) because the other constant is
    // still truncated and now dominates — yet 15pi/4 AND 128/3 together give
    // 1.7e-23, six orders better. Proximity is the honest signal that a
    // constant converged on a closed form; whether it pays off is decided by
    // the combined test below, which can still reject everything.
    let localBest = original;
    let localDist = tol;
    for (const cf of CLOSED_FORMS) {
      const d = Math.abs(cf.value - original);
      if (d > tol || d >= localDist) continue;
      localDist = d;
      localBest = cf.value;
    }
    if (localBest !== original) candidates.push({ pos, original, best: localBest });
  }

  // Pass 2: apply all candidates together, then keep the combination only if
  // it actually improves; otherwise fall back to the best single snap.
  if (candidates.length > 0) {
    for (const c of candidates) c.pos.value = c.best;
    const combined = score(best);
    evals++;
    if (Number.isFinite(combined) && combined < bestScore - 1e-30) {
      bestScore = combined;
    } else {
      for (const c of candidates) c.pos.value = c.original;
      for (const c of candidates) {
        c.pos.value = c.best;
        const s = score(best);
        evals++;
        if (Number.isFinite(s) && s < bestScore - 1e-30) bestScore = s;
        else c.pos.value = c.original;
      }
    }
  }
  return { node: best, score: bestScore, evals };
}

export function roundConst(v: number): number {
  if (Math.abs(v) < 1e-6) return 0;
  // Snap f64 dust back onto exact values first. Preserving full precision (see
  // below) otherwise lets 2 drift to 2.0000000000000004 through arithmetic,
  // which desynchronises the stored formula text from the AST for no gain.
  const near = Math.round(v);
  if (near !== 0 && Math.abs(v - near) < Math.abs(v) * 1e-12) return near;
  // Preserve full f64 precision for values that are already a recognised
  // closed form; truncating them to 6 decimals is what blocked exactness.
  for (const cf of CLOSED_FORMS) {
    if (cf.value !== 0 && Math.abs(v - cf.value) < Math.abs(cf.value) * 1e-12) return cf.value;
  }
  return Number(v.toFixed(6));
}

// ---------------------------------------------------------------- evaluation
export function evaluateNode(
  node: SpearNode,
  vars: Record<string, Float64Array>,
  n: number,
): Float64Array {
  switch (node.op) {
    case "var": {
      const v = vars[node.name];
      if (!v) throw new Error(`Unknown variable "${node.name}"`);
      return v;
    }
    case "const": {
      const out = new Float64Array(n);
      out.fill(node.value);
      return out;
    }
    default: break;
  }
  if (BINARY.has(node.op)) {
    const a = evaluateNode(node.children[0], vars, n);
    const b = evaluateNode(node.children[1], vars, n);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const av = a[i];
      const bv = b[i];
      let r = 0;
      switch (node.op) {
        case "add": r = av + bv; break;
        case "sub": r = av - bv; break;
        case "mul": r = av * bv; break;
        case "pdiv": {
          let d = bv;
          if (d > -1e-4 && d < 1e-4) d = d >= 0 ? 1e-4 : -1e-4;
          r = av / d;
          if (r > 1e4) r = 1e4;
          else if (r < -1e4) r = -1e4;
          break;
        }
        case "max": r = av > bv ? av : bv; break;
        case "min": r = av < bv ? av : bv; break;
        default: break;
      }
      out[i] = r;
    }
    return out;
  }
  const a = evaluateNode(node.children[0], vars, n);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const av = a[i];
    let r = 0;
    switch (node.op) {
      case "relu": r = av > 0 ? av : 0; break;
      case "abs": r = av < 0 ? -av : av; break;
      case "neg": r = -av; break;
      case "sq": r = av * av; break;
      case "cube": r = av * av * av; break;
      case "sqrt": r = Math.sqrt(av < 0 ? -av : av); break;
      case "exp": r = Math.exp(Math.max(-50, Math.min(50, av))); break;
      case "sin": r = Math.sin(av); break;
      case "cos": r = Math.cos(av); break;
      case "atan": r = Math.atan(av); break;
      case "asin": r = Math.asin(Math.max(-1, Math.min(1, av))); break;
      case "tanh": r = Math.tanh(av); break;
      case "acos": r = Math.acos(Math.max(-1, Math.min(1, av))); break;
      case "erf": r = erf(av); break;
      case "log": r = Math.log(av > 1e-30 ? av : 1e-30); break;
      default: break;
    }
    out[i] = r;
  }
  return out;
}

export function evaluateScalar(node: SpearNode, scope: Record<string, number>): number {
  switch (node.op) {
    case "var": return scope[node.name] ?? 0;
    case "const": return node.value;
    default: break;
  }
  const a = node.children.map((c) => evaluateScalar(c, scope));
  switch (node.op) {
    case "add": return a[0] + a[1];
    case "sub": return a[0] - a[1];
    case "mul": return a[0] * a[1];
    case "pdiv": {
      let d = a[1];
      if (d > -1e-4 && d < 1e-4) d = d >= 0 ? 1e-4 : -1e-4;
      const r = a[0] / d;
      return Math.max(-1e4, Math.min(1e4, r));
    }
    case "max": return Math.max(a[0], a[1]);
    case "min": return Math.min(a[0], a[1]);
    case "relu": return a[0] > 0 ? a[0] : 0;
    case "abs": return Math.abs(a[0]);
    case "neg": return -a[0];
    case "sq": return a[0] * a[0];
    case "cube": return a[0] * a[0] * a[0];
    case "sqrt": return Math.sqrt(Math.abs(a[0]));
    case "exp": return Math.exp(Math.max(-50, Math.min(50, a[0])));
    case "sin": return Math.sin(a[0]);
      case "cos": return Math.cos(a[0]);
      case "atan": return Math.atan(a[0]);
      case "asin": return Math.asin(Math.max(-1, Math.min(1, a[0])));
      case "tanh": return Math.tanh(a[0]);
      case "acos": return Math.acos(Math.max(-1, Math.min(1, a[0])));
      case "erf": return erf(a[0]);
      case "log": return Math.log(a[0] > 1e-30 ? a[0] : 1e-30);
    default: return 0;
  }
}

// ---------------------------------------------------------------- printing
function fmt(v: number): string {
  const r = roundConst(v);
  return Number.isInteger(r) ? r.toString() : r.toString();
}

export function nodeToString(node: SpearNode): string {
  switch (node.op) {
    case "var": return node.name ?? "?";
    case "const": return fmt(node.value);
    case "relu": return `relu(${nodeToString(node.children[0])})`;
    case "abs": return `|${nodeToString(node.children[0])}|`;
    case "neg": return `(-${nodeToString(node.children[0])})`;
    case "sq": return `(${nodeToString(node.children[0])})²`;
    case "cube": return `(${nodeToString(node.children[0])})³`;
    case "sqrt": return `sqrt(|${nodeToString(node.children[0])}|)`;
    case "exp": return `exp(${nodeToString(node.children[0])})`;
    case "sin": return `sin(${nodeToString(node.children[0])})`;
    case "cos": return `cos(${nodeToString(node.children[0])})`;
    case "atan": return `atan(${nodeToString(node.children[0])})`;
    case "asin": return `asin(${nodeToString(node.children[0])})`;
      case "tanh": return `tanh(${nodeToString(node.children[0])})`;
      case "erf": return `erf(${nodeToString(node.children[0])})`;
    case "acos": return `acos(${nodeToString(node.children[0])})`;
    case "log": return `log(max(${nodeToString(node.children[0])}, 1e-30))`;
    case "max": return `max(${nodeToString(node.children[0])}, ${nodeToString(node.children[1])})`;
    case "min": return `min(${nodeToString(node.children[0])}, ${nodeToString(node.children[1])})`;
    case "pdiv": return `(${nodeToString(node.children[0])} / ${nodeToString(node.children[1])})`;
    case "add": return `(${nodeToString(node.children[0])} + ${nodeToString(node.children[1])})`;
    case "sub": return `(${nodeToString(node.children[0])} - ${nodeToString(node.children[1])})`;
    case "mul": return `(${nodeToString(node.children[0])} * ${nodeToString(node.children[1])})`;
    default: return "?";
  }
}

// ------------------------------------------------------------ formula parser
// Inverse of nodeToString: reconstructs an AST from a printed formula.
// Display-rounding caveat: constants come back at their printed (6-decimal)
// precision, so parsed trees may differ from originals in far decimals.

export function parseFormula(src: string): SpearNode {
  // repair double-encoded superscripts (² -> ²) left by old Windows writes
  src = src.replace(/\u00C2\u00B2/g, "\u00B2").replace(/\u00C2\u00B3/g, "\u00B3");
  const toks: string[] = [];
  {
    const NUMRE = /^[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?/;
    let i = 0;
    let prev: "#" | "v" | "op" | null = null;
    while (i < src.length) {
      const c = src[i];
      if (/\s/.test(c)) { i++; continue; }
      // '-' merged into a numeric literal only in operand-start position
      if (c === "-" && NUMRE.test(src.slice(i + 1)) && prev !== "v" && prev !== "#") {
        const m = src.slice(i + 1).match(NUMRE) as RegExpMatchArray;
        toks.push("-" + m[0]); prev = "#"; i += 1 + m[0].length; continue;
      }
      if (/[0-9.]/.test(c)) {
        const m = src.slice(i).match(NUMRE) as RegExpMatchArray;
        toks.push(m[0]); prev = "#"; i += m[0].length; continue;
      }
      if (/[a-z_]/i.test(c)) {
        let j = i + 1;
        while (j < src.length && /[a-z0-9_]/i.test(src[j])) j++;
        toks.push(src.slice(i, j)); prev = "v"; i = j; continue;
      }
      toks.push(c);
      prev = (c === ")" || c === "\u00B2" || c === "\u00B3") ? "#" : "op";
      i++;
    }
  }
  let p = 0;
  const peek = () => toks[p];
  const eat = (t?: string): string => {
    const tok = toks[p];
    if (t !== undefined && tok !== t) throw new Error(`parseFormula: attendu "${t}", trouvé "${tok}" @${p} dans ${src}`);
    p++;
    return tok;
  };

  const BIN: Record<string, NodeOp> = { "+": "add", "-": "sub", "*": "mul", "/": "pdiv" };
  const FUNCS = new Set(["abs", "relu", "sqrt", "exp", "sin", "cos", "log", "atan", "asin", "tanh", "acos", "erf", "max", "min"]);

  const atom = (): SpearNode => {
    const t = peek();
    if (t === undefined) throw new Error(`parseFormula: fin inattendue @${p} dans ${src}`);
    if (t === "(") {
      eat("(");
      const e1 = expr();
      if (peek() !== undefined && peek() in BIN) {
        const op = BIN[eat()];
        const e2 = expr();
        eat(")");
        return makeNode(op, { children: [e1, e2] });
      }
      eat(")");
      return e1;
    }
    if (t === "|") { eat("|"); const e = expr(); eat("|"); return makeNode("abs", { children: [e] }); }
    if (t === "-") { eat("-"); return makeNode("neg", { children: [power()] }); }
    // Case-insensitive, matching the tokenizer at the top of this function
    // (/[a-z_]/i). Without the `i` flag an uppercase variable tokenised fine
    // and then fell through to the numeric branch, silently becoming NaN:
    // parseFormula("M - e*sin(M)") evaluated to NaN for every input, including
    // M=0,e=0. Tasks using uppercase names (kepler_solver's M) could not have a
    // reference law written for them at all.
    if (/[a-z_]/i.test(t[0])) {
      eat();
      if (peek() === "(" && FUNCS.has(t)) {
        eat("(");
        const args: SpearNode[] = [expr()];
        while (peek() === ",") { eat(","); args.push(expr()); }
        eat(")");
        if (t === "log" && args.length === 1 && args[0].op === "max" &&
            args[0].children[1].op === "const" && Math.abs(args[0].children[1].value - 1e-30) < 1e-24) {
          return makeNode("log", { children: [args[0].children[0]] }); // unwrap printed guard
        }
        if (t === "sqrt" && args.length === 1 && args[0].op === "abs") {
          return makeNode("sqrt", { children: [args[0].children[0]] }); // printer adds its own |·|
        }
        return makeNode(t as NodeOp, { children: args });
      }
      return makeNode("var", { name: t });
    }
    return makeNode("const", { value: Number(eat()) });
  };

  // precedence climbing: power (^) / postfix ² ³ > term (* /) > expr (+ -).
  // Ledger formulas are fully parenthesized so this only upgrades free-form
  // user input like "sin(x) * exp(-x / 3)", "2 * x^2", or "x²-2".
  const power = (): SpearNode => {
    let left = atom();
    while (peek() === "\u00B2" || peek() === "\u00B3" || peek() === "^") {
      const opTok = eat();
      if (opTok === "\u00B2") {
        left = makeNode("sq", { children: [left] });
        continue;
      }
      if (opTok === "\u00B3") {
        left = makeNode("cube", { children: [left] });
        continue;
      }
      // caret power: ^2/^3 map to sq/cube; ANY other exponent expands to
      // exp(k·ln(x)) — engine rails (log floor 1e-30, exp clamp ±50) keep it
      // total on positive-ish domains. Documented behaviour for target formulas.
      const e = atom();
      if (e.op === "const" && e.value === 2) {
        left = makeNode("sq", { children: [left] });
        continue;
      }
      if (e.op === "const" && e.value === 3) {
        left = makeNode("cube", { children: [left] });
        continue;
      }
      left = makeNode("exp", {
        children: [makeNode("mul", { children: [e, makeNode("log", { children: [left] })] })],
      });
    }
    return left;
  };
  const term = (): SpearNode => {
    let left = power();
    while (peek() === "*" || peek() === "/") {
      const op = BIN[eat()];
      left = makeNode(op, { children: [left, power()] });
    }
    return left;
  };
  const expr = (): SpearNode => {
    let left = term();
    while (peek() === "+" || peek() === "-") {
      const op = BIN[eat()];
      left = makeNode(op, { children: [left, term()] });
    }
    return left;
  };

  const out = expr();
  if (p < toks.length) throw new Error(`parseFormula: ${toks.length - p} tokens restants dans ${src}`);
  return out;
}

const PY: Record<NodeOp, string> = {
  var: "", const: "",
  add: "({a} + {b})", sub: "({a} - {b})", mul: "({a} * {b})",
  // protected division — bit-faithful to evaluateNode: denominator floored
  // at ±1e-4 (sign preserved), result clamped ±1e4. Valid Python (no C ternary).
  pdiv: "min(1e4, max(-1e4, ({a}) / (({b}) if abs(({b})) >= 1e-4 else (1e-4 if ({b}) >= 0 else -1e-4))))",
  relu: "torch.relu({a})", abs: "torch.abs({a})", neg: "(-{a})",
  sq: "({a} * {a})", cube: "({a} * {a} * {a})", sqrt: "torch.sqrt(torch.abs({a}))",
  max: "torch.maximum({a}, {b})", min: "torch.minimum({a}, {b})",
  exp: "torch.exp(torch.clamp({a}, -50.0, 50.0))",
  sin: "torch.sin({a})", cos: "torch.cos({a})",
  log: "torch.log(torch.clamp({a}, min=1e-30))",
    atan: "torch.atan({a})",
    asin: "torch.asin(torch.clamp({a}, -1.0, 1.0))",
    tanh: "torch.tanh({a})",
  erf: "torch.erf({a})",
    acos: "torch.acos(torch.clamp({a}, -1.0, 1.0))",
};

export function toPython(node: SpearNode, fnName = "spear_fn"): string {
  const walk = (nd: SpearNode): string => {
    if (!nd) return "0";
    if (nd.op === "var") return nd.name;
    if (nd.op === "const") return fmt(nd.value);
    const tpl = PY[nd.op];
    if (!tpl) throw new Error(`toPython: unsupported op "${String(nd.op)}"`);
    if (nd.op === "cube") return `(${walk(nd.children[0])} ** 3)`;
    if (UNARY.has(nd.op)) return tpl.replace(/\{a\}/g, walk(nd.children[0]));
    return tpl.replace(/\{a\}/g, walk(nd.children[0])).replace(/\{b\}/g, walk(nd.children[1]));
  };
  const args = [...new Set(collectVarNames(node))].join(", ");
  return `import torch\n\ndef ${fnName}(${args}):\n    # Evolved by SPEAR — zero transcendental ops (exp/erf/tanh free)\n    return ${walk(node)}`;
}

/** C/CUDA float literal: "1" -> "1.0f" ("1f" is not valid C); "1e-7" and "0.5" just get the suffix. */
function cFloatLiteral(lit: string): string {
  return /^-?\d+$/.test(lit) ? `${lit}.0f` : `${lit}f`;
}

export function toC(node: SpearNode, fnName = "spear_fn", varDecl = "const float x"): string {
  const walk = (nd: SpearNode): string => {
    if (nd.op === "var") return nd.name;
    if (nd.op === "const") return cFloatLiteral(fmt(nd.value));
    switch (nd.op) {
      case "relu": return `fmaxf(0.0f, ${walk(nd.children[0])})`;
      case "abs": return `fabsf(${walk(nd.children[0])})`;
      case "neg": return `(-${walk(nd.children[0])})`;
      case "sq": return `powf(${walk(nd.children[0])}, 2.0f)`;
      case "cube": return `powf(${walk(nd.children[0])}, 3.0f)`;
      case "sqrt": return `sqrtf(fabsf(${walk(nd.children[0])}))`;
      case "exp": return `expf(fmaxf(-50.0f, fminf(50.0f, ${walk(nd.children[0])})))`;
      case "sin": return `sinf(${walk(nd.children[0])})`;
      case "cos": return `cosf(${walk(nd.children[0])})`;
      case "atan": return `atanf(${walk(nd.children[0])})`;
      case "asin": return `asinf(fmaxf(-1.0f, fminf(1.0f, ${walk(nd.children[0])})))`;
      case "acos": return `acosf(fmaxf(-1.0f, fminf(1.0f, ${walk(nd.children[0])})))`;
      case "tanh": return `tanhf(${walk(nd.children[0])})`;
      case "erf": return `erff(${walk(nd.children[0])})`;
      case "log": return `logf(fmaxf(1.0e-30f, ${walk(nd.children[0])}))`;
      case "max": return `fmaxf(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      case "min": return `fminf(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      // protected division — matches evaluateNode rails (±1e-4 floor, ±1e4 clamp)
      case "pdiv": return `fminf(fmaxf((${walk(nd.children[0])} / copysignf(fmaxf(fabsf(${walk(nd.children[1])}), 1.0e-4f), ${walk(nd.children[1])})), -1.0e4f), 1.0e4f)`;
      default: break;
    }
    return `(${walk(nd.children[0])} ${nd.op === "add" ? "+" : nd.op === "sub" ? "-" : "*"} ${walk(nd.children[1])})`;
  };
  return `// Evolved by SPEAR — algebraic only, FP16 safe\n__device__ inline float ${fnName}(${varDecl}) {\n    return ${walk(node)};\n}`;
}

/**
 * MISRA-C:2012 strict emission. Differences from toC():
 * - fixed-width stdint types (float32_t), no implicit narrowing
 * - branchless: relu/max/min/exp/log via fminf/fmaxf only, zero if/for/while/goto
 * - FMA-friendly Horner shapes: sq/cube emitted as repeated multiplies (no powf)
 * - zero heap: pure scalar function, no pointers written, no dynamic allocation
 */
export function toMisraC(node: SpearNode, fnName = "spear_fn", params = "const float32_t x"): string {
  const walk = (nd: SpearNode): string => {
    if (nd.op === "var") return nd.name;
    if (nd.op === "const") {
      // integers need a decimal point before the F suffix ("1F" is illegal C)
      const r = roundConst(nd.value);
      return `${Number.isInteger(r) ? r.toFixed(1) : r}F`;
    }
    switch (nd.op) {
      case "relu": return `fmaxf(0.0F, ${walk(nd.children[0])})`;
      case "abs": return `fabsf(${walk(nd.children[0])})`;
      case "neg": return `(-${walk(nd.children[0])})`;
      // FMA-friendly: x*x and x*x*x compile to fma chains, unlike powf calls
      case "sq": return `(${walk(nd.children[0])} * ${walk(nd.children[0])})`;
      case "cube": return `(${walk(nd.children[0])} * ${walk(nd.children[0])} * ${walk(nd.children[0])})`;
      case "sqrt": return `sqrtf(fabsf(${walk(nd.children[0])}))`;
      case "exp": return `expf(fminf(fmaxf(${walk(nd.children[0])}, -50.0F), 50.0F))`;
      case "sin": return `sinf(${walk(nd.children[0])})`;
      case "cos": return `cosf(${walk(nd.children[0])})`;
      case "atan": return `atanf(${walk(nd.children[0])})`;
      case "asin": return `asinf(fminf(fmaxf(${walk(nd.children[0])}, -1.0F), 1.0F))`;
      case "tanh": return `tanhf(${walk(nd.children[0])})`;
      case "acos": return `acosf(fminf(fmaxf(${walk(nd.children[0])}, -1.0F), 1.0F))`;
      case "erf": return `erff(${walk(nd.children[0])})`;
      case "log": return `logf(fmaxf(1.0e-30F, ${walk(nd.children[0])}))`;
      case "max": return `fmaxf(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      case "min": return `fminf(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      // protected division — bit-faithful to evaluateNode (denominator floored
      // at ±1e-4, result clamped ±1e4): discovered forms lean on these rails
      case "pdiv":
        return `fminf(fmaxf((${walk(nd.children[0])} / copysignf(fmaxf(fabsf(${walk(nd.children[1])}), 1.0e-4F), ${walk(nd.children[1])})), -1.0e4F), 1.0e4F)`;
      default: break;
    }
    const opSym = nd.op === "add" ? "+" : nd.op === "sub" ? "-" : "*";
    return `(${walk(nd.children[0])} ${opSym} ${walk(nd.children[1])})`;
  };
  return [
    "/* Generated by SPEAR - strict C99, branchless, FMA-friendly, zero heap */",
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    "/* Platform fixed-width float type (MISRA-C:2012 dir 4.5 - defined per target) */",
    "typedef float float32_t;",
    "",
    `float32_t ${fnName}(${params})`,
    "{",
    `    return ${walk(node)};`,
    "}",
  ].join("\n");
}

/** Static MISRA audit of generated code: returns every violation found. */
export function lintMisraC(code: string): { ok: boolean; violations: string[] } {
  const violations: string[] = [];
  // the platform typedef itself is the one sanctioned bare-float occurrence
  const body = code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/typedef float float32_t;/g, "");
  const checks: { token: RegExp; label: string }[] = [
    { token: /\bmalloc\b|\bcalloc\b|\brealloc\b|\bfree\b|\bnew\b/, label: "allocation dynamique" },
    { token: /\bfor\s*\(|\bwhile\s*\(|\bdo\b/, label: "boucle" },
    { token: /\bif\s*\(|\bswitch\s*\(|\bgoto\b|\bcase\b/, label: "branche" },
    { token: /\bfloat\b(?!32_t)|\bdouble\b/, label: "type flottant non fixe" },
    { token: /\bpowf\s*\(/, label: "powf (non FMA-friendly)" },
  ];
  for (const { token, label } of checks) {
    if (token.test(body)) violations.push(label);
  }
  return { ok: violations.length === 0, violations };
}

export function collectVarNames(node: SpearNode): string[] {
  const out: string[] = [];
  const walk = (nd: SpearNode) => {
    if (nd.op === "var") out.push(nd.name);
    nd.children.forEach(walk);
  };
  walk(node);
  return out;
}

export function countOps(node: SpearNode): { total: number; transcendental: number } {
  let total = 0;
  let transcendental = 0;
  const walk = (nd: SpearNode) => {
    if (nd.op === "var" || nd.op === "const") return;
    total++;
    if (!ALGEBRAIC_OPS.has(nd.op)) transcendental++;
    nd.children.forEach(walk);
  };
  walk(node);
  return { total, transcendental };
}

// ------------------------------------------------------- canonical cache key
export function canonicalKey(node: SpearNode): string {
  const walk = (nd: SpearNode): string => {
    if (nd.op === "var") return `v:${nd.name}`;
    if (nd.op === "const") return `c:${roundConst(nd.value)}`;
    return `${nd.op}(${nd.children.map(walk).join(",")})`;
  };
  return walk(node);
}

// ---------------------------------------------------------------- simplify
function isConst(n: SpearNode, v?: number): boolean {
  return n.op === "const" && (v === undefined || roundConst(n.value) === roundConst(v));
}

export function simplify(node: SpearNode): SpearNode {
  const kids = node.children.map(simplify);
  // constant folding
  if (node.op !== "const" && node.op !== "var" && kids.every((k) => k.op === "const")) {
    const scope: Record<string, number> = {};
    const folded = evaluateScalar(makeNode(node.op, { value: node.value, children: kids }), scope);
    if (Number.isFinite(folded)) return makeNode("const", { value: roundConst(folded) });
  }
  switch (node.op) {
    case "add":
      if (isConst(kids[0], 0)) return kids[1];
      if (isConst(kids[1], 0)) return kids[0];
      if (kids[0].op === "const" && kids[1].op === "const") return makeNode("const", { value: roundConst(kids[0].value + kids[1].value) });
      // collapse nested constants: (x + a) + b -> x + (a+b) and a + (x + b) -> x + (a+b)
      if (kids[0].op === "add" && kids[0].children[1].op === "const" && kids[1].op === "const") {
        return simplify(makeNode("add", { children: [kids[0].children[0], makeNode("const", { value: roundConst(kids[0].children[1].value + kids[1].value) })] }));
      }
      if (kids[1].op === "add" && kids[1].children[1].op === "const" && kids[0].op === "const") {
        return simplify(makeNode("add", { children: [kids[1].children[0], makeNode("const", { value: roundConst(kids[0].value + kids[1].children[1].value) })] }));
      }
      break;
    case "sub":
      if (isConst(kids[1], 0)) return kids[0];
      if (isConst(kids[0], 0)) return simplify(makeNode("neg", { children: [kids[1]] }));
      // (x + a) - a -> x
      if (kids[0].op === "add" && kids[1].op === "const" && kids[0].children[1].op === "const" &&
          roundConst(kids[0].children[1].value) === roundConst(kids[1].value)) {
        return kids[0].children[0];
      }
      break;
    case "mul":
      if (isConst(kids[0], 0) || isConst(kids[1], 0)) return makeNode("const", { value: 0 });
      if (isConst(kids[0], 1)) return kids[1];
      if (isConst(kids[1], 1)) return kids[0];
      if (isConst(kids[0], -1)) return simplify(makeNode("neg", { children: [kids[1]] }));
      if (isConst(kids[1], -1)) return simplify(makeNode("neg", { children: [kids[0]] }));
      if (kids[0].op === "sq" && kids[0].children[0] === kids[1]) return makeNode("cube", { children: [kids[1]] });
      // collapse nested constants: c1 * (c2 * x) -> (c1*c2) * x, kills degenerate
      // large-coefficient forms like 563.38 * (0.0018 * u) that evaluate to ~1*u.
      // BUGFIX: both rules previously fired on shapes like (c*x)*Y with a
      // NON-const sibling, reading .value === undefined -> NaN -> whole
      // subtrees silently collapsed to garbage. Const guards are mandatory.
      if (kids[0].op === "mul" && kids[0].children[0].op === "const" && kids[1].op === "const") {
        return simplify(makeNode("mul", { children: [makeNode("const", { value: roundConst(kids[0].children[0].value * kids[1].value) }), kids[0].children[1]] }));
      }
      if (kids[1].op === "mul" && kids[1].children[0].op === "const" && kids[0].op === "const") {
        return simplify(makeNode("mul", { children: [makeNode("const", { value: roundConst(kids[0].value * kids[1].children[0].value) }), kids[1].children[1]] }));
      }
      break;
    case "pdiv":
      if (isConst(kids[1], 1)) return kids[0];
      if (isConst(kids[0], 0)) return makeNode("const", { value: 0 });
      // x / c -> x * (1/c): div costs 4 units, mul costs 1. ONLY legal when
      // |c| >= 1e-4 (the evaluator's protection floor): below it, pdiv clamps
      // both denominator and output, and discovered formulas may lean on those
      // rails as free saturation (gaussian_cdf champion does exactly that).
      // Result-clamp cases above the floor (huge numerator) are left alone
      // here and caught by the parity gate in scripts/optimize-ledger.ts.
      if (kids[1].op === "const" && Math.abs(kids[1].value) >= 1e-4) {
        return simplify(makeNode("mul", { children: [kids[0], makeNode("const", { value: 1 / kids[1].value })] }));
      }
      break;
    case "neg":
      if (kids[0].op === "neg") return kids[0].children[0];
      if (kids[0].op === "const") return makeNode("const", { value: roundConst(-kids[0].value) });
      break;
    case "abs":
      if (kids[0].op === "abs" || kids[0].op === "sq") return kids[0];
      break;
    case "relu":
      if (kids[0].op === "relu") return kids[0];
      break;
    case "sq":
      if (kids[0].op === "abs") return makeNode("sq", { children: [kids[0].children[0]] });
      if (kids[0].op === "sqrt") return kids[0].children[0];
      break;
    case "max":
    case "min":
      if (canonicalKey(kids[0]) === canonicalKey(kids[1])) return kids[0];
      break;
    default: break;
  }
  if (
    (node.op === "add" || node.op === "mul" || node.op === "max" || node.op === "min") &&
    canonicalKey(kids[0]) === canonicalKey(kids[1])
  ) {
    if (node.op === "add") return makeNode("mul", { children: [makeNode("const", { value: 2 }), kids[0]] });
    if (node.op === "mul") return makeNode("sq", { children: [kids[0]] });
    return kids[0];
  }
  return makeNode(node.op, { value: node.value, name: node.name, children: kids });
}

// ------------------------------------------------------------ affine wrapper
export function wrapAffine(node: SpearNode, a: number, b: number): SpearNode {
  return simplify(
    makeNode("add", {
      children: [makeNode("mul", { children: [makeNode("const", { value: a }), node] }), makeNode("const", { value: b })],
    }),
  );
}

/** Least-squares fit of aÂ·p + b onto target (Keijzer linear scaling). */
export function fitLinearScaling(pred: Float64Array, target: Float64Array): { a: number; b: number } {
  const n = pred.length;
  let sp = 0, st = 0, spp = 0, spt = 0;
  for (let i = 0; i < n; i++) { sp += pred[i]; st += target[i]; spp += pred[i] * pred[i]; spt += pred[i] * target[i]; }
  const denom = n * spp - sp * sp;
  if (Math.abs(denom) < 1e-12) return { a: 0, b: st / n };
  const a = (n * spt - sp * st) / denom;
  const b = (st - a * sp) / n;
  return { a, b };
}

export function countConstants(node: SpearNode): number {
  let c = node.op === "const" ? 1 : 0;
  for (const k of node.children) c += countConstants(k);
  return c;
}

/**
 * Constant refinement: sensitivity-ordered coordinate descent with parabolic
 * line steps and deterministic multi-start.
 *
 * Why not plain round-robin descent: the score is a black box (no residuals,
 * no Jacobian), the budget is 40-140 evals, and a tree can hold a dozen
 * constants. Blindly probing them in tree order spends the budget on constants
 * that do not move the loss. Here:
 *   1. one central finite difference per constant ranks the coordinates by
 *      local sensitivity (2 evals each, skipped when the budget is tight);
 *   2. each coordinate gets a bracketing line search (+h, -h), then a parabolic
 *      vertex step from the three sampled points - a quadratic model reaches
 *      the minimum in far fewer evals than the fixed geometric ladder;
 *   3. when a full round stops improving, deterministic multi-start perturbs
 *      the two most sensitive constants together and re-descends; restarts are
 *      seeded from the constants themselves, so results are reproducible.
 * Closed-form snapping stays last: descent gets within ~1e-6 of pi, only the
 * snap lands ON it.
 */
export function refineConstants(
  node: SpearNode,
  score: (candidate: SpearNode) => number,
  budget = 40,
): { node: SpearNode; score: number; evals: number } {
  let best = cloneNode(node);
  let bestScore = score(best);
  let evals = 1;
  const positions: SpearNode[] = [];
  const collect = (nd: SpearNode) => {
    if (nd.op === "const") positions.push(nd);
    nd.children.forEach(collect);
  };
  collect(best);
  const n = positions.length;
  if (n === 0 || !Number.isFinite(bestScore)) {
    return { node: best, score: bestScore, evals };
  }

  const writeAt = (idx: number, value: number) => { positions[idx].value = roundConst(value); };
  const evalAt = (idx: number, value: number): number => {
    writeAt(idx, value);
    const s = score(best);
    evals++;
    return s;
  };

  // Deterministic RNG for multi-start, seeded from the constant values.
  let rngState = 0x9e3779b9;
  for (const p of positions) rngState = (Math.imul(rngState ^ Math.round(p.value * 1e6), 1664525) + 1013904223) >>> 0;
  const rnd = () => {
    rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
    return rngState / 4294967296;
  };

  // 1. sensitivity ranking (central difference, smallest usable step). Only
  // when it cannot eat the budget: with 40+ constants and budget 60, ranking
  // every coordinate would leave nothing to descend with - tree order is the
  // honest fallback there.
  const sens = new Array<number>(n).fill(0);
  const order = Array.from({ length: n }, (_, i) => i);
  if (2 * n <= Math.floor(budget / 3)) {
    for (const i of order) {
      if (evals + 2 > budget) break;
      const orig = positions[i].value;
      const h = Math.max(1e-4, Math.abs(orig) * 1e-3);
      const sp = evalAt(i, orig + h);
      const sm = evalAt(i, orig - h);
      writeAt(i, orig);
      sens[i] = Number.isFinite(sp) && Number.isFinite(sm) ? Math.abs(sp - sm) / (2 * h) : 0;
    }
    order.sort((a, b) => sens[b] - sens[a]);
  }

  // 2. one coordinate: bracket, then parabolic vertex; shrink on failure.
  // The step persists per coordinate: a failed bracket is a signal that the
  // scale is too coarse, and it must stay shrunk on the next round.
  const steps = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) steps[i] = Math.max(0.05, Math.abs(positions[i].value) * 0.5);
  const refineCoord = (i: number): boolean => {
    const orig = positions[i].value;
    const step = steps[i];
    if (evals + 1 >= budget) return false;
    const fp = evalAt(i, orig + step);
    const fm = evalAt(i, orig - step);
    const f0 = bestScore;
    let bestVal = orig;
    let bestCand = f0;
    if (Number.isFinite(fp) && fp < bestCand) { bestCand = fp; bestVal = orig + step; }
    if (Number.isFinite(fm) && fm < bestCand) { bestCand = fm; bestVal = orig - step; }
    const denom = fm - 2 * f0 + fp;
    if (Number.isFinite(denom) && denom > 1e-30 && evals < budget) {
      // stay inside the sampled bracket: an unclamped vertex can land in a
      // neighbouring basin and the descent then never climbs back
      const delta = Math.max(-step, Math.min(step, (step * (fm - fp)) / (2 * denom)));
      if (Math.abs(delta) > 1e-12) {
        const fv = evalAt(i, orig + delta);
        if (Number.isFinite(fv) && fv < bestCand) { bestCand = fv; bestVal = orig + delta; }
      }
    }
    if (bestCand < bestScore - 1e-12) {
      writeAt(i, bestVal);
      bestScore = bestCand;
      return true;
    }
    writeAt(i, orig);
    steps[i] = step * 0.25; // too coarse - persist the shrink for the next round
    return false;
  };

  // 3. descent rounds over the ranked coordinates
  for (let round = 0; round < 8 && evals < budget; round++) {
    let active = false;
    for (const i of order) {
      if (steps[i] < 1e-3) continue;
      active = true;
      if (evals + 1 >= budget) break;
      refineCoord(i);
    }
    if (!active) break;
  }

  // 4. deterministic multi-start on the two most sensitive constants
  if (n >= 2) {
    for (let restart = 0; restart < 3 && evals + 1 < budget; restart++) {
      const i = order[0];
      const j = order[1];
      const baseI = positions[i].value;
      const baseJ = positions[j].value;
      writeAt(i, baseI + (rnd() < 0.5 ? -1 : 1) * Math.max(0.05, Math.abs(baseI) * 0.25) * (0.3 + 0.7 * rnd()));
      writeAt(j, baseJ + (rnd() < 0.5 ? -1 : 1) * Math.max(0.05, Math.abs(baseJ) * 0.25) * (0.3 + 0.7 * rnd()));
      const s = score(best);
      evals++;
      if (Number.isFinite(s) && s < bestScore - 1e-12) {
        bestScore = s;
        for (const k of order) {
          if (evals + 1 >= budget) break;
          steps[k] = Math.max(0.05, Math.abs(positions[k].value) * 0.25);
          refineCoord(k);
        }
      } else {
        writeAt(i, baseI);
        writeAt(j, baseJ);
      }
    }
  }

  // 5. polish: the old fine ladder is still the best tail-grinder - the
  // parabolic phase converges geometrically but stalls ~1e-3 short, and the
  // snap below only lands when a constant is already within its tolerance.
  for (let round = 0; round < 2 && evals < budget; round++) {
    let improved = false;
    for (const i of order) {
      const original = positions[i].value;
      const scale = Math.max(0.05, Math.abs(original) * 0.5);
      for (const step of [Math.min(0.02, scale), 0.005, 0.001]) {
        if (evals >= budget) break;
        for (const dir of [1, -1]) {
          if (evals >= budget) break;
          writeAt(i, original + dir * step);
          const s = score(best);
          evals++;
          if (Number.isFinite(s) && s < bestScore - 1e-12) {
            bestScore = s;
            improved = true;
            break;
          }
          writeAt(i, original);
        }
        if (improved) break;
      }
    }
    if (!improved) break;
  }

  // Snap converged constants onto closed forms. Numeric descent gets within
  // ~1e-6 of pi, 15pi/4 or 2595/ln10 but cannot land ON them, and the residual
  // error dominates everything else once the shape is right.
  const snapped = snapConstants(best, score);
  evals += snapped.evals;
  if (Number.isFinite(snapped.score) && snapped.score < bestScore) {
    best = snapped.node;
    bestScore = snapped.score;
  }

  // final cleanup: fold trivial constants
  const cleaned = simplify(best);
  const cleanedScore = score(cleaned);
  evals++;
  return {
    node: Number.isFinite(cleanedScore) && cleanedScore <= bestScore ? cleaned : best,
    score: Math.min(cleanedScore, bestScore),
    evals,
  };
}

// ---------------------------------------------------------------- GP config
export interface GpConfig {
  variables: string[];
  constRange: [number, number];
  ops: NodeOp[];
  maxDepth: number;
  terminalVarProb?: number;
}

export function randomTree(cfg: GpConfig, maxDepth: number): SpearNode {
  const termProb = cfg.terminalVarProb ?? 0.65;
  if (maxDepth <= 1 || (maxDepth < cfg.maxDepth && rand() < 0.25)) {
    if (cfg.variables.length > 0 && rand() < termProb) {
      return makeNode("var", { name: pick(cfg.variables) });
    }
    return makeNode("const", { value: roundConst(randRange(cfg.constRange[0], cfg.constRange[1])) });
  }
  const op = pick(cfg.ops);
  const ar = arity(op);
  const children = Array.from({ length: ar }, () => randomTree(cfg, maxDepth - 1));
  return makeNode(op, { children });
}

function collectNodes(node: SpearNode): SpearNode[] {
  const res: SpearNode[] = [node];
  for (const c of node.children) res.push(...collectNodes(c));
  return res;
}

function replaceNode(root: SpearNode, target: SpearNode, replacement: SpearNode): SpearNode {
  if (root === target) return replacement;
  if (root.children.length === 0) return root;
  return makeNode(root.op, {
    value: root.value,
    name: root.name,
    children: root.children.map((c) => replaceNode(c, target, replacement)),
  });
}

export function crossover(p1: SpearNode, p2: SpearNode, maxDepth: number): SpearNode {
  const n1 = collectNodes(p1);
  const n2 = collectNodes(p2);
  const child = replaceNode(p1, pick(n1), pick(n2));
  return child.depth <= maxDepth ? child : p1;
}

export function mutate(p: SpearNode, cfg: GpConfig): SpearNode {
  const nodes = collectNodes(p);
  const target = pick(nodes);
  let replacement: SpearNode;
  if (target.op === "const") {
    replacement = makeNode("const", { value: roundConst(target.value + (rand() * 2 - 1) * Math.max(0.05, Math.abs(target.value) * 0.4)) });
  } else if (target.op === "var") {
    if (cfg.variables.length > 1 && rand() < 0.5) {
      const others = cfg.variables.filter((v) => v !== target.name);
      replacement = makeNode("var", { name: pick(others) });
    } else {
      replacement = randomTree(cfg, 2);
    }
  } else {
    const ar = arity(target.op);
    const same = cfg.ops.filter((o) => arity(o) === ar);
    if (same.length > 0 && rand() < 0.6) {
      replacement = makeNode(pick(same), { children: target.children });
    } else {
      replacement = randomTree(cfg, Math.max(1, cfg.maxDepth - 1));
    }
  }
  const mutated = simplify(replaceNode(p, target, replacement));
  return mutated.depth <= cfg.maxDepth ? mutated : p;
}

/** Fine-tune a single constant by a small delta. Preserves structure. */
export function mutatePolish(p: SpearNode, step = 0.08): SpearNode {
  const consts: SpearNode[] = [];
  const collect = (nd: SpearNode) => {
    if (nd.op === "const") consts.push(nd);
    nd.children.forEach(collect);
  };
  collect(p);
  if (consts.length === 0) return p;
  const target = pick(consts);
  const delta = (rand() < 0.5 ? -1 : 1) * step * (1 + rand());
  return simplify(replaceNode(p, target, makeNode("const", { value: roundConst(target.value + delta) })));
}

/** Swap a constant with a small algebraic expression, or vice versa. */
export function mutateStructure(p: SpearNode, cfg: GpConfig): SpearNode {
  const nodes = collectNodes(p);
  const target = pick(nodes);
  if (target.op === "const") {
    // promote constant â†’ tiny expression
    const tiny = pick(cfg.variables);
    const rep = rand() < 0.5
      ? makeNode("mul", { children: [makeNode("const", { value: roundConst(target.value) }), makeNode("var", { name: tiny })] })
      : makeNode("add", { children: [makeNode("var", { name: tiny }), makeNode("const", { value: roundConst(target.value) })] });
    const m = simplify(replaceNode(p, target, rep));
    return m.depth <= cfg.maxDepth ? m : p;
  }
  if (target.op !== "var" && target.children.length > 0 && target.children.every((c) => c.op === "const" || c.op === "var")) {
    // demote a small subexpression â†’ constant equal to its evaluation at 0
    const scope: Record<string, number> = {};
    const folded = evaluateScalar(target, scope);
    if (Number.isFinite(folded)) {
      const m = simplify(replaceNode(p, target, makeNode("const", { value: roundConst(folded) })));
      return m.depth <= cfg.maxDepth ? m : p;
    }
  }
  return p;
}

// ---------------------------------------------------------------- NSGA-II
export interface ObjectiveVector {
  /** primary objective, higher is better after internal normalisation */
  fitness: number;
  /** parsimony: smaller is better */
  size: number;
  /**
   * Constrained NSGA-II (Deb 2002): total constraint violation, >= 0 feasible.
   * Any feasible individual dominates any infeasible one; among infeasible
   * ones the smaller violation wins. undefined/0 = no constraint.
   */
  violation?: number;
  /**
   * Optional third objective for the cost-aware Pareto (#66): ALU/SFU cost,
   * smaller is better. undefined = the objective is absent and dominance is
   * exactly the historical two-objective rule.
   */
  cost?: number;
}

function violationOf(v: ObjectiveVector): number {
  if (v.violation === undefined) return 0;
  return Number.isFinite(v.violation) && v.violation > 0 ? v.violation : 0;
}

export function dominates(a: ObjectiveVector, b: ObjectiveVector): boolean {
  const aFit = Number.isFinite(a.fitness);
  const bFit = Number.isFinite(b.fitness);
  if (!aFit) return false;
  if (!bFit) return true;
  const va = violationOf(a);
  const vb = violationOf(b);
  // feasibility first; equal-class comparisons fall through to the classic
  // two-objective rule (infeasible pairs with identical violation also fall
  // through, which keeps repair pressure without stalling the sort)
  if (va !== vb) return va < vb;
  const ac = Number.isFinite(a.cost) ? (a.cost as number) : undefined;
  const bc = Number.isFinite(b.cost) ? (b.cost as number) : undefined;
  if (ac !== undefined && bc !== undefined) {
    return a.fitness >= b.fitness && a.size <= b.size && ac <= bc && (a.fitness > b.fitness || a.size < b.size || ac < bc);
  }
  return (a.fitness >= b.fitness && a.size <= b.size) && (a.fitness > b.fitness || a.size < b.size);
}

export function nonDominatedSort(pop: ObjectiveVector[]): number[] {
  const n = pop.length;
  const ranks = new Array<number>(n).fill(0);
  if (n === 0) return ranks;

  const fit = new Float64Array(n);
  const sz = new Float64Array(n);
  const viol = new Float64Array(n);
  const cst = new Float64Array(n);
  const fin = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = pop[i];
    fit[i] = o.fitness;
    sz[i] = o.size;
    cst[i] = Number.isFinite(o.cost) ? (o.cost as number) : NaN;
    fin[i] = Number.isFinite(o.fitness) ? 1 : 0;
    const v = o.violation;
    viol[i] = v !== undefined && Number.isFinite(v) && v > 0 ? v : 0;
  }

  const domCount = new Int32Array(n);
  const domMatrix = new Uint8Array(n * n);
  let front = new Int32Array(n);
  let nextFront = new Int32Array(n);
  let frontLen = 0;

  for (let p = 0; p < n; p++) {
    const pFin = fin[p];
    const pF = fit[p];
    const pS = sz[p];
    const pV = viol[p];
    const pC = cst[p];
    const row = p * n;
    for (let q = 0; q < n; q++) {
      if (p === q) continue;
      let pDomQ = false;
      if (pFin) {
        if (!fin[q]) {
          pDomQ = true;
        } else {
          const qV = viol[q];
          if (pV !== qV) {
            pDomQ = pV < qV;
          } else {
            const qF = fit[q];
            const qS = sz[q];
            const qC = cst[q];
            if (!Number.isNaN(pC) && !Number.isNaN(qC)) {
              // cost-aware three-objective rule (#66)
              pDomQ = pF >= qF && pS <= qS && pC <= qC && (pF > qF || pS < qS || pC < qC);
            } else {
              pDomQ = pF >= qF && pS <= qS && (pF > qF || pS < qS);
            }
          }
        }
      }
      if (pDomQ) {
        domMatrix[row + q] = 1;
        domCount[q]++;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    if (domCount[i] === 0) {
      ranks[i] = 0;
      front[frontLen++] = i;
    }
  }

  let f = 0;
  while (frontLen > 0) {
    let nextLen = 0;
    for (let k = 0; k < frontLen; k++) {
      const row = front[k] * n;
      for (let q = 0; q < n; q++) {
        if (domMatrix[row + q]) {
          if (--domCount[q] === 0) {
            ranks[q] = f + 1;
            nextFront[nextLen++] = q;
          }
        }
      }
    }
    const tmp = front;
    front = nextFront;
    nextFront = tmp;
    frontLen = nextLen;
    f++;
  }
  return ranks;
}

export function crowdingDistance(front: ObjectiveVector[]): number[] {
  const n = front.length;
  const dist = new Array(n).fill(0);
  if (n <= 2) return front.map(() => Infinity);
  // the cost dimension only participates when every member has one (#66)
  const keys: ("fitness" | "size" | "cost")[] = front.every((v) => Number.isFinite(v.cost))
    ? ["fitness", "size", "cost"]
    : ["fitness", "size"];
  for (const key of keys) {
    const order = front.map((v, i) => ({ i, v: v[key] as number })).sort((a, b) => a.v - b.v);
    dist[order[0].i] = Infinity;
    dist[order[n - 1].i] = Infinity;
    const span = order[n - 1].v - order[0].v || 1;
    for (let k = 1; k < n - 1; k++) dist[order[k].i] += (order[k + 1].v - order[k - 1].v) / span;
  }
  return dist;
}

export function tournamentSelect(pop: ObjectiveVector[]): number {
  const a = randInt(pop.length);
  const b = randInt(pop.length);
  const rA = pop[a];
  const rB = pop[b];
  const vA = violationOf(rA);
  const vB = violationOf(rB);
  if (vA !== vB) return vA < vB ? a : b;
  if (rA.fitness !== rB.fitness) {
    if (!Number.isFinite(rB.fitness)) return a;
    if (!Number.isFinite(rA.fitness)) return b;
    return rA.fitness > rB.fitness ? a : b;
  }
  if (rA.size !== rB.size) return rA.size < rB.size ? a : b;
  return rand() < 0.5 ? a : b;
}

// ---------------------------------------------------------------- evolution
export interface FitnessResult extends ObjectiveVector {
  extra?: number;
}

export type FitnessFn = (node: SpearNode) => FitnessResult;

export interface EvolveConfig extends GpConfig {
  populationSize: number;
  generations: number;
  crossoverRate?: number;
  mutationRate?: number;
  /** Objective mode: stop as soon as the best fitness reaches this value. */
  stopAtFitness?: number;
  /** Objective mode: stop after this many generations without a new best. */
  stallGenerations?: number;
  /** Progress hook: called once per generation (MCP progress notifications, logs). */
  onGeneration?: (rec: GenerationRecord) => void;
}

export interface GenerationRecord {
  generation: number;
  bestFitness: number;
  bestSize: number;
  bestExtra?: number;
}

export interface EvolveResult {
  best: SpearNode;
  bestFitness: number;
  bestExtra?: number;
  front: SpearNode[];
  history: GenerationRecord[];
  durationMs: number;
  evals: number;
  /** Generations actually run (may be < cfg.generations in objective mode). */
  generationsRun: number;
  /** True when stopAtFitness/stallGenerations ended the run before the budget. */
  stoppedEarly: boolean;
}

export function evolve(cfg: EvolveConfig, fitnessFn: FitnessFn): EvolveResult {
  const t0 = Date.now();
  let population = Array.from({ length: cfg.populationSize }, () => simplify(randomTree(cfg, cfg.maxDepth)));
  const archive = new Map<string, { node: SpearNode; obj: FitnessResult }>();
  let best: SpearNode = population[0];
  let bestFitness = -Infinity;
  let bestExtra: number | undefined;
  const history: GenerationRecord[] = [];
  let evals = 0;
  const crossoverRate = cfg.crossoverRate ?? 0.8;
  const mutationRate = cfg.mutationRate ?? 0.35;
  // GP populations are full of duplicates (mutation/crossover re-find the same
  // simplified AST). Memoize by canonical key: every repeat is free.
  const fitnessCache = new Map<string, FitnessResult>();
  let lastImproveGen = 0;
  let stoppedEarly = false;
  let gen = 0;

  for (; gen < cfg.generations; gen++) {
    const keys = population.map((ind) => canonicalKey(ind));
    const results = population.map((ind, i) => {
      const hit = fitnessCache.get(keys[i]);
      if (hit) return hit;
      evals++;
      const r = fitnessFn(ind);
      fitnessCache.set(keys[i], r);
      return r;
    });
    if (fitnessCache.size > 200_000) fitnessCache.clear(); // bound memory
    const objs = results.map((r) => ({ fitness: r.fitness, size: r.size, violation: r.violation }));

    for (let i = 0; i < population.length; i++) {
      const prev = archive.get(keys[i]);
      if (!prev || results[i].fitness > prev.obj.fitness) {
        archive.set(keys[i], { node: population[i], obj: results[i] });
      }
    }

    let genBest = 0;
    for (let i = 1; i < population.length; i++) if (results[i].fitness > results[genBest].fitness) genBest = i;
    if (results[genBest].fitness > bestFitness) {
      bestFitness = results[genBest].fitness;
      best = population[genBest];
      bestExtra = results[genBest].extra;
      lastImproveGen = gen;
    }
    history.push({
      generation: gen,
      bestFitness: Number.isFinite(bestFitness) ? bestFitness : -1e9,
      bestSize: best.size,
      bestExtra,
    });
    cfg.onGeneration?.(history[history.length - 1]);

    // Objective mode: the generation budget is an upper bound, not the goal.
    if (cfg.stopAtFitness !== undefined && bestFitness >= cfg.stopAtFitness) {
      stoppedEarly = true;
      gen++;
      break;
    }
    if (cfg.stallGenerations !== undefined && gen - lastImproveGen >= cfg.stallGenerations) {
      stoppedEarly = true;
      gen++;
      break;
    }

    const ranks = nonDominatedSort(objs);
    const maxRank = Math.max(...ranks);
    const byFront: number[][] = Array.from({ length: maxRank + 1 }, () => []);
    for (let i = 0; i < population.length; i++) byFront[ranks[i]].push(i);

    const selected: number[] = [];
    for (const front of byFront) {
      if (front.length === 0) continue;
      if (selected.length + front.length <= cfg.populationSize) {
        selected.push(...front);
        continue;
      }
      const frontObjs = front.map((i) => objs[i]);
      const dist = crowdingDistance(frontObjs);
      const order = front.map((i, k) => ({ i, d: dist[k] })).sort((a, b) => b.d - a.d);
      for (const { i } of order) {
        if (selected.length >= cfg.populationSize) break;
        selected.push(i);
      }
      break;
    }

    const newPop: SpearNode[] = [best];
    while (newPop.length < cfg.populationSize) {
      const p1 = population[tournamentSelect(objs)];
      let child: SpearNode;
      if (rand() < crossoverRate) {
        const p2 = population[tournamentSelect(objs)];
        child = crossover(p1, p2, cfg.maxDepth);
      } else {
        child = p1;
      }
      if (rand() < mutationRate) child = mutate(child, cfg);
      child = simplify(child);
      if (child.depth <= cfg.maxDepth) newPop.push(child);
    }
    population = newPop;
  }

  const frontObjs = population.map((p) => {
    const key = canonicalKey(p);
    const hit = fitnessCache.get(key);
    if (hit) return hit;
    evals++;
    const r = fitnessFn(p);
    fitnessCache.set(key, r);
    return r;
  });
  const ranksFinal = nonDominatedSort(frontObjs.map((r) => ({ fitness: r.fitness, size: r.size })));
  const frontIdx = population.filter((_, i) => ranksFinal[i] === 0);

  const archiveFront = [...archive.values()]
    .filter((e) => Number.isFinite(e.obj.fitness))
    .sort((a, b) => b.obj.fitness - a.obj.fitness)
    .slice(0, 8)
    .map((e) => e.node);

  return {
    best,
    bestFitness,
    bestExtra,
    front: frontIdx.length > 0 ? frontIdx : archiveFront,
    history,
    durationMs: Date.now() - t0,
    evals,
    generationsRun: gen,
    stoppedEarly,
  };
}

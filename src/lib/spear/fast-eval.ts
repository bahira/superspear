// SPEAR zero-allocation flat RPN bytecode VM, hardware-calibrated throughput /
// critical-path / Roofline cost model, and opt-in gcc -O3 wall-clock reranker.
//
// Preserves exact numerical parity with `evaluateNode` in `engine.ts` (including
// protected-division rails ±1e-4 / ±1e4, exp ±50, log 1e-30, asin/acos ±1, sqrt(|x|), erf).

import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  canonicalKey,
  collectVarNames,
  roundConst,
  type NodeOp,
  type SpearNode,
} from "./engine.js";
import { erf } from "./math-utils.js";

// ---------------------------------------------------------------------------
// 1. Flat RPN bytecode VM with reusable buffer pool (zero GC per eval)
// ---------------------------------------------------------------------------

export const enum OpCode {
  Var = 0,
  Const = 1,
  Add = 2,
  Sub = 3,
  Mul = 4,
  Pdiv = 5,
  Relu = 6,
  Abs = 7,
  Neg = 8,
  Sq = 9,
  Sqrt = 10,
  Cube = 11,
  Max = 12,
  Min = 13,
  Exp = 14,
  Sin = 15,
  Cos = 16,
  Log = 17,
  Atan = 18,
  Asin = 19,
  Tanh = 20,
  Acos = 21,
  Erf = 22,
}

const OP_TO_CODE: Record<NodeOp, OpCode> = {
  var: OpCode.Var,
  const: OpCode.Const,
  add: OpCode.Add,
  sub: OpCode.Sub,
  mul: OpCode.Mul,
  pdiv: OpCode.Pdiv,
  relu: OpCode.Relu,
  abs: OpCode.Abs,
  neg: OpCode.Neg,
  sq: OpCode.Sq,
  sqrt: OpCode.Sqrt,
  cube: OpCode.Cube,
  max: OpCode.Max,
  min: OpCode.Min,
  exp: OpCode.Exp,
  sin: OpCode.Sin,
  cos: OpCode.Cos,
  log: OpCode.Log,
  atan: OpCode.Atan,
  asin: OpCode.Asin,
  tanh: OpCode.Tanh,
  acos: OpCode.Acos,
  erf: OpCode.Erf,
};

export interface CompiledProgram {
  ops: Uint8Array;
  slots: Int32Array;
  consts: Float64Array;
  varOrder: string[];
  maxStack: number;
  length: number;
  calls: number;
  jitAllowed: boolean;
  jitFn?: ((cols: Float64Array[], out: Float64Array, n: number) => void) | null;
}

export interface EvalScratch {
  rows: number;
  stack: Float64Array[];
  refs: Float64Array[];
  isConst: Uint8Array;
  constVals: Float64Array;
  out: Float64Array;
}

/** Allocate a reusable buffer pool shared across thousands of VM evaluations. */
export function createScratch(rows: number, initialDepth = 12): EvalScratch {
  const stack: Float64Array[] = [];
  for (let i = 0; i < initialDepth; i++) stack.push(new Float64Array(rows));
  return {
    rows,
    stack,
    refs: new Array<Float64Array>(initialDepth),
    isConst: new Uint8Array(initialDepth),
    constVals: new Float64Array(initialDepth),
    out: new Float64Array(rows),
  };
}

function ensureScratch(scratch: EvalScratch, depth: number): void {
  while (scratch.stack.length < depth) scratch.stack.push(new Float64Array(scratch.rows));
  if (scratch.isConst.length < depth) {
    scratch.isConst = new Uint8Array(depth);
    scratch.constVals = new Float64Array(depth);
  }
}

/** Compile a SpearNode AST into a flat postfix RPN bytecode program. */
export function compileProgram(
  node: SpearNode,
  varOrder?: string[],
  opts?: { jit?: boolean },
): CompiledProgram {
  const opsList: number[] = [];
  const slotsList: number[] = [];
  const constsList: number[] = [];
  const vars: string[] = varOrder ? [...varOrder] : [];
  const varIdx = new Map<string, number>();
  vars.forEach((v, i) => varIdx.set(v, i));

  let depth = 0;
  let maxStack = 1;
  const walk = (nd: SpearNode): void => {
    for (let i = 0; i < nd.children.length; i++) walk(nd.children[i]);
    const code = OP_TO_CODE[nd.op];
    opsList.push(code);
    if (code === OpCode.Var) {
      let slot = varIdx.get(nd.name);
      if (slot === undefined) {
        slot = vars.length;
        vars.push(nd.name);
        varIdx.set(nd.name, slot);
      }
      slotsList.push(slot);
      constsList.push(0);
      depth += 1;
    } else if (code === OpCode.Const) {
      slotsList.push(-1);
      constsList.push(nd.value);
      depth += 1;
    } else {
      slotsList.push(-1);
      constsList.push(0);
      if (nd.children.length === 2) depth -= 1;
    }
    if (depth > maxStack) maxStack = depth;
  };
  walk(node);

  return {
    ops: Uint8Array.from(opsList),
    slots: Int32Array.from(slotsList),
    consts: Float64Array.from(constsList),
    varOrder: vars,
    maxStack,
    length: opsList.length,
    calls: 0,
    jitAllowed: opts?.jit !== false,
    jitFn: undefined,
  };
}

/**
 * Compile validated flat RPN bytecode into a single fused V8 TurboFan loop
 * (zero intermediate arrays, zero string/name interpolation, CSP-safe fallback).
 */
function compileFusedJs(
  prog: CompiledProgram,
): ((cols: Float64Array[], out: Float64Array, n: number) => void) | null {
  try {
    const ops = prog.ops;
    const slots = prog.slots;
    const consts = prog.consts;
    const len = prog.length;
    const usedSlots = new Set<number>();
    const st: string[] = [];
    const stmts: string[] = [];
    let tmp = 0;
    const next = () => `t${tmp++}`;
    const numLit = (v: number): string =>
      Number.isFinite(v) ? (Object.is(v, -0) ? "-0" : String(v)) : "0";

    for (let pc = 0; pc < len; pc++) {
      const op = ops[pc];
      switch (op) {
        case OpCode.Var: {
          const s = slots[pc];
          usedSlots.add(s);
          st.push(`c${s}[i]`);
          break;
        }
        case OpCode.Const: {
          st.push(numLit(consts[pc]));
          break;
        }
        case OpCode.Add: {
          const b = st.pop()!;
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} + ${b});`);
          st.push(t);
          break;
        }
        case OpCode.Sub: {
          const b = st.pop()!;
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} - ${b});`);
          st.push(t);
          break;
        }
        case OpCode.Mul: {
          const b = st.pop()!;
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} * ${b});`);
          st.push(t);
          break;
        }
        case OpCode.Pdiv: {
          const b = st.pop()!;
          const a = st.pop()!;
          const id = tmp++;
          stmts.push(
            `const d${id} = (${b} > -1e-4 && ${b} < 1e-4) ? (${b} >= 0 ? 1e-4 : -1e-4) : ${b};`,
            `const q${id} = ${a} / d${id};`,
            `const t${id} = q${id} > 1e4 ? 1e4 : (q${id} < -1e4 ? -1e4 : q${id});`,
          );
          st.push(`t${id}`);
          break;
        }
        case OpCode.Max: {
          const b = st.pop()!;
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} > ${b} ? ${a} : ${b});`);
          st.push(t);
          break;
        }
        case OpCode.Min: {
          const b = st.pop()!;
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} < ${b} ? ${a} : ${b});`);
          st.push(t);
          break;
        }
        case OpCode.Relu: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} > 0 ? ${a} : 0);`);
          st.push(t);
          break;
        }
        case OpCode.Abs: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} < 0 ? -(${a}) : ${a});`);
          st.push(t);
          break;
        }
        case OpCode.Neg: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (-(${a}));`);
          st.push(t);
          break;
        }
        case OpCode.Sq: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} * ${a});`);
          st.push(t);
          break;
        }
        case OpCode.Cube: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = (${a} * ${a} * ${a});`);
          st.push(t);
          break;
        }
        case OpCode.Sqrt: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = sqrt(${a} < 0 ? -(${a}) : ${a});`);
          st.push(t);
          break;
        }
        case OpCode.Exp: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = exp(${a} < -50 ? -50 : (${a} > 50 ? 50 : ${a}));`);
          st.push(t);
          break;
        }
        case OpCode.Log: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = log(${a} > 1e-30 ? ${a} : 1e-30);`);
          st.push(t);
          break;
        }
        case OpCode.Sin: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = sin(${a});`);
          st.push(t);
          break;
        }
        case OpCode.Cos: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = cos(${a});`);
          st.push(t);
          break;
        }
        case OpCode.Atan: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = atan(${a});`);
          st.push(t);
          break;
        }
        case OpCode.Asin: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = asin(${a} < -1 ? -1 : (${a} > 1 ? 1 : ${a}));`);
          st.push(t);
          break;
        }
        case OpCode.Tanh: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = tanh(${a});`);
          st.push(t);
          break;
        }
        case OpCode.Acos: {
          const a = st.pop()!;
          const t = next();
          stmts.push(`const ${t} = acos(${a} < -1 ? -1 : (${a} > 1 ? 1 : ${a}));`);
          st.push(t);
          break;
        }
        case OpCode.Erf: {
          const a = st.pop()!;
          const id = tmp++;
          stmts.push(
            `const x${id} = ${a};`,
            `const s${id} = x${id} < 0 ? -1 : 1;`,
            `const ax${id} = x${id} < 0 ? -x${id} : x${id};`,
            `const u${id} = 1 / (1 + 0.3275911 * ax${id});`,
            `const y${id} = 1 - ((((1.061405429 * u${id} - 1.453152027) * u${id} + 1.421413741) * u${id} - 0.284496736) * u${id} + 0.254829592) * u${id} * exp(-ax${id} * ax${id});`,
            `const t${id} = s${id} * y${id};`,
          );
          st.push(`t${id}`);
          break;
        }
        default:
          return null;
      }
    }
    if (st.length !== 1) return null;

    const header: string[] = [
      "const sqrt = Math.sqrt, exp = Math.exp, sin = Math.sin, cos = Math.cos, log = Math.log, atan = Math.atan, asin = Math.asin, tanh = Math.tanh, acos = Math.acos;",
    ];
    for (const s of usedSlots) header.push(`const c${s} = cols[${s}];`);
    const body = `${header.join("\n")}\nfor (let i = 0; i < n; i++) {\n  ${stmts.join("\n  ")}\n  out[i] = ${st[0]};\n}`;
    return new Function("cols", "out", "n", body) as (
      cols: Float64Array[],
      out: Float64Array,
      n: number,
    ) => void;
  } catch {
    return null;
  }
}

/**
 * Evaluate a compiled RPN program into `out` using pooled `scratch` buffers
 * (zero heap allocations, zero-copy input/const operands, inlined erf, and
 * lazy fused-loop JIT on call >= 2 with CSP-safe fallback).
 * Bit-identical to `evaluateNode`.
 */
export function evalCompiledInto(
  prog: CompiledProgram,
  cols: Float64Array[],
  out: Float64Array,
  scratch: EvalScratch,
): void {
  prog.calls++;
  if (prog.calls >= 2 && prog.jitAllowed) {
    if (prog.jitFn === undefined) prog.jitFn = compileFusedJs(prog);
    if (prog.jitFn !== null) {
      prog.jitFn(cols, out, out.length);
      return;
    }
  }
  const n = out.length;
  const ops = prog.ops;
  const slots = prog.slots;
  const consts = prog.consts;
  const len = prog.length;

  ensureScratch(scratch, prog.maxStack + 1);
  const st = scratch.stack;
  const refs = scratch.refs;
  const isConst = scratch.isConst;
  const constVals = scratch.constVals;
  let sp = 0;

  if (len === 1) {
    const op0 = ops[0];
    if (op0 === OpCode.Var) {
      out.set(cols[slots[0]]);
      return;
    }
    if (op0 === OpCode.Const) {
      out.fill(consts[0]);
      return;
    }
  }

  for (let pc = 0; pc < len; pc++) {
    const op = ops[pc];
    const isLast = pc === len - 1;
    switch (op) {
      case OpCode.Var: {
        // Zero-copy push: reference input column directly (never mutated).
        const col = cols[slots[pc]];
        if (isLast) {
          out.set(col);
        } else {
          refs[sp] = col;
          isConst[sp] = 0;
        }
        sp++;
        break;
      }
      case OpCode.Const: {
        const val = consts[pc];
        if (isLast) {
          out.fill(val);
        } else {
          isConst[sp] = 1;
          constVals[sp] = val;
        }
        sp++;
        break;
      }
      case OpCode.Add: {
        const ri = --sp;
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const lC = isConst[li];
        const rC = isConst[ri];
        if (lC && rC) {
          const v = constVals[li] + constVals[ri];
          if (isLast) dst.fill(v);
          else constVals[li] = v;
        } else if (rC) {
          const a = refs[li];
          const k = constVals[ri];
          for (let i = 0; i < n; i++) dst[i] = a[i] + k;
          refs[li] = dst;
          isConst[li] = 0;
        } else if (lC) {
          const k = constVals[li];
          const b = refs[ri];
          for (let i = 0; i < n; i++) dst[i] = k + b[i];
          refs[li] = dst;
          isConst[li] = 0;
        } else {
          const a = refs[li];
          const b = refs[ri];
          for (let i = 0; i < n; i++) dst[i] = a[i] + b[i];
          refs[li] = dst;
          isConst[li] = 0;
        }
        break;
      }
      case OpCode.Sub: {
        const ri = --sp;
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const lC = isConst[li];
        const rC = isConst[ri];
        if (lC && rC) {
          const v = constVals[li] - constVals[ri];
          if (isLast) dst.fill(v);
          else constVals[li] = v;
        } else if (rC) {
          const a = refs[li];
          const k = constVals[ri];
          for (let i = 0; i < n; i++) dst[i] = a[i] - k;
          refs[li] = dst;
          isConst[li] = 0;
        } else if (lC) {
          const k = constVals[li];
          const b = refs[ri];
          for (let i = 0; i < n; i++) dst[i] = k - b[i];
          refs[li] = dst;
          isConst[li] = 0;
        } else {
          const a = refs[li];
          const b = refs[ri];
          for (let i = 0; i < n; i++) dst[i] = a[i] - b[i];
          refs[li] = dst;
          isConst[li] = 0;
        }
        break;
      }
      case OpCode.Mul: {
        const ri = --sp;
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const lC = isConst[li];
        const rC = isConst[ri];
        if (lC && rC) {
          const v = constVals[li] * constVals[ri];
          if (isLast) dst.fill(v);
          else constVals[li] = v;
        } else if (rC) {
          const a = refs[li];
          const k = constVals[ri];
          for (let i = 0; i < n; i++) dst[i] = a[i] * k;
          refs[li] = dst;
          isConst[li] = 0;
        } else if (lC) {
          const k = constVals[li];
          const b = refs[ri];
          for (let i = 0; i < n; i++) dst[i] = k * b[i];
          refs[li] = dst;
          isConst[li] = 0;
        } else {
          const a = refs[li];
          const b = refs[ri];
          for (let i = 0; i < n; i++) dst[i] = a[i] * b[i];
          refs[li] = dst;
          isConst[li] = 0;
        }
        break;
      }
      case OpCode.Pdiv: {
        const ri = --sp;
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const lC = isConst[li];
        const rC = isConst[ri];
        const a = lC ? null : refs[li];
        const ak = lC ? constVals[li] : 0;
        const b = rC ? null : refs[ri];
        const bk = rC ? constVals[ri] : 0;
        for (let i = 0; i < n; i++) {
          let d = rC ? bk : b![i];
          if (d > -1e-4 && d < 1e-4) d = d >= 0 ? 1e-4 : -1e-4;
          let r = (lC ? ak : a![i]) / d;
          if (r > 1e4) r = 1e4;
          else if (r < -1e4) r = -1e4;
          dst[i] = r;
        }
        refs[li] = dst;
        isConst[li] = 0;
        break;
      }
      case OpCode.Max: {
        const ri = --sp;
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const lC = isConst[li];
        const rC = isConst[ri];
        const a = lC ? null : refs[li];
        const ak = lC ? constVals[li] : 0;
        const b = rC ? null : refs[ri];
        const bk = rC ? constVals[ri] : 0;
        for (let i = 0; i < n; i++) {
          const av = lC ? ak : a![i];
          const bv = rC ? bk : b![i];
          dst[i] = av > bv ? av : bv;
        }
        refs[li] = dst;
        isConst[li] = 0;
        break;
      }
      case OpCode.Min: {
        const ri = --sp;
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const lC = isConst[li];
        const rC = isConst[ri];
        const a = lC ? null : refs[li];
        const ak = lC ? constVals[li] : 0;
        const b = rC ? null : refs[ri];
        const bk = rC ? constVals[ri] : 0;
        for (let i = 0; i < n; i++) {
          const av = lC ? ak : a![i];
          const bv = rC ? bk : b![i];
          dst[i] = av < bv ? av : bv;
        }
        refs[li] = dst;
        isConst[li] = 0;
        break;
      }
      default: {
        const li = sp - 1;
        const dst = isLast ? out : st[li];
        const a = isConst[li] ? null : refs[li];
        if (isConst[li]) {
          // Fold unary const directly into scalar register.
          const av = constVals[li];
          let v = 0;
          switch (op) {
            case OpCode.Relu: v = av > 0 ? av : 0; break;
            case OpCode.Abs: v = av < 0 ? -av : av; break;
            case OpCode.Neg: v = -av; break;
            case OpCode.Sq: v = av * av; break;
            case OpCode.Cube: v = av * av * av; break;
            case OpCode.Sqrt: v = Math.sqrt(av < 0 ? -av : av); break;
            case OpCode.Exp: v = Math.exp(av < -50 ? -50 : av > 50 ? 50 : av); break;
            case OpCode.Sin: v = Math.sin(av); break;
            case OpCode.Cos: v = Math.cos(av); break;
            case OpCode.Log: v = Math.log(av > 1e-30 ? av : 1e-30); break;
            case OpCode.Atan: v = Math.atan(av); break;
            case OpCode.Asin: v = Math.asin(av < -1 ? -1 : av > 1 ? 1 : av); break;
            case OpCode.Tanh: v = Math.tanh(av); break;
            case OpCode.Acos: v = Math.acos(av < -1 ? -1 : av > 1 ? 1 : av); break;
            case OpCode.Erf: v = erf(av); break;
            default: throw new Error(`evalCompiledInto: unsupported opcode ${op}`);
          }
          if (isLast) dst.fill(v);
          else constVals[li] = v;
          break;
        }
        const src = a!;
        switch (op) {
          case OpCode.Relu:
            for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av > 0 ? av : 0; }
            break;
          case OpCode.Abs:
            for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av < 0 ? -av : av; }
            break;
          case OpCode.Neg:
            for (let i = 0; i < n; i++) dst[i] = -src[i];
            break;
          case OpCode.Sq:
            for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av * av; }
            break;
          case OpCode.Cube:
            for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av * av * av; }
            break;
          case OpCode.Sqrt:
            for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = Math.sqrt(av < 0 ? -av : av); }
            break;
          case OpCode.Exp:
            for (let i = 0; i < n; i++) { let av = src[i]; if (av < -50) av = -50; else if (av > 50) av = 50; dst[i] = Math.exp(av); }
            break;
          case OpCode.Sin:
            for (let i = 0; i < n; i++) dst[i] = Math.sin(src[i]);
            break;
          case OpCode.Cos:
            for (let i = 0; i < n; i++) dst[i] = Math.cos(src[i]);
            break;
          case OpCode.Log:
            for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = Math.log(av > 1e-30 ? av : 1e-30); }
            break;
          case OpCode.Atan:
            for (let i = 0; i < n; i++) dst[i] = Math.atan(src[i]);
            break;
          case OpCode.Asin:
            for (let i = 0; i < n; i++) { let av = src[i]; if (av < -1) av = -1; else if (av > 1) av = 1; dst[i] = Math.asin(av); }
            break;
          case OpCode.Tanh:
            for (let i = 0; i < n; i++) dst[i] = Math.tanh(src[i]);
            break;
          case OpCode.Acos:
            for (let i = 0; i < n; i++) { let av = src[i]; if (av < -1) av = -1; else if (av > 1) av = 1; dst[i] = Math.acos(av); }
            break;
          case OpCode.Erf:
            for (let i = 0; i < n; i++) {
              const x = src[i];
              const sign = x < 0 ? -1 : 1;
              const ax = x < 0 ? -x : x;
              const t = 1 / (1 + 0.3275911 * ax);
              const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
              dst[i] = sign * y;
            }
            break;
          default:
            throw new Error(`evalCompiledInto: unsupported opcode ${op}`);
        }
        refs[li] = dst;
        isConst[li] = 0;
        break;
      }
    }
  }
}

let sharedSingleShotScratch: EvalScratch | null = null;

function evalSubInto(
  nd: SpearNode,
  vars: Record<string, Float64Array>,
  dst: Float64Array,
  n: number,
  scratch: EvalScratch,
  depth: number,
): Float64Array {
  const op = nd.op;
  if (op === "var") {
    const col = vars[nd.name];
    if (!col) throw new Error(`Unknown variable "${nd.name}"`);
    return col;
  }
  if (op === "const") {
    dst.fill(nd.value);
    return dst;
  }
  const st = scratch.stack;
  if (st.length < depth + 2) ensureScratch(scratch, depth + 2);
  const ch = nd.children;
  if (ch.length === 2) {
    const l = ch[0];
    const r = ch[1];
    if (l.op === "const" && r.op === "const") {
      const av = l.value;
      const bv = r.value;
      let v = 0;
      switch (op) {
        case "add": v = av + bv; break;
        case "sub": v = av - bv; break;
        case "mul": v = av * bv; break;
        case "pdiv": {
          const d = bv > -1e-4 && bv < 1e-4 ? (bv >= 0 ? 1e-4 : -1e-4) : bv;
          const q = av / d;
          v = q > 1e4 ? 1e4 : q < -1e4 ? -1e4 : q;
          break;
        }
        case "max": v = av > bv ? av : bv; break;
        case "min": v = av < bv ? av : bv; break;
        default: throw new Error(`evalTreeInto: unsupported binary op ${op}`);
      }
      dst.fill(v);
      return dst;
    }
    if (r.op === "const") {
      const a = l.op === "var" ? vars[l.name] : evalSubInto(l, vars, st[depth], n, scratch, depth + 1);
      if (!a) throw new Error(`Unknown variable "${l.name}"`);
      const k = r.value;
      switch (op) {
        case "add": for (let i = 0; i < n; i++) dst[i] = a[i] + k; return dst;
        case "sub": for (let i = 0; i < n; i++) dst[i] = a[i] - k; return dst;
        case "mul": for (let i = 0; i < n; i++) dst[i] = a[i] * k; return dst;
        case "pdiv": {
          const d = k > -1e-4 && k < 1e-4 ? (k >= 0 ? 1e-4 : -1e-4) : k;
          for (let i = 0; i < n; i++) {
            let q = a[i] / d;
            if (q > 1e4) q = 1e4;
            else if (q < -1e4) q = -1e4;
            dst[i] = q;
          }
          return dst;
        }
        case "max": for (let i = 0; i < n; i++) { const av = a[i]; dst[i] = av > k ? av : k; } return dst;
        case "min": for (let i = 0; i < n; i++) { const av = a[i]; dst[i] = av < k ? av : k; } return dst;
        default: throw new Error(`evalTreeInto: unsupported binary op ${op}`);
      }
    }
    if (l.op === "const") {
      const b = r.op === "var" ? vars[r.name] : evalSubInto(r, vars, st[depth], n, scratch, depth + 1);
      if (!b) throw new Error(`Unknown variable "${r.name}"`);
      const k = l.value;
      switch (op) {
        case "add": for (let i = 0; i < n; i++) dst[i] = k + b[i]; return dst;
        case "sub": for (let i = 0; i < n; i++) dst[i] = k - b[i]; return dst;
        case "mul": for (let i = 0; i < n; i++) dst[i] = k * b[i]; return dst;
        case "pdiv":
          for (let i = 0; i < n; i++) {
            let d = b[i];
            if (d > -1e-4 && d < 1e-4) d = d >= 0 ? 1e-4 : -1e-4;
            let q = k / d;
            if (q > 1e4) q = 1e4;
            else if (q < -1e4) q = -1e4;
            dst[i] = q;
          }
          return dst;
        case "max": for (let i = 0; i < n; i++) { const bv = b[i]; dst[i] = k > bv ? k : bv; } return dst;
        case "min": for (let i = 0; i < n; i++) { const bv = b[i]; dst[i] = k < bv ? k : bv; } return dst;
        default: throw new Error(`evalTreeInto: unsupported binary op ${op}`);
      }
    }
    const a = evalSubInto(l, vars, st[depth], n, scratch, depth + 1);
    const b = evalSubInto(r, vars, st[depth + 1], n, scratch, depth + 2);
    switch (op) {
      case "add": for (let i = 0; i < n; i++) dst[i] = a[i] + b[i]; return dst;
      case "sub": for (let i = 0; i < n; i++) dst[i] = a[i] - b[i]; return dst;
      case "mul": for (let i = 0; i < n; i++) dst[i] = a[i] * b[i]; return dst;
      case "pdiv":
        for (let i = 0; i < n; i++) {
          let d = b[i];
          if (d > -1e-4 && d < 1e-4) d = d >= 0 ? 1e-4 : -1e-4;
          let q = a[i] / d;
          if (q > 1e4) q = 1e4;
          else if (q < -1e4) q = -1e4;
          dst[i] = q;
        }
        return dst;
      case "max": for (let i = 0; i < n; i++) { const av = a[i], bv = b[i]; dst[i] = av > bv ? av : bv; } return dst;
      case "min": for (let i = 0; i < n; i++) { const av = a[i], bv = b[i]; dst[i] = av < bv ? av : bv; } return dst;
      default: throw new Error(`evalTreeInto: unsupported binary op ${op}`);
    }
  }
  const c0 = ch[0];
  if (c0.op === "const") {
    const av = c0.value;
    let v = 0;
    switch (op) {
      case "relu": v = av > 0 ? av : 0; break;
      case "abs": v = av < 0 ? -av : av; break;
      case "neg": v = -av; break;
      case "sq": v = av * av; break;
      case "cube": v = av * av * av; break;
      case "sqrt": v = Math.sqrt(av < 0 ? -av : av); break;
      case "exp": v = Math.exp(av < -50 ? -50 : av > 50 ? 50 : av); break;
      case "sin": v = Math.sin(av); break;
      case "cos": v = Math.cos(av); break;
      case "log": v = Math.log(av > 1e-30 ? av : 1e-30); break;
      case "atan": v = Math.atan(av); break;
      case "asin": v = Math.asin(av < -1 ? -1 : av > 1 ? 1 : av); break;
      case "tanh": v = Math.tanh(av); break;
      case "acos": v = Math.acos(av < -1 ? -1 : av > 1 ? 1 : av); break;
      case "erf": v = erf(av); break;
      default: throw new Error(`evalTreeInto: unsupported unary op ${op}`);
    }
    dst.fill(v);
    return dst;
  }
  const src = evalSubInto(c0, vars, dst, n, scratch, depth);
  switch (op) {
    case "relu": for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av > 0 ? av : 0; } return dst;
    case "abs": for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av < 0 ? -av : av; } return dst;
    case "neg": for (let i = 0; i < n; i++) dst[i] = -src[i]; return dst;
    case "sq": for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av * av; } return dst;
    case "cube": for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = av * av * av; } return dst;
    case "sqrt": for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = Math.sqrt(av < 0 ? -av : av); } return dst;
    case "exp": for (let i = 0; i < n; i++) { let av = src[i]; if (av < -50) av = -50; else if (av > 50) av = 50; dst[i] = Math.exp(av); } return dst;
    case "sin": for (let i = 0; i < n; i++) dst[i] = Math.sin(src[i]); return dst;
    case "cos": for (let i = 0; i < n; i++) dst[i] = Math.cos(src[i]); return dst;
    case "log": for (let i = 0; i < n; i++) { const av = src[i]; dst[i] = Math.log(av > 1e-30 ? av : 1e-30); } return dst;
    case "atan": for (let i = 0; i < n; i++) dst[i] = Math.atan(src[i]); return dst;
    case "asin": for (let i = 0; i < n; i++) { let av = src[i]; if (av < -1) av = -1; else if (av > 1) av = 1; dst[i] = Math.asin(av); } return dst;
    case "tanh": for (let i = 0; i < n; i++) dst[i] = Math.tanh(src[i]); return dst;
    case "acos": for (let i = 0; i < n; i++) { let av = src[i]; if (av < -1) av = -1; else if (av > 1) av = 1; dst[i] = Math.acos(av); } return dst;
    case "erf":
      for (let i = 0; i < n; i++) {
        const x = src[i];
        const sign = x < 0 ? -1 : 1;
        const ax = x < 0 ? -x : x;
        const t = 1 / (1 + 0.3275911 * ax);
        const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
        dst[i] = sign * y;
      }
      return dst;
    default:
      throw new Error(`evalTreeInto: unsupported unary op ${op}`);
  }
}

/**
 * Evaluate a SpearNode AST directly into `out` using pooled `scratch` buffers
 * without compiling bytecode or allocating a `Map` / intermediate arrays.
 * Bit-identical to `evaluateNode`.
 */
export function evalTreeInto(
  node: SpearNode,
  vars: Record<string, Float64Array>,
  out: Float64Array,
  n: number,
  scratch: EvalScratch,
): void {
  const res = evalSubInto(node, vars, out, n, scratch, 0);
  if (res !== out) out.set(res.subarray(0, n));
}

/**
 * Drop-in fast single-shot replacement for `evaluateNode` backed by `evalTreeInto`.
 * Passing `scratch` achieves zero heap allocations per call (returns `scratch.out`).
 * Omitting `scratch` reuses an internal scratch pool for intermediates and returns a fresh `Float64Array`.
 */
export function evalNodeFast(
  node: SpearNode,
  vars: Record<string, Float64Array>,
  n: number,
  scratch?: EvalScratch,
): Float64Array {
  if (scratch && scratch.rows === n) {
    evalTreeInto(node, vars, scratch.out, n, scratch);
    return scratch.out;
  }
  if (!sharedSingleShotScratch || sharedSingleShotScratch.rows !== n) {
    sharedSingleShotScratch = createScratch(n);
  }
  const out = new Float64Array(n);
  evalTreeInto(node, vars, out, n, sharedSingleShotScratch);
  return out;
}

/** Reuse a precompiled node inside tight GP loops with zero allocation. */
export function evalCompiled(
  prog: CompiledProgram,
  cols: Float64Array[],
  scratch: EvalScratch,
): Float64Array {
  evalCompiledInto(prog, cols, scratch.out, scratch);
  return scratch.out;
}

// ---------------------------------------------------------------------------
// 2. Throughput + Critical-Path + Roofline hardware cost model
// ---------------------------------------------------------------------------

export interface HardwareCostOptions {
  profile?: "cpu" | "gpu";
  safePdivKeys?: Set<string>;
  bytesPerVar?: number;
  bytesPerOut?: number;
  bandwidthGBs?: number;
}

export interface HardwareCostReport {
  throughputCost: number;
  criticalDepth: number;
  safeDivs: number;
  guardedDivs: number;
  bytesTotal: number;
  estNsPerElem: number;
  combinedScore: number;
}

/**
 * Hardware-calibrated cost model combining reciprocal throughput, critical-path
 * latency depth, Roofline memory bytes, and proven `pdiv` rail elision.
 */
export function estimateHardwareCost(
  node: SpearNode,
  opts: HardwareCostOptions = {},
): HardwareCostReport {
  const isGpu = opts.profile === "gpu";
  const safePdiv = opts.safePdivKeys;
  const bytesPerVar = opts.bytesPerVar ?? 4;
  const bytesPerOut = opts.bytesPerOut ?? 4;
  const bandwidthGBs = opts.bandwidthGBs ?? (isGpu ? 1500 : 50);
  const transT = isGpu ? 1.5 : 18.0;
  const transL = isGpu ? 16 : 25;

  let throughput = 0;
  let safeDivs = 0;
  let guardedDivs = 0;

  const walk = (nd: SpearNode): number => {
    if (nd.op === "var" || nd.op === "const") return 0;
    let maxChildLat = 0;
    for (let i = 0; i < nd.children.length; i++) {
      const cl = walk(nd.children[i]);
      if (cl > maxChildLat) maxChildLat = cl;
    }
    let opT = 0.5;
    let opL = 3;
    switch (nd.op) {
      case "add":
      case "sub":
      case "mul":
      case "neg":
      case "abs":
      case "min":
      case "max":
      case "relu":
      case "sq":
        opT = 0.5;
        opL = 3;
        break;
      case "cube":
        opT = 1.0;
        opL = 6;
        break;
      case "sqrt":
        opT = isGpu ? 1.5 : 3.0;
        opL = 12;
        break;
      case "pdiv": {
        const isSafe = safePdiv !== undefined && safePdiv.has(canonicalKey(nd));
        if (isSafe) {
          safeDivs++;
          opT = isGpu ? 1.5 : 3.0;
          opL = 11;
        } else {
          guardedDivs++;
          opT = isGpu ? 4.0 : 12.0;
          opL = isGpu ? 14 : 24;
        }
        break;
      }
      default:
        opT = transT;
        opL = transL;
        break;
    }
    throughput += opT;
    return maxChildLat + opL;
  };

  const criticalDepth = walk(node);
  const varsUsed = [...new Set(collectVarNames(node))];
  const bytesTotal = varsUsed.length * bytesPerVar + bytesPerOut;
  const memNs = bytesTotal / Math.max(1e-9, bandwidthGBs);
  const computeNs = throughput / (isGpu ? 2000 : 80);
  const estNsPerElem = Math.max(memNs, computeNs);
  const combinedScore = throughput + 0.25 * criticalDepth + memNs * 4;

  return {
    throughputCost: throughput,
    criticalDepth,
    safeDivs,
    guardedDivs,
    bytesTotal,
    estNsPerElem,
    combinedScore,
  };
}

// ---------------------------------------------------------------------------
// 3. Opt-in wall-clock Pareto reranker via `gcc -std=c99 -O3 -march=native`
// ---------------------------------------------------------------------------

export interface WallClockRankEntry {
  node: SpearNode;
  nsPerElem: number;
  workingSetBytes: number;
  source: "measured_c99" | "model_fallback";
}

function emitQuickCExpr(
  node: SpearNode,
  safePdiv?: Set<string>,
  safeSqrt?: Set<string>,
): string {
  const f = (v: number): string => {
    const r = Number.isFinite(v) ? roundConst(v) : 0;
    const s = Object.is(r, -0) ? "0" : r.toString();
    const lit = /^-?\d+$/.test(s) ? `${s}.0f` : `${s}f`;
    return lit.startsWith("-") ? `(${lit})` : lit;
  };
  const walk = (nd: SpearNode): string => {
    switch (nd.op) {
      case "var": return `in_${nd.name}[i]`;
      case "const": return f(nd.value);
      case "add": return `(${walk(nd.children[0])} + ${walk(nd.children[1])})`;
      case "sub": return `(${walk(nd.children[0])} - ${walk(nd.children[1])})`;
      case "mul": return `(${walk(nd.children[0])} * ${walk(nd.children[1])})`;
      case "pdiv": {
        const a = walk(nd.children[0]);
        const b = walk(nd.children[1]);
        if (safePdiv && safePdiv.has(canonicalKey(nd))) return `(${a} / ${b})`;
        return `fminf(fmaxf((${a} / copysignf(fmaxf(fabsf(${b}), 1.0e-4f), ${b})), -1.0e4f), 1.0e4f)`;
      }
      case "relu": return `fmaxf(0.0f, ${walk(nd.children[0])})`;
      case "abs": return `fabsf(${walk(nd.children[0])})`;
      case "neg": return `(-${walk(nd.children[0])})`;
      case "sq": { const a = walk(nd.children[0]); return `(${a} * ${a})`; }
      case "cube": { const a = walk(nd.children[0]); return `((${a} * ${a}) * ${a})`; }
      case "sqrt": {
        const inner = walk(nd.children[0]);
        if (safeSqrt && safeSqrt.has(canonicalKey(nd))) return `sqrtf(${inner})`;
        return `sqrtf(fabsf(${inner}))`;
      }
      case "max": return `fmaxf(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      case "min": return `fminf(${walk(nd.children[0])}, ${walk(nd.children[1])})`;
      case "exp": return `expf(fmaxf(-50.0f, fminf(50.0f, ${walk(nd.children[0])})))`;
      case "sin": return `sinf(${walk(nd.children[0])})`;
      case "cos": return `cosf(${walk(nd.children[0])})`;
      case "atan": return `atanf(${walk(nd.children[0])})`;
      case "asin": return `asinf(fmaxf(-1.0f, fminf(1.0f, ${walk(nd.children[0])})))`;
      case "acos": return `acosf(fmaxf(-1.0f, fminf(1.0f, ${walk(nd.children[0])})))`;
      case "tanh": return `tanhf(${walk(nd.children[0])})`;
      case "erf": return `erff(${walk(nd.children[0])})`;
      case "log": return `logf(fmaxf(1.0e-30f, ${walk(nd.children[0])}))`;
      default: return "0.0f";
    }
  };
  return walk(node);
}

/**
 * Compile and time top-K Pareto candidates with `gcc -std=c99 -O3 -march=native`
 * on N elements (default 262144), returning them sorted fastest-first (graceful model fallback if gcc absent).
 */
export function rankByWallClockC99(
  candidates: SpearNode[],
  vars: string[],
  domains: Record<string, [number, number]>,
  opts: { n?: number; reps?: number; safePdivKeys?: Set<string>; safeSqrtKeys?: Set<string> } = {},
): WallClockRankEntry[] {
  const k = Math.min(8, candidates.length);
  if (k === 0) return [];
  const slice = candidates.slice(0, k);
  const n = Math.max(1024, Math.min(16_777_216, opts.n ?? 262_144));
  const reps = Math.max(3, Math.min(15, opts.reps ?? 5));
  const allVars = vars.length > 0 ? vars : [...new Set(slice.flatMap((nd) => collectVarNames(nd)))];
  const workingSetBytes = (allVars.length + 1) * n * 4;
  const innerIters = n >= 1_048_576 ? 4 : 12;

  const tmp = mkdtempSync(join(tmpdir(), "spear-rerank-"));
  try {
    const cPath = join(tmp, "rerank.c");
    const binPath = join(tmp, "rerank");
    const params = allVars.map((v) => `const float * restrict in_${v}`).join(", ");
    const unused = allVars.map((v) => `(void)in_${v};`).join(" ");
    const fns = slice.map((nd, idx) =>
      `#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void cand_${idx}(${params}${params ? ", " : ""}float * restrict out, size_t n) { ${unused} for (size_t i = 0; i < n; ++i) out[i] = ${emitQuickCExpr(nd, opts.safePdivKeys, opts.safeSqrtKeys)}; }`,
    ).join("\n");

    const initCols = allVars.map((v, vi) => {
      const [lo, hi] = domains[v] ?? [-5, 5];
      return `    float *in_${v} = (float *)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; ++i) in_${v}[i] = ${lo.toFixed(6)}f + ${(hi - lo).toFixed(6)}f * ((float)((i * ${(37 + vi * 17)}u) & 4095u) / 4095.0f);`;
    }).join("\n");
    const callArgs = allVars.map((v) => `in_${v}`).join(", ");
    const perturbLine = allVars.length > 0
      ? `const size_t pidx = (size_t)(r + it) & 1023u; const float pold = in_${allVars[0]}[pidx]; in_${allVars[0]}[pidx] = pold + 1.0e-7f;`
      : "";
    const restoreLine = allVars.length > 0 ? `in_${allVars[0]}[pidx] = pold;` : "";
    const freeCols = allVars.map((v) => `free(in_${v});`).join(" ");
    const benches = slice.map((_, idx) => `
    {
        double times[${reps}];
        cand_${idx}(${callArgs}${callArgs ? ", " : ""}out, N);
        for (int r = 0; r < ${reps}; ++r) {
            double t0 = now_ns();
            for (int it = 0; it < ${innerIters}; ++it) {
                ${perturbLine}
                cand_${idx}(${callArgs}${callArgs ? ", " : ""}out, N);
                sink += out[N - 1u - ((size_t)(r + it) & 63u)];
                ${restoreLine}
            }
            times[r] = (now_ns() - t0) / ((double)N * ${innerIters}.0);
        }
        qsort(times, ${reps}, sizeof(double), cmp_d);
        printf("%.6f\\n", times[${reps >> 1}]);
    }`).join("\n");

    writeFileSync(
      cPath,
      `#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static volatile float sink = 0.0f;
static double now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
${fns}
int main(void) {
    const size_t N = ${n}u;
${initCols}
    float *out = (float *)malloc(N * sizeof(float));
${benches}
    free(out); ${freeCols}
    if (sink == 12345.6789f) printf("sink=%f\\n", sink);
    return 0;
}
`,
    );
    execFileSync("gcc", ["-std=c99", "-O3", "-march=native", cPath, "-lm", "-o", binPath]);
    const nsList = execFileSync(binPath, { encoding: "utf8" }).trim().split("\n").map(Number);
    return slice
      .map((node, i) => ({
        node,
        nsPerElem: Number.isFinite(nsList[i]) ? nsList[i] : Infinity,
        workingSetBytes,
        source: "measured_c99" as const,
      }))
      .sort((a, b) => a.nsPerElem - b.nsPerElem);
  } catch {
    return slice
      .map((node) => ({
        node,
        nsPerElem: estimateHardwareCost(node, { safePdivKeys: opts.safePdivKeys }).estNsPerElem,
        workingSetBytes,
        source: "model_fallback" as const,
      }))
      .sort((a, b) => a.nsPerElem - b.nsPerElem);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

// Exact integer/fixed-point lane (#20), kept semantically SEPARATE from IEEE.
//
// A Q-format value is an integer `v` meaning v / 2^frac. The lane uses bounded
// int32 values with saturation at every op (real DSP semantics), and never
// reinterprets FP32 bits as an order-preserving integer encoding: conversions
// round explicitly and no typed-array view is used anywhere here.
//
// mul/sq accumulate in BigInt: int32 x int32 does not fit the 53-bit exact
// range of Number, and an inexact product would silently defeat the point of
// an "exact" lane. The remaining ops are exact in int32 arithmetic.
// scripts/test-qformat-gate.ts checks the lane against an independent BigInt
// reference, at the overflow boundaries, and against the IEEE FP lane where
// nothing saturates.

import type { SpearNode } from "./engine";

export const Q_MIN = -(2 ** 31);
export const Q_MAX = 2 ** 31 - 1;

export function saturate(x: number): number {
  if (Number.isNaN(x)) return 0;
  if (!Number.isFinite(x)) return x > 0 ? Q_MAX : Q_MIN;
  if (x >= Q_MAX) return Q_MAX;
  if (x <= Q_MIN) return Q_MIN;
  const t = Math.trunc(x);
  return t === 0 ? 0 : t; // normalize -0
}

/** Q integer -> real value. */
export function qToFloat(v: number, frac: number): number {
  return v / 2 ** frac;
}

/** Real value -> Q integer, rounding to nearest with saturation. */
export function floatToQ(x: number, frac: number): number {
  return saturate(Math.round(x * 2 ** frac));
}

export type QVars = Record<string, Int32Array>;

export interface QResult {
  values: Int32Array;
  /** Ops whose exact result left the int32 range (saturation points). */
  saturated: number;
}

/**
 * Evaluate an AST in the saturating Q lane. `const` leaves are quantized with
 * the same frac; vars are integer inputs. Unsupported ops throw rather than
 * silently falling back to floating point.
 */
export function evalQ(node: SpearNode, vars: QVars, n: number, frac: number): QResult {
  const scale = BigInt(2) ** BigInt(frac);
  let saturated = 0;
  const sat = (v: number): number => {
    const s = saturate(v);
    if (s !== v) saturated++;
    return s;
  };
  const satBig = (v: bigint): number => {
    if (v > BigInt(Q_MAX)) { saturated++; return Q_MAX; }
    if (v < BigInt(Q_MIN)) { saturated++; return Q_MIN; }
    return Number(v);
  };
  const mulQ = (a: number, b: number): number => {
    // round half away from zero, saturating to int32
    const p = BigInt(a) * BigInt(b);
    const r = p >= BigInt(0) ? p + scale / BigInt(2) : p - scale / BigInt(2);
    return satBig(r >= BigInt(0) ? r / scale : -((-r) / scale));
  };
  const walk = (nd: SpearNode): Int32Array => {
    if (nd.op === "var") {
      const v = vars[nd.name];
      if (!v) throw new Error(`Unknown Q variable "${nd.name}"`);
      return v;
    }
    if (nd.op === "const") {
      const out = new Int32Array(n);
      out.fill(floatToQ(nd.value, frac));
      return out;
    }
    const a = walk(nd.children[0]);
    const b = nd.children.length > 1 ? walk(nd.children[1]) : null;
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const av = a[i];
      switch (nd.op) {
        case "add": out[i] = sat(av + b![i]); break;
        case "sub": out[i] = sat(av - b![i]); break;
        case "mul": out[i] = mulQ(av, b![i]); break;
        case "min": out[i] = Math.min(av, b![i]); break;
        case "max": out[i] = Math.max(av, b![i]); break;
        case "neg": out[i] = sat(-av); break;
        case "abs": out[i] = sat(Math.abs(av)); break;
        case "relu": out[i] = av > 0 ? av : 0; break;
        case "sq": out[i] = mulQ(av, av); break;
        default:
          throw new Error(`op "${nd.op}" has no exact integer semantics in the Q lane`);
      }
    }
    return out;
  };
  return { values: walk(node), saturated };
}

// ---------------------------------------------------------------- reference
// Independent evaluator: BigInt everywhere, no typed arrays, written op by op.
// This is the slow truth the fast lane must match bit for bit.

export interface QRefResult {
  values: number[];
  saturated: number;
}

export function evalQRef(node: SpearNode, vars: Record<string, number[]>, n: number, frac: number): QRefResult {
  const scale = BigInt(2) ** BigInt(frac);
  let saturated = 0;
  const toQ = (v: bigint): number => {
    if (v > BigInt(Q_MAX)) { saturated++; return Q_MAX; }
    if (v < BigInt(Q_MIN)) { saturated++; return Q_MIN; }
    return Number(v);
  };
  const mul = (a: bigint, b: bigint): number => {
    const p = a * b;
    const r = p >= BigInt(0) ? p + scale / BigInt(2) : p - scale / BigInt(2);
    return toQ(r >= BigInt(0) ? r / scale : -((-r) / scale));
  };
  const walk = (nd: SpearNode): number[] => {
    if (nd.op === "var") {
      const v = vars[nd.name];
      if (!v) throw new Error(`Unknown Q variable "${nd.name}"`);
      return v;
    }
    if (nd.op === "const") return new Array<number>(n).fill(floatToQ(nd.value, frac));
    const a = walk(nd.children[0]);
    const b = nd.children.length > 1 ? walk(nd.children[1]) : null;
    const out: number[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const av = BigInt(a[i]);
      const bv = b ? BigInt(b[i]) : BigInt(0);
      switch (nd.op) {
        case "add": out[i] = toQ(av + bv); break;
        case "sub": out[i] = toQ(av - bv); break;
        case "mul": out[i] = mul(av, bv); break;
        case "min": out[i] = a[i] < b![i] ? a[i] : b![i]; break;
        case "max": out[i] = a[i] > b![i] ? a[i] : b![i]; break;
        case "neg": out[i] = toQ(-av); break;
        case "abs": out[i] = toQ(av < BigInt(0) ? -av : av); break;
        case "relu": out[i] = a[i] > 0 ? a[i] : 0; break;
        case "sq": out[i] = mul(av, av); break;
        default:
          throw new Error(`op "${nd.op}" has no exact integer semantics in the Q lane`);
      }
    }
    return out;
  };
  return { values: walk(node), saturated };
}

/** True when the AST only uses ops the exact integer lane can evaluate. */
export function isExactInteger(node: SpearNode): boolean {
  const ok = new Set(["var", "const", "add", "sub", "mul", "min", "max", "neg", "abs", "relu", "sq"]);
  if (!ok.has(node.op)) return false;
  return node.children.every(isExactInteger);
}

// Conservative interval bounds over SPEAR ASTs (#19).
//
// Purpose: reject a candidate only when its interval cannot beat the incumbent.
// Soundness rule: every op returns an interval that CONTAINS all reachable
// values of the real evaluator (outward rounding, engine semantics honoured:
// sqrt(|x|), log clamp at 1e-30, pdiv denominator clamp at +-1e-4 and output
// clamp at +-1e4, exp clamp at +-50, asin/acos clamp at +-1). When a bound is
// not provably conservative the op returns null = unknown, and null is never
// pruned. Zero false negatives by construction, checked exhaustively by
// scripts/test-interval-gate.ts.

import type { SpearNode } from "./engine";

export interface Interval {
  lo: number;
  hi: number;
}

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/** One ulp outward when the platform exposes nextafter, else a relative slack. */
const nextAfter: (x: number, y: number) => number =
  typeof (Math as unknown as { nextafter?: (x: number, y: number) => number }).nextafter === "function"
    ? (Math as unknown as { nextafter: (x: number, y: number) => number }).nextafter
    : (x, y) => (x === y ? x : x + (y > x ? 1 : -1) * Math.max(Math.abs(x), 1) * 1e-15);

export function outward(iv: Interval): Interval {
  if (!Number.isFinite(iv.lo) || !Number.isFinite(iv.hi)) return iv;
  return { lo: nextAfter(iv.lo, -Infinity), hi: nextAfter(iv.hi, Infinity) };
}

export function contains(outer: Interval, inner: Interval): boolean {
  return outer.lo <= inner.lo && outer.hi >= inner.hi;
}

function mul(a: Interval, b: Interval): Interval {
  const p = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];
  return { lo: Math.min(...p), hi: Math.max(...p) };
}

/** Interval of a node over variable ranges; null = unknown (never pruned). */
export function evalInterval(node: SpearNode, ranges: Record<string, Interval>): Interval | null {
  switch (node.op) {
    case "var": {
      const r = ranges[node.name];
      return r ? { ...r } : null;
    }
    case "const":
      return { lo: node.value, hi: node.value };
    default:
      break;
  }
  const kids = node.children.map((c) => evalInterval(c, ranges));
  if (kids.some((k) => k === null)) return null;
  const [a, b] = kids as Interval[];
  switch (node.op) {
    case "add":
      return outward({ lo: a.lo + b.lo, hi: a.hi + b.hi });
    case "sub":
      return outward({ lo: a.lo - b.hi, hi: a.hi - b.lo });
    case "mul":
      return outward(mul(a, b));
    case "pdiv": {
      // engine: denominator clamped to +-1e-4, result clamped to +-1e4
      let inv: Interval;
      if (b.lo <= 1e-4 && b.hi >= -1e-4) inv = { lo: -1e4, hi: 1e4 }; // can hit the clamp region
      else inv = { lo: 1 / b.hi, hi: 1 / b.lo }; // 1/x is decreasing on each sign side
      const r = mul(a, inv);
      return outward({ lo: clamp(r.lo, -1e4, 1e4), hi: clamp(r.hi, -1e4, 1e4) });
    }
    case "max":
      return { lo: Math.max(a.lo, b.lo), hi: Math.max(a.hi, b.hi) };
    case "min":
      return { lo: Math.min(a.lo, b.lo), hi: Math.min(a.hi, b.hi) };
    case "neg":
      return { lo: -a.hi, hi: -a.lo };
    case "abs": {
      const lo = a.lo > 0 ? a.lo : a.hi < 0 ? -a.hi : 0;
      return { lo, hi: Math.max(Math.abs(a.lo), Math.abs(a.hi)) };
    }
    case "relu":
      return { lo: Math.max(0, a.lo), hi: Math.max(0, a.hi) };
    case "sq": {
      const m = Math.max(Math.abs(a.lo), Math.abs(a.hi));
      const lo = a.lo > 0 ? a.lo * a.lo : a.hi < 0 ? a.hi * a.hi : 0;
      return outward({ lo, hi: m * m });
    }
    case "cube":
      return outward({ lo: a.lo ** 3, hi: a.hi ** 3 });
    case "sqrt":
      // engine: sqrt(|x|)
      return outward({ lo: Math.sqrt(a.lo > 0 ? a.lo : a.hi < 0 ? -a.hi : 0), hi: Math.sqrt(Math.max(Math.abs(a.lo), Math.abs(a.hi))) });
    case "exp":
      return outward({ lo: Math.exp(clamp(a.lo, -50, 50)), hi: Math.exp(clamp(a.hi, -50, 50)) });
    case "log":
      // engine: log(max(x, 1e-30)), monotone
      return outward({ lo: Math.log(Math.max(a.lo, 1e-30)), hi: Math.log(Math.max(a.hi, 1e-30)) });
    case "sin":
    case "cos":
      return { lo: -1, hi: 1 };
    case "atan":
      return outward({ lo: Math.atan(a.lo), hi: Math.atan(a.hi) });
    case "tanh":
      return outward({ lo: Math.tanh(a.lo), hi: Math.tanh(a.hi) });
    case "erf":
      return { lo: -1, hi: 1 };
    case "asin": {
      const l = clamp(a.lo, -1, 1);
      const h = clamp(a.hi, -1, 1);
      const r = { lo: Math.asin(Math.min(l, h)), hi: Math.asin(Math.max(l, h)) };
      return outward(r);
    }
    case "acos": {
      // decreasing: acos(hi) <= acos(lo) after clamping
      const l = clamp(a.lo, -1, 1);
      const h = clamp(a.hi, -1, 1);
      return outward({ lo: Math.acos(Math.max(l, h)), hi: Math.acos(Math.min(l, h)) });
    }
    default:
      return null; // unknown op: never prune
  }
}

/**
 * True only when the interval PROVES the node cannot beat `best`.
 * direction "min": cannot be < best; direction "max": cannot be > best.
 * Equality is not a win, so `lo >= best` / `hi <= best` are sound rejections.
 */
export function cannotBeat(iv: Interval | null, best: number, direction: "min" | "max"): boolean {
  if (iv === null || !Number.isFinite(best)) return false;
  if (!Number.isFinite(iv.lo) || !Number.isFinite(iv.hi)) return false;
  return direction === "min" ? iv.lo >= best : iv.hi <= best;
}

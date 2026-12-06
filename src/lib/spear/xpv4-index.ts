// XPv4-style signature index for SPEAR candidates.
//
// A candidate expression is summarised by its prediction vector on 64 probe
// points, mean-centred, normalised and quantised to int8 (the same signature
// idea as xpv4-symreg). Signatures are grouped in chunks of 16; each chunk
// keeps per-dimension int8 bounds, so a query prunes a chunk with an exact
// upper bound on the dot product (branch and bound over the chunk hierarchy).
//
// The search returns the SAME argmax as a brute-force scan - pruning only ever
// discards chunks that cannot beat the current best. See
// scripts/xpv4-index-demo.mjs for the exactness and speedup evidence.

export const SIGNATURE_DIM = 64;
export const CHUNK = 16; // signatures per pruned block, as in xpv4-symreg

export type Signature = Int8Array;

/** 64 probe points on [-5, 5] - one grid shared by every signature. */
export function probeGrid(n: number = SIGNATURE_DIM): Float64Array {
  const g = new Float64Array(n);
  for (let i = 0; i < n; i++) g[i] = -5 + (10 * i) / (n - 1);
  return g;
}

/** Mean-centre, normalise to norm 8, quantise to int8. */
export function signatureOf(values: ArrayLike<number>): Signature {
  const n = values.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += values[i];
  mean /= n;
  let n2 = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    n2 += d * d;
  }
  const k = n2 > 1e-30 ? 8 / Math.sqrt(n2) : 0;
  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    const v = Math.round((values[i] - mean) * k * (127 / 8));
    out[i] = v > 127 ? 127 : v < -127 ? -127 : v;
  }
  return out;
}

export function dot(a: Signature, b: Signature): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export interface SearchResult {
  index: number;
  score: number;
  /** signatures actually dotted - the work the index saved */
  dots: number;
  chunksChecked: number;
  chunks: number;
}

export class Xpv4Index {
  readonly dim: number;
  readonly count: number;
  readonly sigs: Signature[];
  readonly chunks: number;
  /** per-chunk per-dimension bounds, chunks * dim */
  readonly lo: Int8Array;
  readonly hi: Int8Array;

  constructor(sigs: Signature[]) {
    if (sigs.length === 0) throw new Error("Xpv4Index: empty signature set");
    this.dim = sigs[0].length;
    this.sigs = sigs;
    this.count = sigs.length;
    this.chunks = Math.ceil(this.count / CHUNK);
    this.lo = new Int8Array(this.chunks * this.dim);
    this.hi = new Int8Array(this.chunks * this.dim);
    for (let c = 0; c < this.chunks; c++) {
      const base = c * this.dim;
      this.lo.fill(127, base, base + this.dim);
      this.hi.fill(-128, base, base + this.dim);
      const end = Math.min(this.count, (c + 1) * CHUNK);
      for (let i = c * CHUNK; i < end; i++) {
        const s = this.sigs[i];
        for (let d = 0; d < this.dim; d++) {
          if (s[d] < this.lo[base + d]) this.lo[base + d] = s[d];
          if (s[d] > this.hi[base + d]) this.hi[base + d] = s[d];
        }
      }
    }
  }

  /** Exact upper bound of q·s for any signature s in chunk c. */
  upperBound(q: Signature, c: number): number {
    const base = c * this.dim;
    let ub = 0;
    for (let d = 0; d < this.dim; d++) {
      const qd = q[d];
      ub += qd >= 0 ? qd * this.hi[base + d] : qd * this.lo[base + d];
    }
    return ub;
  }

  search(q: Signature): SearchResult {
    const order = Array.from({ length: this.chunks }, (_, c) => ({ c, ub: this.upperBound(q, c) }))
      .sort((a, b) => b.ub - a.ub);
    let best = -Infinity;
    let bestIdx = -1;
    let dots = 0;
    let chunksChecked = 0;
    for (const { c, ub } of order) {
      if (ub <= best) break; // exact: every remaining chunk is bounded below best
      chunksChecked++;
      const end = Math.min(this.count, (c + 1) * CHUNK);
      for (let i = c * CHUNK; i < end; i++) {
        const s = dot(q, this.sigs[i]);
        dots++;
        if (s > best) {
          best = s;
          bestIdx = i;
        }
      }
    }
    return { index: bestIdx, score: best, dots, chunksChecked, chunks: this.chunks };
  }
}

export function bruteForce(q: Signature, sigs: Signature[]): { index: number; score: number; dots: number } {
  let best = -Infinity;
  let idx = -1;
  for (let i = 0; i < sigs.length; i++) {
    const s = dot(q, sigs[i]);
    if (s > best) {
      best = s;
      idx = i;
    }
  }
  return { index: idx, score: best, dots: sigs.length };
}

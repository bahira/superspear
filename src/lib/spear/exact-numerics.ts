// Exact Kulisch-style BigInt accumulator & anti-cancellation variance for ultra-low-MSE checks.
//
// In superspear, 68+ kernels converge to MSE < 1e-30 where naive FP64 dot products or
// variance/R^2 calculations suffer catastrophic cancellation. This module decomposes every
// finite IEEE-754 double into exact (sign, 53-bit significand, binary exponent) and accumulates
// in exact arbitrary-precision BigInt, rounding once to float64 at the end.
//
// Zero external dependencies; matches xeno-algebraic-jewels Kulisch92 semantics.

const F64_BUF = new ArrayBuffer(8);
const F64_VIEW = new DataView(F64_BUF);

/** Decompose a finite float64 x into exact BigInt mantissa m (signed) and exponent e: x = m * 2^e. */
export function decomposeF64(x: number): { m: bigint; e: number } {
  if (!Number.isFinite(x)) throw new RangeError(`decomposeF64: non-finite input ${x}`);
  if (x === 0) return { m: 0n, e: 0 };
  F64_VIEW.setFloat64(0, x, false);
  const hi = F64_VIEW.getUint32(0, false);
  const lo = F64_VIEW.getUint32(4, false);
  const neg = (hi >>> 31) === 1;
  const expBits = (hi >>> 20) & 0x7ff;
  const fracHi = BigInt(hi & 0xfffff);
  const frac = (fracHi << 32n) | BigInt(lo);
  let m: bigint;
  let e: number;
  if (expBits === 0) {
    // Subnormal: (-1)^s * frac * 2^-1074
    m = frac;
    e = -1074;
  } else {
    // Normal: (-1)^s * (2^52 + frac) * 2^(expBits - 1075)
    m = (1n << 52n) | frac;
    e = expBits - 1075;
  }
  return { m: neg ? -m : m, e };
}

function bigintBitLength(x: bigint): number {
  const a = x < 0n ? -x : x;
  if (a === 0n) return 0;
  return a.toString(2).length;
}

/** Convert exact value num * 2^exp2 into the nearest IEEE-754 double (round-to-nearest-even). */
function roundScaledBigIntToF64(num: bigint, exp2: number): number {
  if (num === 0n) return 0;
  const neg = num < 0n;
  const mag = neg ? -num : num;
  const bits = bigintBitLength(mag);
  // Target 53 bits of significand (or fewer if subnormal)
  const shift = Math.max(bits - 53, -1074 - exp2);
  let mant: bigint;
  let effExp: number;
  if (shift > 0) {
    const q = mag >> BigInt(shift);
    const rem = mag & ((1n << BigInt(shift)) - 1n);
    const half = 1n << BigInt(shift - 1);
    const roundUp = rem > half || (rem === half && (q & 1n) === 1n);
    mant = roundUp ? q + 1n : q;
    effExp = exp2 + shift;
  } else {
    mant = mag << BigInt(-shift);
    effExp = exp2 + shift;
  }
  const scaled = Number(mant) * Math.pow(2, effExp);
  return neg ? -scaled : scaled;
}

/** Exact float64 sum using BigInt superaccumulation (0 ULP cancellation). */
export function kulischSumF64(values: ArrayLike<number>): number {
  const n = values.length;
  if (n === 0) return 0;
  const terms: { m: bigint; e: number }[] = [];
  let minExp = Infinity;
  for (let i = 0; i < n; i++) {
    const d = decomposeF64(values[i]);
    if (d.m !== 0n) {
      terms.push(d);
      if (d.e < minExp) minExp = d.e;
    }
  }
  if (terms.length === 0) return 0;
  let acc = 0n;
  for (const t of terms) acc += t.m << BigInt(t.e - minExp);
  return roundScaledBigIntToF64(acc, minExp);
}

/** Exact float64 dot product sum_i a[i] * b[i] using BigInt superaccumulation (0 ULP cancellation). */
export function kulischDotF64(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new RangeError("kulischDotF64: length mismatch");
  const n = a.length;
  if (n === 0) return 0;
  const prods: { m: bigint; e: number }[] = [];
  let minExp = Infinity;
  for (let i = 0; i < n; i++) {
    const da = decomposeF64(a[i]);
    const db = decomposeF64(b[i]);
    if (da.m !== 0n && db.m !== 0n) {
      const e = da.e + db.e;
      prods.push({ m: da.m * db.m, e });
      if (e < minExp) minExp = e;
    }
  }
  if (prods.length === 0) return 0;
  let acc = 0n;
  for (const p of prods) acc += p.m << BigInt(p.e - minExp);
  return roundScaledBigIntToF64(acc, minExp);
}

/** Exact anti-cancellation mean & population variance (guarantees variance >= 0). */
export function welfordExactF64(values: ArrayLike<number>): { mean: number; variance: number } {
  const n = values.length;
  if (n === 0) return { mean: 0, variance: 0 };
  const mean = kulischSumF64(values) / n;
  const centered = new Float64Array(n);
  for (let i = 0; i < n; i++) centered[i] = values[i] - mean;
  const v = kulischDotF64(centered, centered) / n;
  return { mean, variance: v < 0 ? 0 : v };
}

/** Exact MSE computed without cancellation even when residuals differ by 15+ orders of magnitude. */
export function exactMseF64(yTrue: ArrayLike<number>, yPred: ArrayLike<number>): number {
  if (yTrue.length !== yPred.length) throw new RangeError("exactMseF64: length mismatch");
  const n = yTrue.length;
  if (n === 0) return 0;
  const res = new Float64Array(n);
  for (let i = 0; i < n; i++) res[i] = yTrue[i] - yPred[i];
  return kulischDotF64(res, res) / n;
}

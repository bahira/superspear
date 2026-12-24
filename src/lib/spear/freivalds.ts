// Freivalds-style randomized verification for integer matrix products.
//
// Given A (m×k), B (k×n) and a claimed product C (m×n), check
//     A·(B·r) == C·r  (mod p)
// for random r ∈ F_p^n. If A·B ≠ C, one trial accepts with probability ≤ 1/p
// (the error matrix is non-zero over F_p, so its kernel has at most p^(n-1)
// points out of p^n), and t trials accept with probability ≤ p^(-t). With the
// default p = 2^61-1 and t = 3 that is ≤ 5.2e-56.
//
// This is a fast independent verifier, NOT a proof: it does not replace exact
// comparison or differential testing of a kernel's outputs. Uniform vectors
// over F_p are what make the bound hold; binary vectors give only ≤ 2^-t and
// can be defeated by a zero row in A (see scripts/test-freivalds.ts).

export type IntMatrix = readonly (readonly bigint[])[];

export const MERSENNE_61 = (BigInt(1) << BigInt(61)) - BigInt(1); // prime, the GF(2^61-1) modulus

/** Exact reference product in BigInt. */
export function matMulExact(A: IntMatrix, B: IntMatrix): bigint[][] {
  const m = A.length, k = B.length, n = B[0]?.length ?? 0;
  if (A[0]?.length !== k) throw new Error("matMulExact: A cols != B rows");
  const C: bigint[][] = Array.from({ length: m }, () => Array<bigint>(n).fill(BigInt(0)));
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      let s = BigInt(0);
      for (let l = 0; l < k; l++) s += A[i][l] * B[l][j];
      C[i][j] = s;
    }
  return C;
}

function mod(x: bigint, p: bigint): bigint {
  const r = x % p;
  return r < BigInt(0) ? r + p : r;
}

/** M·v mod p (v has M's column count). */
export function matVecModP(M: IntMatrix, v: readonly bigint[], p: bigint): bigint[] {
  return M.map((row) => {
    let s = BigInt(0);
    for (let j = 0; j < row.length; j++) s += row[j] * v[j];
    return mod(s, p);
  });
}

/** Deterministic 32-bit PRNG so the suite is reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Uniform-ish draw in F_p: 64 random bits mod p (bias <= 2^-61 for p = 2^61-1). */
export function randFp(rng: () => number, p: bigint): bigint {
  const hi = BigInt(Math.floor(rng() * 4294967296));
  const lo = BigInt(Math.floor(rng() * 4294967296));
  return ((hi << BigInt(32)) | lo) % p;
}

export type FreivaldsResult = {
  pass: boolean;
  trials: number;
  /** Upper bound on the acceptance probability of a wrong C. */
  missBound: number;
};

export type FreivaldsOptions = {
  trials?: number;
  prime?: bigint;
  /** 0..1 uniform draws over F_p (default); `binary` draws r ∈ {0,1}. */
  vector?: "uniform" | "binary";
  rng?: () => number;
};

/** Randomized check of C == A·B over F_p. */
export function freivaldsCheck(A: IntMatrix, B: IntMatrix, C: IntMatrix, opts: FreivaldsOptions = {}): FreivaldsResult {
  const trials = opts.trials ?? 3;
  const p = opts.prime ?? MERSENNE_61;
  const vector = opts.vector ?? "uniform";
  const rng = opts.rng ?? mulberry32(0x5eed);
  const n = B[0]?.length ?? 0;
  const Am = A.map((row) => row.map((x) => mod(x, p)));
  const Bm = B.map((row) => row.map((x) => mod(x, p)));
  const Cm = C.map((row) => row.map((x) => mod(x, p)));

  for (let t = 0; t < trials; t++) {
    const r: bigint[] = Array.from({ length: n }, () =>
      vector === "binary" ? (rng() < 0.5 ? BigInt(0) : BigInt(1)) : randFp(rng, p),
    );
    const left = matVecModP(Am, matVecModP(Bm, r, p), p);
    const right = matVecModP(Cm, r, p);
    for (let i = 0; i < left.length; i++) if (left[i] !== right[i]) return { pass: false, trials: t + 1, missBound: 0 };
  }
  const pNum = Number(p);
  return { pass: true, trials, missBound: vector === "binary" ? Math.pow(2, -trials) : Math.pow(pNum, -trials) };
}

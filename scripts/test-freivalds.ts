// Freivalds verifier reference suite.
//
// Checks the verifier against the exact BigInt product and measures its
// behavior on the cases that matter:
//   1. the correct product is accepted;
//   2. one wrong entry is rejected;
//   3. many wrong entries are rejected;
//   4. the adversarial case that defeats BINARY vectors (a zero row in A)
//      is caught by uniform F_p vectors, which is why the default is uniform.
//
// The declared bound is probabilistic: with r uniform in F_p^n one trial
// accepts a wrong C with probability <= 1/p, t trials <= p^-t. It is a fast
// independent verifier, not a proof.
//
// Usage: npx tsx scripts/test-freivalds.ts
import { freivaldsCheck, matMulExact, mulberry32, MERSENNE_61 } from "../src/lib/spear/freivalds";

function randMat(rows: number, cols: number, rng: () => number, span = 100): bigint[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => BigInt(Math.floor(rng() * 2 * span) - span)),
  );
}

function main(): void {
  const rng = mulberry32(1234);
  const A = randMat(6, 5, rng);
  const B = randMat(5, 7, rng);
  const C = matMulExact(A, B);
  let failures = 0;
  const check = (cond: boolean, what: string) => {
    if (!cond) { failures++; console.error("  FAIL " + what); } else console.log("  ok   " + what);
  };

  // 1. the exact product is accepted
  const good = freivaldsCheck(A, B, C, { rng });
  check(good.pass, `exact product accepted (miss bound for a wrong C: ${good.missBound.toExponential(2)})`);

  // 2. a single wrong entry is rejected
  const C1 = C.map((row) => [...row]);
  C1[2][3] += BigInt(1);
  check(!freivaldsCheck(A, B, C1, { trials: 1, rng }).pass, "one wrong entry rejected (1 trial)");

  // 3. a fifth of the entries wrong is rejected
  const C5 = C.map((row) => [...row]);
  for (let i = 0; i < 4; i++) C5[Math.floor(rng() * 6)][Math.floor(rng() * 7)] += BigInt(7);
  check(!freivaldsCheck(A, B, C5, { rng }).pass, "several wrong entries rejected");

  // 4. adversarial: A has a zero row, C is wrong only in that row.
  //    Binary vectors miss whenever r hits a zero coordinate pair; uniform F_p
  //    vectors miss with probability ~1/p.
  const A0 = A.map((row) => [...row]);
  A0[1] = A0[1].map(() => BigInt(0));
  const C0 = matMulExact(A0, B);
  const Cw = C0.map((row) => [...row]);
  Cw[1][3] += BigInt(1); // one wrong entry, in the row A cannot see
  let missBin = 0, missUni = 0;
  const N = 300;
  for (let i = 0; i < N; i++) {
    if (freivaldsCheck(A0, B, Cw, { trials: 1, vector: "binary", rng }).pass) missBin++;
    if (freivaldsCheck(A0, B, Cw, { trials: 1, rng }).pass) missUni++;
  }
  console.log(`  zero-row error, 1 trial: binary miss ${missBin}/${N} | uniform F_p miss ${missUni}/${N}`);
  check(missBin > N / 4, "binary vectors are defeated by the zero row (as predicted, ~1/2)");
  check(missUni === 0, "uniform F_p vectors catch it (predicted miss <= 1/p per trial)");

  console.log(`  p = ${MERSENNE_61}, declared bound: one trial <= 1/p, t trials <= p^-t`);
  console.log(failures ? "FAILURES" : "ALL PASS");
  process.exit(failures ? 1 : 0);
}

main();

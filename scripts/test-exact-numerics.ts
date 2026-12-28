// Verify exact Kulisch BigInt superaccumulator & anti-cancellation variance in superspear.
import assert from "node:assert/strict";
import { exactMseF64, kulischDotF64, kulischSumF64, welfordExactF64 } from "../src/lib/spear/exact-numerics";

// 1. Extreme FP64 cancellation where naive dot returns NaN (+Inf + -Inf)
const aExt = [1e300, 1e18, Math.PI, -1e18, -1e300];
const bExt = [1e300, 1e18, 1.0, 1e18, 1e300];
let naiveInf = 0;
for (let i = 0; i < aExt.length; i++) naiveInf += aExt[i] * bExt[i];
assert.ok(Number.isNaN(naiveInf));
const kExt = kulischDotF64(aExt, bExt);
assert.equal(kExt, Math.PI);

// 2. Ultra-low-MSE cancellation regime (1e16^2 + 1.5e-15 - 1e16^2)
const aLow = [1e16, 1e8, 1.5e-15, -1e8, -1e16];
const bLow = [1e16, 1e8, 1.0, 1e8, 1e16];
let naiveZero = 0;
for (let i = 0; i < aLow.length; i++) naiveZero += aLow[i] * bLow[i];
assert.equal(naiveZero, 0);
assert.equal(kulischDotF64(aLow, bLow), 1.5e-15);

// 3. Subnormal preservation
assert.equal(kulischSumF64([1e20, Number.MIN_VALUE, -1e20]), Number.MIN_VALUE);

// 4. Anti-cancellation variance (always >= 0, matches shifted exact variance)
const xs = Array.from({ length: 1024 }, (_, i) => 1e9 + ((i % 201) - 100) * 0.01);
const { variance } = welfordExactF64(xs);
const xsShifted = xs.map((v) => v - 1e9);
const refMean = xsShifted.reduce((s, v) => s + v, 0) / xsShifted.length;
const refVar = xsShifted.reduce((s, v) => s + (v - refMean) ** 2, 0) / xsShifted.length;
assert.ok(variance >= 0);
assert.ok(Math.abs(variance - refVar) < 1e-12, `var=${variance} ref=${refVar}`);

// 5. exactMseF64
assert.equal(exactMseF64([1, 2, 3], [1, 2, 3]), 0);
assert.ok(Math.abs(exactMseF64([1, 2, 3], [1, 2, 4]) - 1 / 3) < 1e-15);

console.log("[PASS] superspear exact-numerics: KulischDot=+Inf->PI & 0->1.5e-15, subnormal exact, Welford var err=", Math.abs(variance - refVar).toExponential(2));

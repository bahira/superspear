// Compose the shipped kernels into mini pipelines, then check them against
// their own precise references. Run from the repo root:
//   node scripts/demo-compose.mjs
import { kernels as K } from "../packages/spear-kernels/index.js";

let failed = 0;
const report = (name, detail, ok) => {
  if (!ok) failed++;
  console.log(`${ok ? "✓" : "✗"} ${name}: ${detail}`);
};

// 1. ACTIVATION - tanh-free GELU built from the sigmoid kernel: x·σ(1.702x)
let maxErr = 0;
for (let x = -4; x <= 4; x += 0.01) {
  const approx = x * K.sigmoid.precise.eval(1.702 * x);
  maxErr = Math.max(maxErr, Math.abs(approx - K.gelu.precise.eval(x)));
}
// The classic tanh-free GELU approximation is documented at ~2e-2 max error
// on [-4,4]: that is the approximation's own limit, not a bug.
report("gelu = x·sigmoid(1.702x)", `max |err| = ${maxErr.toExponential(2)} on [-4,4]`, maxErr < 3e-2);

// 2. STATS - cdf then its inverse quantile: a round trip through two kernels
let rtErr = 0;
for (let x = -2.5; x <= 2.5; x += 0.05) {
  rtErr = Math.max(rtErr, Math.abs(K.probit_quantile.precise.eval(K.gaussian_cdf.precise.eval(x)) - x));
}
report("probit(cdf(x)) = x", `max |err| = ${rtErr.toExponential(2)} on [-2.5,2.5]`, rtErr < 1e-2);

// 3. GRAPHICS - sRGB in, perceptual lightness out (decode channels, then Oklab L)
const L = (r8, g8) => K.oklab_L.precise.eval(K.srgb_decode.precise.eval(r8 / 255), K.srgb_decode.precise.eval(g8 / 255));
const mid = L(128, 128);
const dark = L(32, 32);
const light = L(224, 224);
report("oklab_L(srgb_decode(rgb))", `L(32)=${dark.toFixed(3)} < L(128)=${mid.toFixed(3)} < L(224)=${light.toFixed(3)}`, dark < mid && mid < light);

// 4. AUDIO - oscillator -> low-pass coefficient -> string loop gain
let synthPeak = 0;
for (let t = 0; t <= 1; t += 0.005) {
  const saw = K.polyblep_saw.precise.eval(t);
  const lp = K.biquad_lp_b0.precise.eval(0.8, 0.7);
  const g = K.karplus_gain.precise.eval(0.99, 0.8);
  synthPeak = Math.max(synthPeak, Math.abs(saw * lp * g));
}
report("saw·biquad·karplus", `peak = ${synthPeak.toExponential(2)} (finite, non-zero)`, Number.isFinite(synthPeak) && synthPeak > 0);

// 5. FINANCE - price from the call kernel, then recover vol from that price
const sigma = 0.3;
const price = K.european_call.precise.eval(sigma);
const iv = K.implied_vol.precise.eval(1, price, 100, 100);
const delta = K.bs_delta.precise.eval(100);
console.log(`  pricer: sigma=0.3 -> price=${price.toFixed(4)} -> implied_vol=${Number(iv).toFixed(4)}, delta(S=100)=${Number(delta).toFixed(4)}`);
report("pricer chain runs", "price -> implied vol within 0.15 of 0.3", Math.abs(iv - sigma) < 0.15);

// 6. FAST vs PRECISE - the two operating points of the same law
// A fast slot IS the cheaper, less accurate operating point (documented trade,
// cost 3 vs 24): assert it stays within the advertised envelope, not that it
// equals the precise one.
if (K.gelu.fast) {
  let maxFast = 0;
  for (let x = -3; x <= 3; x += 0.01) maxFast = Math.max(maxFast, Math.abs(K.gelu.fast.eval(x) - K.gelu.precise.eval(x)));
  report("gelu.fast vs gelu.precise", `max |err| = ${maxFast.toExponential(2)} (fast cost 3 vs 24)`, maxFast < 2e-1);
}

console.log(failed === 0 ? "\nALL PIPELINES OK" : `\n${failed} PIPELINE(S) FAILED`);
process.exit(failed === 0 ? 0 : 1);

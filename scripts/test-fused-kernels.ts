// Gate for the fused SiLU / BF16 SwiGLU C kernels (#11).
//
// Compiles c99/test_fused.c with gcc using the documented flags and runs it:
// the C harness measures the fast approximation against a double-precision
// reference on a dense grid, adversarial values, BF16 rounding semantics and
// SwiGLU tails, and prints PASS only if every check holds.
//
// -O3 is deliberate: gcc 15.2 (MinGW) at -O2 emits an aligned ymm spill on a
// 16-byte-aligned frame and crashes; -O1/-O3 are fine. Same command on CI.
//
// Usage: npx tsx scripts/test-fused-kernels.ts
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

const dir = mkdtempSync(join(tmpdir(), "spear-fused-"));
try {
  const exe = join(dir, process.platform === "win32" ? "test_fused.exe" : "test_fused");
  execFileSync(
    "gcc",
    ["-std=c99", "-O3", "-ffp-contract=off", "-mavx2", "-mfma", "-Wall", "-Wextra", "-pedantic", "c99/test_fused.c", "-lm", "-o", exe],
    { stdio: "inherit" },
  );
  const out = execFileSync(exe, { stdio: "pipe" }).toString();
  process.stdout.write(out);
  if (!out.includes("PASS:")) throw new Error("fused kernel harness did not print PASS");
} finally {
  rmSync(dir, { recursive: true, force: true });
}

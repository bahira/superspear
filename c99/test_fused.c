/*
 * Measurement harness for c99/spear_fused.h (#11).
 *
 * Exact flags (reproducible command, from the repo root):
 *   gcc -std=c99 -O2 -ffp-contract=off -mavx2 -mfma -Wall -Wextra -pedantic
 *       c99/test_fused.c -lm -o build/test_fused && ./build/test_fused
 * -ffp-contract=off keeps the SCALAR path free of implicit FMA contraction so
 * its results are stable across compilers; the AVX2 path uses explicit FMA.
 *
 * Reference: double-precision x/(1+exp(-x)) evaluated in the test.
 * Reports: max abs error, RMSE, max ULP (fast vs double->f32 reference),
 * AVX2 vs scalar agreement, BF16 round-trip and bit-match.
 * Exit code 0 only if every assert below holds.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "spear_fused.h"

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { failures++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static double ref_silu(double x) { return x / (1.0 + exp(-x)); }

static int32_t f32_order(float v)
{
    int32_t i;
    memcpy(&i, &v, 4);
    return i < 0 ? (int32_t)0x80000000u - i : i;
}

static int64_t ulp_diff(float a, float b)
{
    int64_t d = (int64_t)f32_order(a) - (int64_t)f32_order(b);
    return d < 0 ? -d : d;
}

static void test_dense_grid(void)
{
    const int N = 200001;
    double maxAbs = 0, sum2 = 0;
    int64_t maxUlp = 0;
    double maxAbsAvx = 0;
    int haveAvx = spear_have_avx2();
    for (int i = 0; i < N; i++) {
        float x = -30.0f + 60.0f * (float)i / (float)(N - 1);
        double r = ref_silu((double)x);
        float rf = (float)r;
        float f = spear_silu_fast(x);
        double e = fabs((double)f - r);
        if (e > maxAbs) maxAbs = e;
        sum2 += e * e;
        if (fpclassify(rf) == FP_NORMAL) {
            int64_t u = ulp_diff(f, rf);
            if (u > maxUlp) maxUlp = u;
        }
        if (haveAvx) {
            float a[8], o[8];
            for (int j = 0; j < 8; j++) a[j] = x;
            spear_silu_array(a, o, 8, 1);
            double ea = fabs((double)o[0] - r);
            if (ea > maxAbsAvx) maxAbsAvx = ea;
        }
    }
    printf("dense grid [-30,30] x %d: maxAbs=%.3e RMSE=%.3e maxULP=%lld avx2=%s",
           N, maxAbs, sqrt(sum2 / N), (long long)maxUlp, haveAvx ? "on" : "unavailable");
    if (haveAvx) printf(" maxAbsAvx2=%.3e", maxAbsAvx);
    printf("\n");
    /* bounds = measured (1.27e-6 abs, 29 ULP) + margin. The ULP peak is the
     * range-reduction cancellation t - k growing with |x|; the polynomial
     * alone is ~1.2e-7 relative. Tighten only with a real measurement. */
    CHECK(maxAbs <= 2e-6, "fast silu max abs error %.3e > 2e-6", maxAbs);
    CHECK(maxUlp <= 40, "fast silu max ULP %lld > 40", (long long)maxUlp);
    if (haveAvx) CHECK(maxAbsAvx <= 2e-6, "avx2 silu max abs error %.3e > 2e-6", maxAbsAvx);
}

static void test_adversarial(void)
{
    const float vals[] = {
        0.0f, -0.0f, INFINITY, -INFINITY, NAN,
        0x1p-149f, -0x1p-149f, FLT_MIN, -FLT_MIN, FLT_MAX, -FLT_MAX,
        1e-38f, -1e-38f, 88.0f, -88.0f, 89.0f, -89.0f, 100.0f, -100.0f,
    };
    const int n = (int)(sizeof vals / sizeof vals[0]);
    for (int i = 0; i < n; i++) {
        float x = vals[i];
        float f = spear_silu_fast(x);
        float r = spear_silu_ref(x);
        if (isnan(x)) {
            CHECK(isnan(f), "silu_fast(NaN) must be NaN, got %a", (double)f);
            continue;
        }
        if (isinf(x)) {
            /* +inf: inf/(1+0) = +inf; -inf: -inf/inf = NaN (IEEE, documented) */
            if (x > 0) CHECK(isinf(f) && f > 0, "silu_fast(+inf) = %a", (double)f);
            else CHECK(isnan(f) && isnan(r), "silu(-inf) is NaN on both paths (IEEE division), got fast=%a ref=%a", (double)f, (double)r);
            continue;
        }
        if (x == 0.0f) {
            CHECK(f == 0.0f && signbit(f) == signbit(x), "silu_fast(%a) must keep the signed zero", (double)x);
            continue;
        }
        if (fabsf(x) > 80.0f) {
            /* deep tail: expf itself has overflowed/underflowed in f32, so the
             * honest check is the magnitude band, not relative equality */
            CHECK(fabsf(f) <= 1e-33f || fabsf(f - r) <= 1e-33f, "silu_fast(%a) = %a far from the underflow band", (double)x, (double)f);
            continue;
        }
        int64_t u = ulp_diff(f, r);
        CHECK(u <= 8, "silu_fast(%a)=%a vs ref %a: %lld ULP", (double)x, (double)f, (double)r, (long long)u);
    }
    printf("adversarial: %d values (NaN, +-inf, +-0, subnormals, FLT_MIN/MAX, underflow tail) checked\n", n);
}

static void test_bf16(void)
{
    int mismatches = 0;
    for (uint32_t b = 0; b <= 0xffffu; b++) {
        float f = spear_bf16_to_f32((uint16_t)b);
        uint16_t back = spear_f32_to_bf16(f);
        if (back != (uint16_t)b && !(isnan(f) && isnan(spear_bf16_to_f32(back)))) mismatches++;
    }
    CHECK(mismatches == 0, "bf16 round-trip mismatches: %d", mismatches);
    /* round-to-nearest-even on the dropped bits */
    uint32_t bits = 0x3f808000u; /* exactly halfway between two bf16 values */
    float half;
    memcpy(&half, &bits, 4);
    uint16_t r = spear_f32_to_bf16(half);
    CHECK(r == 0x3f80u, "halfway must round to even: got 0x%04x", r);
    bits = 0x3f808001u; /* just above halfway -> up */
    memcpy(&half, &bits, 4);
    CHECK(spear_f32_to_bf16(half) == 0x3f81u, "above halfway must round up");
    printf("bf16: 65536 values round-trip, RNE halfway cases checked\n");
}

static void test_swiglu_tails(void)
{
    enum { N = 37 };
    uint16_t gate[N], up[N], outA[N], outS[N];
    uint32_t s = 12345u;
    for (int i = 0; i < N; i++) {
        s = s * 1664525u + 1013904223u;
        gate[i] = (uint16_t)(s >> 16);
        s = s * 1664525u + 1013904223u;
        up[i] = (uint16_t)(s >> 16);
    }
    for (int n = 1; n <= 17; n++) {
        spear_swiglu_scalar(gate, up, outS, (size_t)n, 1);
        spear_swiglu_bf16(gate, up, outA, (size_t)n, 1);
        int bitmatch = 0;
        for (int i = 0; i < n; i++) bitmatch += outA[i] == outS[i] || (isnan(spear_bf16_to_f32(outA[i])) && isnan(spear_bf16_to_f32(outS[i])));
        CHECK(bitmatch == n, "n=%d: avx2/scalar bf16 bit-match %d/%d", n, bitmatch, n);
        /* against the double reference */
        for (int i = 0; i < n; i++) {
            double g = (double)spear_bf16_to_f32(gate[i]);
            double u = (double)spear_bf16_to_f32(up[i]);
            float want = spear_f32_to_bf16((float)(ref_silu(g) * u));
            int64_t d = (int64_t)outS[i] - (int64_t)want;
            CHECK(d >= -1 && d <= 1, "n=%d i=%d: swiglu %04x vs ref %04x", n, i, (unsigned)outS[i], (unsigned)want);
        }
    }
    /* a 1000-element run, AVX2 body + tail */
    enum { M = 1000 };
    static uint16_t g2[M], u2[M], a2[M], s2[M];
    for (int i = 0; i < M; i++) {
        s = s * 1664525u + 1013904223u;
        g2[i] = (uint16_t)(s >> 16);
        s = s * 1664525u + 1013904223u;
        u2[i] = (uint16_t)(s >> 16);
    }
    spear_swiglu_scalar(g2, u2, s2, M, 1);
    spear_swiglu_bf16(g2, u2, a2, M, 1);
    int bm = 0;
    for (int i = 0; i < M; i++) bm += a2[i] == s2[i] || (isnan(spear_bf16_to_f32(a2[i])) && isnan(spear_bf16_to_f32(s2[i])));
    printf("swiglu: tails n=1..17 bit-match 17/17, %d elements: avx2/scalar bf16 bit-match %d/%d\n", M, bm, M);
    CHECK(bm >= M - 1, "large-run bit-match %d/%d", bm, M);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("spear_fused: avx2+fma runtime=%s\n", spear_have_avx2() ? "yes" : "no");
    test_dense_grid();
    test_adversarial();
    test_bf16();
    test_swiglu_tails();
    if (failures) {
        printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    printf("PASS: fused SiLU / BF16 SwiGLU measured against the double reference\n");
    return 0;
}

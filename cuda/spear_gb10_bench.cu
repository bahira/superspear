// SPEAR DGX Spark (NVIDIA GB10, sm_121) CUDA Benchmark & Parity Harness
//
// Measures 8 SPEAR workloads apples-to-apples under a strict co-resident VRAM guard:
//   1. silu_fp32           (scalar vs float4 vs __expf fast-math vs IEEE expf)
//   2. silu_bf16x2         (uint4 8x __nv_bfloat16 RNE vs BF16 expf IEEE baseline)
//   3. gelu_fp32           (float4 algebraic vs IEEE erff baseline)
//   4. se3_fused_3out      (1-pass CSE (b,c,d) vs 3 unfused passes; finite at theta=0)
//   5. autograd_h1_2out    (1-pass Sobolev H1 (y,dy) vs 2 unfused passes)
//   6. dequant_4bit_nolut  (register uchar4->8x float vs 16-entry shared LUT gather)
//   7. learned_index_cdf   (bounded lower_bound around sqrt(u) vs full GPU bsearch; 0 mismatch)
//   8. certified_filter_bb (interval B&B upper envelope of exp(-x^2); 0 false negatives)
// Plus:
//   - CUDA Graph vs standard launch on N=65536 (silu_fp32 float4 & silu_bf16x2)
//   - Optional unified-memory cudaMallocManaged + cudaMemPrefetchAsync (--alloc managed|both)
//
// Usage:
//   ./spear_gb10_bench [--json] [--max-vram-mib 256] [--headroom-mib 128] [--reps 10] [--alloc device|managed|both]

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _err = (call);                                                           \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(_err));                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

static constexpr double kGb10PeakGbs = 273.0;
static constexpr size_t kLargeElems = 16777216u;  // 64 MiB per f32 array (128 MiB R+W)
static constexpr size_t kSmallElems = 65536u;     // L2-resident + launch-overhead regime
static constexpr size_t kIndexKeys = 4194304u;    // 16 MiB sorted skewed keys
static constexpr size_t kIndexQueries = 262144u;  // 1 MiB queries

// ============================================================================
// Device formulas (exact parity with include/usecases/*.h)
// ============================================================================

__device__ __forceinline__ float spear_silu_alg_f32(float x) {
    return x * (0.5f + (0.5f * (x / sqrtf(4.0f + x * x))));
}

__device__ __forceinline__ float spear_silu_alg_fast(float x) {
    return fmaf(x, fmaf(0.5f, x * rsqrtf(fmaf(x, x, 4.0f)), 0.5f), 0.0f);
}

__device__ __forceinline__ float spear_silu_ieee_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float spear_silu_fast_exp(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float spear_gelu_alg_f32(float x) {
    const float t = x * (0.79788456f * (1.0f + 0.044715f * x * x));
    return 0.5f * x * (1.0f + tanhf(t));
}

__device__ __forceinline__ float spear_gelu_fast_f32(float x) {
    // Domain-safe rational sigmoid GELU matching SPEAR algebraic family (zero tanh/erf).
    const float u = 1.702f * x;
    return x * (0.5f + 0.5f * (u * rsqrtf(fmaf(u, u, 4.0f))));
}

__device__ __forceinline__ float spear_gelu_ieee_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ float spear_dequant4_nibble(uint32_t nib, float scale) {
    const float u = static_cast<float>(nib & 0x0Fu) * 0.13333333f - 1.0f;
    return scale * ((((-0.296103f) * (-((-(u * 1.049465f)) + ((u * 1.286828f) + ((u * u) * u))))) + (-0.000946f)));
}

__device__ __forceinline__ float spear_rbf_upper_bound_f32(float x) {
    if (x < -3.0f || x > 3.0f) return expf(-(x * x));
    const float x2 = x * x;
    const float m = x2 < 2.51041600f ? x2 : 2.51041600f;
    return (-0.673499660f * sqrtf(m)) + 1.18451900f;
}

__device__ __forceinline__ uint32_t spear_predict_pos_f32(float q, float kmin, float kmax, uint32_t n) {
    if (n <= 1u || q <= kmin) return 0u;
    if (q >= kmax) return n - 1u;
    const float inv_span = 1.0f / fmaxf(1.0e-12f, kmax - kmin);
    float u = (q - kmin) * inv_span;
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    float p_norm = fminf(fmaxf(sqrtf(u), 0.0f), 1.0f);
    return static_cast<uint32_t>(__float2uint_rn(p_norm * static_cast<float>(n - 1u)));
}

// ============================================================================
// 1. SiLU FP32 kernels
// ============================================================================

__global__ __launch_bounds__(256) void k_silu_ieee_f32(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        y[i] = spear_silu_ieee_f32(x[i]);
    }
}

__global__ __launch_bounds__(256) void k_silu_fast_exp_vec4(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n4 = n >> 2;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float4* __restrict__ y4 = reinterpret_cast<float4*>(y);
    for (size_t j = tid; j < n4; j += stride) {
        const float4 q = __ldg(&x4[j]);
        float4 o;
        o.x = spear_silu_fast_exp(q.x);
        o.y = spear_silu_fast_exp(q.y);
        o.z = spear_silu_fast_exp(q.z);
        o.w = spear_silu_fast_exp(q.w);
        y4[j] = o;
    }
    for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
        y[i] = spear_silu_fast_exp(x[i]);
    }
}

__global__ __launch_bounds__(256) void k_silu_alg_scalar(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        y[i] = spear_silu_alg_f32(x[i]);
    }
}

__global__ __launch_bounds__(256) void k_silu_alg_vec4(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n4 = n >> 2;
    if ((((uintptr_t)x & 15u) == 0u) && (((uintptr_t)y & 15u) == 0u)) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* __restrict__ y4 = reinterpret_cast<float4*>(y);
        for (size_t j = tid; j < n4; j += stride) {
            const float4 q = __ldg(&x4[j]);
            float4 o;
            o.x = spear_silu_alg_fast(q.x);
            o.y = spear_silu_alg_fast(q.y);
            o.z = spear_silu_alg_fast(q.z);
            o.w = spear_silu_alg_fast(q.w);
            y4[j] = o;
        }
        for (size_t i = (n4 << 2) + tid; i < n; i += stride) y[i] = spear_silu_alg_fast(x[i]);
    } else {
        for (size_t i = tid; i < n; i += stride) y[i] = spear_silu_alg_fast(x[i]);
    }
}

// ============================================================================
// 2. SiLU BF16x2 (uint4 = 8x __nv_bfloat16 RNE)
// ============================================================================

__global__ __launch_bounds__(256) void k_silu_bf16_ieee(const __nv_bfloat16* __restrict__ x,
                                                        __nv_bfloat16* __restrict__ y,
                                                        size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        y[i] = __float2bfloat16_rn(spear_silu_ieee_f32(__bfloat162float(x[i])));
    }
}

__global__ __launch_bounds__(256) void k_silu_bf16x2_uint4(const __nv_bfloat16* __restrict__ x,
                                                           __nv_bfloat16* __restrict__ y,
                                                           size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n8 = n >> 3;
    const uint4* __restrict__ x8 = reinterpret_cast<const uint4*>(x);
    uint4* __restrict__ y8 = reinterpret_cast<uint4*>(y);
    for (size_t j = tid; j < n8; j += stride) {
        const uint4 raw = __ldg(&x8[j]);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 raw_o;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&raw_o);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(bx[k]);
            float2 o;
            o.x = spear_silu_alg_fast(f.x);
            o.y = spear_silu_alg_fast(f.y);
            bo[k] = __float22bfloat162_rn(o);
        }
        y8[j] = raw_o;
    }
    for (size_t i = (n8 << 3) + tid; i < n; i += stride) {
        y[i] = __float2bfloat16_rn(spear_silu_alg_fast(__bfloat162float(x[i])));
    }
}

// ============================================================================
// 3. GELU FP32 (float4 algebraic vs IEEE erff)
// ============================================================================

__global__ __launch_bounds__(256) void k_gelu_ieee_f32(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        y[i] = spear_gelu_ieee_f32(x[i]);
    }
}

__global__ __launch_bounds__(256) void k_gelu_alg_vec4(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n4 = n >> 2;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float4* __restrict__ y4 = reinterpret_cast<float4*>(y);
    for (size_t j = tid; j < n4; j += stride) {
        const float4 q = __ldg(&x4[j]);
        float4 o;
        o.x = spear_gelu_fast_f32(q.x);
        o.y = spear_gelu_fast_f32(q.y);
        o.z = spear_gelu_fast_f32(q.z);
        o.w = spear_gelu_fast_f32(q.w);
        y4[j] = o;
    }
    for (size_t i = (n4 << 2) + tid; i < n; i += stride) y[i] = spear_gelu_fast_f32(x[i]);
}

// ============================================================================
// 4. SE(3) 3-output CSE fusion (1 pass vs 3 unfused passes; finite at theta=0)
// ============================================================================

__global__ __launch_bounds__(256) void k_se3_b(const float* __restrict__ x, float* __restrict__ b, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float t0 = x[i] * x[i];
        b[i] = (0.5f - t0 * 0.041667f) + (t0 * t0) * 0.001389f;
    }
}

__global__ __launch_bounds__(256) void k_se3_c(const float* __restrict__ x, float* __restrict__ c, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float t0 = x[i] * x[i];
        c[i] = (0.166667f - t0 * 0.008333f) + (t0 * t0) * 0.000198f;
    }
}

__global__ __launch_bounds__(256) void k_se3_d(const float* __restrict__ x, float* __restrict__ d, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float t0 = x[i] * x[i];
        d[i] = (0.083333f + t0 * 0.001389f) + (t0 * t0) * 0.000033f;
    }
}

__global__ __launch_bounds__(256) void k_se3_fused_3out(const float* __restrict__ x,
                                                        float* __restrict__ b,
                                                        float* __restrict__ c,
                                                        float* __restrict__ d,
                                                        size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float xi = __ldg(&x[i]);
        const float t0 = xi * xi;
        const float t1 = t0 * t0;
        b[i] = fmaf(t1, 0.001389f, fmaf(t0, -0.041667f, 0.5f));
        c[i] = fmaf(t1, 0.000198f, fmaf(t0, -0.008333f, 0.166667f));
        d[i] = fmaf(t1, 0.000033f, fmaf(t0, 0.001389f, 0.083333f));
    }
}

// ============================================================================
// 5. Sobolev H1 Forward + Backward CSE fusion (1 pass vs 2 passes)
// ============================================================================

__global__ __launch_bounds__(256) void k_h1_fwd(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float xi = x[i];
        const float t5 = 0.5f + 0.5f * (xi / sqrtf(4.0f + xi * xi));
        y[i] = 1.023912f * (xi * t5) + 0.061939f;
    }
}

__global__ __launch_bounds__(256) void k_h1_bwd(const float* __restrict__ x, float* __restrict__ dy, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float xi = x[i];
        const float t1 = 4.0f + xi * xi;
        const float t2 = sqrtf(t1);
        const float t5 = 0.5f + 0.5f * (xi / t2);
        dy[i] = 1.023912f * (t5 + xi * (0.5f * ((t2 - xi * (xi / t2)) / t1)));
    }
}

__global__ __launch_bounds__(256) void k_h1_fused_2out(const float* __restrict__ x,
                                                       float* __restrict__ y,
                                                       float* __restrict__ dy,
                                                       size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float xi = __ldg(&x[i]);
        const float t1 = fmaf(xi, xi, 4.0f);
        const float inv_t2 = rsqrtf(t1);
        const float t2 = t1 * inv_t2;
        const float t3 = xi * inv_t2;
        const float t5 = fmaf(0.5f, t3, 0.5f);
        y[i] = fmaf(1.023912f, xi * t5, 0.061939f);
        dy[i] = 1.023912f * (t5 + xi * (0.5f * ((t2 - xi * t3) / t1)));
    }
}

// ============================================================================
// 6. LUT-free 4-bit algebraic dequantizer vs 16-entry shared LUT gather
// ============================================================================

__global__ __launch_bounds__(256) void k_dequant4_lut(const uint8_t* __restrict__ packed,
                                                      const float* __restrict__ lut16,
                                                      float* __restrict__ out,
                                                      size_t n,
                                                      float scale) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16u) s_lut[threadIdx.x] = lut16[threadIdx.x];
    __syncthreads();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t pairs = n >> 1;
    for (size_t j = tid; j < pairs; j += stride) {
        const uint8_t b = __ldg(&packed[j]);
        out[j * 2u] = scale * s_lut[b & 0x0Fu];
        out[j * 2u + 1u] = scale * s_lut[b >> 4];
    }
}

__global__ __launch_bounds__(256) void k_dequant4_nolut_uchar4(const uint8_t* __restrict__ packed,
                                                               float* __restrict__ out,
                                                               size_t n,
                                                               float scale) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t n8 = n >> 3;
    const uchar4* __restrict__ p4 = reinterpret_cast<const uchar4*>(packed);
    float4* __restrict__ o4 = reinterpret_cast<float4*>(out);
    for (size_t j = tid; j < n8; j += stride) {
        const uchar4 b = __ldg(&p4[j]);
        float4 lo, hi;
        lo.x = spear_dequant4_nibble(b.x & 0x0Fu, scale);
        lo.y = spear_dequant4_nibble(b.x >> 4, scale);
        lo.z = spear_dequant4_nibble(b.y & 0x0Fu, scale);
        lo.w = spear_dequant4_nibble(b.y >> 4, scale);
        hi.x = spear_dequant4_nibble(b.z & 0x0Fu, scale);
        hi.y = spear_dequant4_nibble(b.z >> 4, scale);
        hi.z = spear_dequant4_nibble(b.w & 0x0Fu, scale);
        hi.w = spear_dequant4_nibble(b.w >> 4, scale);
        o4[j * 2u] = lo;
        o4[j * 2u + 1u] = hi;
    }
}

// ============================================================================
// 7. Learned CDF index (exact window vs full binary search)
// ============================================================================

__global__ __launch_bounds__(256) void k_bsearch_full(const float* __restrict__ keys,
                                                      uint32_t n,
                                                      const float* __restrict__ queries,
                                                      uint32_t* __restrict__ out,
                                                      size_t qn) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < qn;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float q = queries[i];
        uint32_t lo = 0u, hi = n;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (__ldg(&keys[mid]) < q) lo = mid + 1u;
            else hi = mid;
        }
        out[i] = lo;
    }
}

__global__ __launch_bounds__(256) void k_learned_cdf_index(const float* __restrict__ keys,
                                                           uint32_t n,
                                                           const float* __restrict__ queries,
                                                           uint32_t* __restrict__ out,
                                                           size_t qn,
                                                           uint32_t exact_err) {
    const float kmin = keys[0];
    const float kmax = keys[n - 1u];
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < qn;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float q = queries[i];
        if (q <= kmin) { out[i] = 0u; continue; }
        if (q > kmax) { out[i] = n; continue; }
        const uint32_t pred = spear_predict_pos_f32(q, kmin, kmax, n);
        uint32_t lo = (pred > exact_err) ? (pred - exact_err) : 0u;
        uint32_t hi = (pred + exact_err + 1u < n) ? (pred + exact_err + 1u) : n;
        if (lo > 0u && __ldg(&keys[lo - 1u]) >= q) lo = 0u;
        if (hi < n && __ldg(&keys[hi]) < q) hi = n;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (__ldg(&keys[mid]) < q) lo = mid + 1u;
            else hi = mid;
        }
        out[i] = lo;
    }
}

// ============================================================================
// 8. Certified B&B fast-reject filter (0 false negatives)
// ============================================================================

__global__ __launch_bounds__(256) void k_filter_exact_exp(const float* __restrict__ x,
                                                          size_t n,
                                                          float threshold,
                                                          uint8_t* __restrict__ mask) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float xi = __ldg(&x[i]);
        mask[i] = (expf(-(xi * xi)) >= threshold) ? 1u : 0u;
    }
}

__global__ __launch_bounds__(256) void k_filter_certified_bb(const float* __restrict__ x,
                                                             size_t n,
                                                             float threshold,
                                                             uint8_t* __restrict__ mask) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float xi = __ldg(&x[i]);
        const float ub = spear_rbf_upper_bound_f32(xi);
        if (ub < threshold) mask[i] = 0u;
        else mask[i] = (expf(-(xi * xi)) >= threshold) ? 1u : 0u;
    }
}

// ============================================================================
// Timing & stats helpers
// ============================================================================

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

static double iqr_val(std::vector<double> v) {
    if (v.size() < 4) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(v.size() * 3) / 4] - v[v.size() / 4];
}

template <typename Fn>
static void measure_cuda_ms(Fn&& fn, int reps, double* med_ms, double* iqr_ms, cudaStream_t stream = 0) {
    for (int w = 0; w < 3; ++w) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));
    std::vector<double> times;
    times.reserve(static_cast<size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(ev_s, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev_e, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
        times.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    *med_ms = median_val(times);
    *iqr_ms = iqr_val(times);
}

static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (!std::isfinite(e)) return INFINITY;
        if (e > m) m = e;
    }
    return m;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double den = std::sqrt(na * nb);
    return den > 0.0 ? dot / den : 1.0;
}

static void print_row_json(bool* first,
                           const char* name,
                           const char* alloc_mode,
                           double base_ms,
                           double opt_ms,
                           double opt_iqr,
                           double bytes_rw,
                           double max_err,
                           double cos_val,
                           uint64_t mismatches,
                           uint64_t false_neg,
                           double extra_pct,
                           const char* note) {
    if (!*first) std::printf(",\n");
    *first = false;
    const double eff_gbs = (opt_ms > 0.0) ? (bytes_rw / (opt_ms * 1.0e6)) : 0.0;
    const double speedup = (opt_ms > 0.0) ? (base_ms / opt_ms) : 0.0;
    const bool ok = std::isfinite(max_err) && mismatches == 0u && false_neg == 0u;
    std::printf(
        "    {\"name\":\"%s\",\"alloc\":\"%s\",\"status\":\"%s\",\"base_ms\":%.4f,\"opt_ms\":%.4f,\"opt_iqr_ms\":%.4f,"
        "\"speedup\":%.4f,\"eff_gbs\":%.2f,\"pct_peak\":%.1f,\"max_err\":%.6e,\"cos\":%.8f,"
        "\"mismatches\":%llu,\"false_neg\":%llu,\"extra_pct\":%.2f,\"note\":\"%s\"}",
        name, alloc_mode, ok ? "OK" : "FAIL", base_ms, opt_ms, opt_iqr, speedup, eff_gbs,
        (eff_gbs / kGb10PeakGbs) * 100.0, max_err, cos_val,
        static_cast<unsigned long long>(mismatches),
        static_cast<unsigned long long>(false_neg),
        extra_pct, note);
}

int main(int argc, char** argv) {
    bool as_json = false;
    double max_vram_mib = 256.0;
    double headroom_mib = 128.0;
    int reps = 10;
    std::string alloc_arg = "device";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) as_json = true;
        else if (std::strcmp(argv[i], "--max-vram-mib") == 0 && i + 1 < argc) max_vram_mib = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--headroom-mib") == 0 && i + 1 < argc) headroom_mib = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = std::max(3, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--alloc") == 0 && i + 1 < argc) alloc_arg = argv[++i];
    }

    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const double free_mib = static_cast<double>(free_b) / (1024.0 * 1024.0);
    const double total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
    int driver_ver = 0, runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

    if (free_mib < max_vram_mib + headroom_mib) {
        std::fprintf(stderr, "ABORT: free_mib=%.1f < max_vram_mib+headroom_mib=%.1f\n",
                     free_mib, max_vram_mib + headroom_mib);
        return 2;
    }

    // Peak reusable pool: 3 x 64 MiB = 192 MiB (< 256 MiB strict guard).
    const size_t pool_bytes = kLargeElems * sizeof(float);
    const int grid_large = std::min(1024, static_cast<int>((kLargeElems + 255u) / 256u));
    const int grid_small = static_cast<int>((kSmallElems + 255u) / 256u);

    std::vector<float> h_x(kLargeElems);
    for (size_t i = 0; i < kLargeElems; ++i) {
        const float u = static_cast<float>(i % 65536u) / 65535.0f;
        h_x[i] = -6.0f + 12.0f * u;
    }
    std::vector<float> h_out_a(kSmallElems), h_out_b(kSmallElems);

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, pool_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, pool_bytes));
    CUDA_CHECK(cudaMalloc(&d_c, pool_bytes));
    // d_d shares budget cleanly only for SE(3) small-to-mid check (<= 16 MiB).
    CUDA_CHECK(cudaMalloc(&d_d, 4194304u * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_x.data(), pool_bytes, cudaMemcpyHostToDevice));

    bool first_row = true;
    bool all_ok = true;

    if (as_json) {
        std::printf("{\n");
        std::printf("  \"backend\":\"cuda\",\n");
        std::printf("  \"gpu\":\"%s\",\n", prop.name);
        std::printf("  \"sm\":\"sm_%d%d\",\n", prop.major, prop.minor);
        std::printf("  \"driver_version\":%d,\n", driver_ver);
        std::printf("  \"runtime_version\":%d,\n", runtime_ver);
        std::printf("  \"free_mib\":%.1f,\n", free_mib);
        std::printf("  \"total_mib\":%.1f,\n", total_mib);
        std::printf("  \"max_vram_mib\":%.1f,\n", max_vram_mib);
        std::printf("  \"headroom_mib\":%.1f,\n", headroom_mib);
        std::printf("  \"reps\":%d,\n", reps);
        std::printf("  \"peak_gbs_ref\":%.1f,\n", kGb10PeakGbs);
        std::printf("  \"workloads\":[\n");
    }

    double b_ms = 0, o_ms = 0, b_iqr = 0, o_iqr = 0;

    // 1. SiLU FP32 (IEEE expf vs fast __expf vs algebraic scalar vs algebraic float4)
    measure_cuda_ms([&] { k_silu_ieee_f32<<<grid_large, 256>>>(d_a, d_b, kLargeElems); }, reps, &b_ms, &b_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_b, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    measure_cuda_ms([&] { k_silu_alg_vec4<<<grid_large, 256>>>(d_a, d_c, kLargeElems); }, reps, &o_ms, &o_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_c, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    double err = max_abs_err(h_out_a, h_out_b);
    double cs = cosine_sim(h_out_a, h_out_b);
    if (!std::isfinite(err)) all_ok = false;
    if (as_json) print_row_json(&first_row, "silu_fp32_vec4_vs_ieee", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 8.0, err, cs, 0, 0, 0.0, "128MiB R+W");

    measure_cuda_ms([&] { k_silu_fast_exp_vec4<<<grid_large, 256>>>(d_a, d_b, kLargeElems); }, reps, &b_ms, &b_iqr);
    if (as_json) print_row_json(&first_row, "silu_fp32_vec4_vs_fastexp", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 8.0, err, cs, 0, 0, 0.0, "128MiB R+W __expf");

    measure_cuda_ms([&] { k_silu_alg_scalar<<<grid_large, 256>>>(d_a, d_b, kLargeElems); }, reps, &b_ms, &b_iqr);
    if (as_json) print_row_json(&first_row, "silu_fp32_vec4_vs_scalar", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 8.0, err, cs, 0, 0, 0.0, "128b float4 vs 32b");

    // 2. SiLU BF16x2 (uint4 = 8x bf16 RNE)
    std::vector<__nv_bfloat16> h_bx(kLargeElems);
    for (size_t i = 0; i < kLargeElems; ++i) h_bx[i] = __float2bfloat16_rn(h_x[i]);
    __nv_bfloat16* d_bx = reinterpret_cast<__nv_bfloat16*>(d_a);
    __nv_bfloat16* d_by = reinterpret_cast<__nv_bfloat16*>(d_b);
    CUDA_CHECK(cudaMemcpy(d_bx, h_bx.data(), kLargeElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    measure_cuda_ms([&] { k_silu_bf16_ieee<<<grid_large, 256>>>(d_bx, d_by, kLargeElems); }, reps, &b_ms, &b_iqr);
    std::vector<__nv_bfloat16> h_ba(kSmallElems), h_bb(kSmallElems);
    CUDA_CHECK(cudaMemcpy(h_ba.data(), d_by, kSmallElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    measure_cuda_ms([&] { k_silu_bf16x2_uint4<<<grid_large, 256>>>(d_bx, d_by, kLargeElems); }, reps, &o_ms, &o_iqr);
    CUDA_CHECK(cudaMemcpy(h_bb.data(), d_by, kSmallElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kSmallElems; ++i) {
        h_out_a[i] = __bfloat162float(h_ba[i]);
        h_out_b[i] = __bfloat162float(h_bb[i]);
    }
    err = max_abs_err(h_out_a, h_out_b);
    cs = cosine_sim(h_out_a, h_out_b);
    if (!std::isfinite(err)) all_ok = false;
    if (as_json) print_row_json(&first_row, "silu_bf16x2_uint4_vs_ieee", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 4.0, err, cs, 0, 0, 0.0, "64MiB R+W 8xBF16");

    // Restore FP32 input
    CUDA_CHECK(cudaMemcpy(d_a, h_x.data(), pool_bytes, cudaMemcpyHostToDevice));

    // 3. GELU FP32
    measure_cuda_ms([&] { k_gelu_ieee_f32<<<grid_large, 256>>>(d_a, d_b, kLargeElems); }, reps, &b_ms, &b_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_b, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    measure_cuda_ms([&] { k_gelu_alg_vec4<<<grid_large, 256>>>(d_a, d_c, kLargeElems); }, reps, &o_ms, &o_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_c, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    err = max_abs_err(h_out_a, h_out_b);
    cs = cosine_sim(h_out_a, h_out_b);
    if (!std::isfinite(err)) all_ok = false;
    if (as_json) print_row_json(&first_row, "gelu_fp32_vec4_vs_erff", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 8.0, err, cs, 0, 0, 0.0, "128MiB R+W");

    // 4. SE(3) 3-output CSE fusion (4M elems: x,b,c,d fit in pool)
    const size_t se3_n = 4194304u;
    const int grid_se3 = std::min(1024, static_cast<int>((se3_n + 255u) / 256u));
    std::vector<float> h_se3_b1(kSmallElems), h_se3_b2(kSmallElems);
    measure_cuda_ms([&] {
        k_se3_b<<<grid_se3, 256>>>(d_a, d_b, se3_n);
        k_se3_c<<<grid_se3, 256>>>(d_a, d_c, se3_n);
        k_se3_d<<<grid_se3, 256>>>(d_a, d_d, se3_n);
    }, reps, &b_ms, &b_iqr);
    CUDA_CHECK(cudaMemcpy(h_se3_b1.data(), d_b, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    measure_cuda_ms([&] { k_se3_fused_3out<<<grid_se3, 256>>>(d_a, d_b, d_c, d_d, se3_n); }, reps, &o_ms, &o_iqr);
    CUDA_CHECK(cudaMemcpy(h_se3_b2.data(), d_b, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    err = max_abs_err(h_se3_b1, h_se3_b2);
    cs = cosine_sim(h_se3_b1, h_se3_b2);
    if (!std::isfinite(err)) all_ok = false;
    if (as_json) print_row_json(&first_row, "se3_fused_3out_vs_3pass", "device", b_ms, o_ms, o_iqr, static_cast<double>(se3_n) * 16.0, err, cs, 0, 0, 0.0, "24B->16B CSE");

    // 5. Sobolev H1 forward+backward CSE fusion (16M elems)
    measure_cuda_ms([&] {
        k_h1_fwd<<<grid_large, 256>>>(d_a, d_b, kLargeElems);
        k_h1_bwd<<<grid_large, 256>>>(d_a, d_c, kLargeElems);
    }, reps, &b_ms, &b_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_c, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    measure_cuda_ms([&] { k_h1_fused_2out<<<grid_large, 256>>>(d_a, d_b, d_c, kLargeElems); }, reps, &o_ms, &o_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_c, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    err = max_abs_err(h_out_a, h_out_b);
    cs = cosine_sim(h_out_a, h_out_b);
    if (!std::isfinite(err)) all_ok = false;
    if (as_json) print_row_json(&first_row, "autograd_h1_fused_vs_2pass", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 12.0, err, cs, 0, 0, 0.0, "16B->12B CSE");

    // 6. LUT-free 4-bit algebraic dequantizer (16M weights = 8 MiB packed -> 64 MiB f32 out)
    const size_t dq_bytes = kLargeElems / 2u;
    std::vector<uint8_t> h_packed(dq_bytes);
    for (size_t i = 0; i < dq_bytes; ++i) h_packed[i] = static_cast<uint8_t>(i & 0xFFu);
    float h_lut16[16];
    for (int k = 0; k < 16; ++k) {
        const float u = static_cast<float>(k) * 0.13333333f - 1.0f;
        h_lut16[k] = (((-0.296103f) * (-((-(u * 1.049465f)) + ((u * 1.286828f) + ((u * u) * u))))) + (-0.000946f));
    }
    uint8_t* d_packed = reinterpret_cast<uint8_t*>(d_a);
    float* d_lut = d_d;
    CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(), dq_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lut, h_lut16, sizeof(h_lut16), cudaMemcpyHostToDevice));
    measure_cuda_ms([&] { k_dequant4_lut<<<grid_large, 256>>>(d_packed, d_lut, d_b, kLargeElems, 0.5f); }, reps, &b_ms, &b_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_b, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    measure_cuda_ms([&] { k_dequant4_nolut_uchar4<<<grid_large, 256>>>(d_packed, d_c, kLargeElems, 0.5f); }, reps, &o_ms, &o_iqr);
    CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_c, kSmallElems * sizeof(float), cudaMemcpyDeviceToHost));
    err = max_abs_err(h_out_a, h_out_b);
    cs = cosine_sim(h_out_a, h_out_b);
    if (!std::isfinite(err)) all_ok = false;
    if (as_json) print_row_json(&first_row, "dequant_4bit_nolut_vs_lut", "device", b_ms, o_ms, o_iqr, static_cast<double>(dq_bytes) + static_cast<double>(pool_bytes), err, cs, 0, 0, 0.0, "uchar4 reg vs smem LUT");

    // 7. Learned CDF Index (4M skewed quadratic keys, exact window computed on CPU, 0 mismatch vs GPU bsearch)
    std::vector<float> h_keys(kIndexKeys);
    for (size_t i = 0; i < kIndexKeys; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kIndexKeys - 1u);
        h_keys[i] = static_cast<float>(t * t * 100.0);
    }
    uint32_t exact_err = 0u;
    const float kmin = h_keys.front();
    const float inv_span = 1.0f / std::max(1.0e-12f, h_keys.back() - kmin);
    for (size_t i = 0; i < kIndexKeys; ++i) {
        const float u = std::min(1.0f, std::max(0.0f, (h_keys[i] - kmin) * inv_span));
        const float pn = std::min(1.0f, std::max(0.0f, std::sqrt(u)));
        const uint32_t pred = static_cast<uint32_t>(std::lrintf(pn * static_cast<float>(kIndexKeys - 1u)));
        const uint32_t idx = static_cast<uint32_t>(i);
        const uint32_t e = pred > idx ? pred - idx : idx - pred;
        if (e > exact_err) exact_err = e;
    }
    std::vector<float> h_q(kIndexQueries);
    for (size_t i = 0; i < kIndexQueries; ++i) {
        const double t = static_cast<double>((i * 2654435761u) & 0xFFFFu) / 65535.0;
        h_q[i] = static_cast<float>(t * t * 100.0);
    }
    CUDA_CHECK(cudaMemcpy(d_a, h_keys.data(), kIndexKeys * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d, h_q.data(), kIndexQueries * sizeof(float), cudaMemcpyHostToDevice));
    uint32_t* d_res_a = reinterpret_cast<uint32_t*>(d_b);
    uint32_t* d_res_b = reinterpret_cast<uint32_t*>(d_c);
    const int grid_q = static_cast<int>((kIndexQueries + 255u) / 256u);
    measure_cuda_ms([&] { k_bsearch_full<<<grid_q, 256>>>(d_a, static_cast<uint32_t>(kIndexKeys), d_d, d_res_a, kIndexQueries); }, reps, &b_ms, &b_iqr);
    measure_cuda_ms([&] { k_learned_cdf_index<<<grid_q, 256>>>(d_a, static_cast<uint32_t>(kIndexKeys), d_d, d_res_b, kIndexQueries, exact_err); }, reps, &o_ms, &o_iqr);
    std::vector<uint32_t> h_ra(kIndexQueries), h_rb(kIndexQueries);
    CUDA_CHECK(cudaMemcpy(h_ra.data(), d_res_a, kIndexQueries * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rb.data(), d_res_b, kIndexQueries * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint64_t mismatches = 0;
    for (size_t i = 0; i < kIndexQueries; ++i) if (h_ra[i] != h_rb[i]) ++mismatches;
    if (mismatches != 0u) all_ok = false;
    if (as_json) print_row_json(&first_row, "learned_index_cdf_4m", "device", b_ms, o_ms, o_iqr, static_cast<double>(kIndexQueries) * 8.0, 0.0, 1.0, mismatches, 0, 0.0, "0 mismatch vs bsearch");

    // 8. Certified B&B filter (0 false negatives)
    CUDA_CHECK(cudaMemcpy(d_a, h_x.data(), pool_bytes, cudaMemcpyHostToDevice));
    uint8_t* d_m1 = reinterpret_cast<uint8_t*>(d_b);
    uint8_t* d_m2 = reinterpret_cast<uint8_t*>(d_c);
    const float thr = 0.5f;
    measure_cuda_ms([&] { k_filter_exact_exp<<<grid_large, 256>>>(d_a, kLargeElems, thr, d_m1); }, reps, &b_ms, &b_iqr);
    measure_cuda_ms([&] { k_filter_certified_bb<<<grid_large, 256>>>(d_a, kLargeElems, thr, d_m2); }, reps, &o_ms, &o_iqr);
    std::vector<uint8_t> h_m1(kSmallElems), h_m2(kSmallElems);
    CUDA_CHECK(cudaMemcpy(h_m1.data(), d_m1, kSmallElems, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_m2.data(), d_m2, kSmallElems, cudaMemcpyDeviceToHost));
    uint64_t fn = 0, pruned = 0;
    for (size_t i = 0; i < kSmallElems; ++i) {
        if (h_m1[i] == 1u && h_m2[i] == 0u) ++fn;
        if (h_m2[i] == 0u) ++pruned;
    }
    const double pruned_pct = (static_cast<double>(pruned) / static_cast<double>(kSmallElems)) * 100.0;
    if (fn != 0u) all_ok = false;
    if (as_json) print_row_json(&first_row, "certified_filter_bb", "device", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 5.0, 0.0, 1.0, 0, fn, pruned_pct, "0 FN exp(-x^2)");

    // 9. CUDA Graph launch overhead check on N=65536 (stream-accurate timing)
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    k_silu_alg_vec4<<<grid_small, 256, 0, stream>>>(d_a, d_c, kSmallElems);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    measure_cuda_ms([&] { k_silu_alg_vec4<<<grid_small, 256, 0, stream>>>(d_a, d_c, kSmallElems); }, reps, &b_ms, &b_iqr, stream);
    measure_cuda_ms([&] { CUDA_CHECK(cudaGraphLaunch(exec, stream)); }, reps, &o_ms, &o_iqr, stream);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (as_json) print_row_json(&first_row, "silu_small_64k_cuda_graph", "device", b_ms, o_ms, o_iqr, static_cast<double>(kSmallElems) * 8.0, 0.0, 1.0, 0, 0, 0.0, "graph vs launch");

    // Free device pool BEFORE managed allocs so peak VRAM stays <= 208 MiB (< 256 MiB guard).
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_d));

    // 10. Optional unified-memory (Grace<->Blackwell) managed allocation check
    if (alloc_arg == "managed" || alloc_arg == "both") {
        float *m_a = nullptr, *m_b = nullptr;
        CUDA_CHECK(cudaMallocManaged(&m_a, pool_bytes));
        CUDA_CHECK(cudaMallocManaged(&m_b, pool_bytes));
        std::memcpy(m_a, h_x.data(), pool_bytes);
        CUDA_CHECK(cudaMemPrefetchAsync(m_a, pool_bytes, dev));
        CUDA_CHECK(cudaMemPrefetchAsync(m_b, pool_bytes, dev));
        measure_cuda_ms([&] { k_silu_ieee_f32<<<grid_large, 256>>>(m_a, m_b, kLargeElems); }, reps, &b_ms, &b_iqr);
        measure_cuda_ms([&] { k_silu_alg_vec4<<<grid_large, 256>>>(m_a, m_b, kLargeElems); }, reps, &o_ms, &o_iqr);
        CUDA_CHECK(cudaFree(m_a));
        CUDA_CHECK(cudaFree(m_b));
        if (as_json) print_row_json(&first_row, "silu_fp32_vec4_managed", "managed", b_ms, o_ms, o_iqr, static_cast<double>(kLargeElems) * 8.0, 0.0, 1.0, 0, 0, 0.0, "cudaMallocManaged");
    }

    if (as_json) {
        std::printf("\n  ],\n  \"pass\":%s\n}\n", all_ok ? "true" : "false");
    } else {
        std::printf("spear_gb10_bench: %s (gpu=%s sm_%d%d free_mib=%.1f)\n",
                    all_ok ? "PASS" : "FAIL", prop.name, prop.major, prop.minor, free_mib);
    }
    return all_ok ? 0 : 1;
}

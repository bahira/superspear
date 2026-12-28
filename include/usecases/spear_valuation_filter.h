/*
 * spear_valuation_filter.h — Zero-Multiplication Dyadic Valuation-Window Pre-Filter
 *
 * Drop-in companion to spear_certified_filter.h (MIT License, pure C99).
 * Certifies exp(-x^2) >= threshold with 0 false negatives using ONLY integer
 * bit extraction & comparison (0 FP mul, 0 sqrtf, 0 expf per element).
 *
 *   exact_bit_mode = 0 : pure 8-bit dyadic exponent window ((u >> 23) >= e_cut)
 *   exact_bit_mode = 1 : exact IEEE-754 monotonic bit-order valuation (u > u_cut)
 */
#ifndef SPEAR_USECASE_VALUATION_FILTER_H
#define SPEAR_USECASE_VALUATION_FILTER_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline void spear_valuation_window_reject_f32(
    const float *x,
    size_t n,
    float threshold,
    int exact_bit_mode,
    uint8_t *keep_mask,
    size_t *pruned_out)
{
    if (!x || !keep_mask || n == 0u) {
        if (pruned_out) *pruned_out = 0u;
        return;
    }
    if (threshold <= 0.0f) {
        memset(keep_mask, 1, n);
        if (pruned_out) *pruned_out = 0u;
        return;
    }
    size_t pruned = 0u;
    if (threshold > 1.0f) {
        for (size_t i = 0u; i < n; ++i) {
            uint32_t u;
            memcpy(&u, &x[i], 4u);
            u &= 0x7FFFFFFFu;
            uint8_t keep = (uint8_t)(u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
        if (pruned_out) *pruned_out = pruned;
        return;
    }
    if (threshold == 1.0f) {
        for (size_t i = 0u; i < n; ++i) {
            uint32_t u;
            memcpy(&u, &x[i], 4u);
            u &= 0x7FFFFFFFu;
            uint8_t keep = (uint8_t)(u == 0u || u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
        if (pruned_out) *pruned_out = pruned;
        return;
    }

    double xt = sqrt(-log((double)threshold));
    float xf = nextafterf((float)xt, HUGE_VALF);
    uint32_t u_cut = 0u;
    memcpy(&u_cut, &xf, 4u);
    u_cut &= 0x7FFFFFFFu;

    if (!exact_bit_mode) {
        uint32_t e_cut = ((u_cut >> 23) & 0xFFu) + 1u;
        if (e_cut > 0xFFu) e_cut = 0xFFu;
        for (size_t i = 0u; i < n; ++i) {
            uint32_t u;
            memcpy(&u, &x[i], 4u);
            u &= 0x7FFFFFFFu;
            uint32_t e = u >> 23;
            uint8_t keep = (uint8_t)(e < e_cut || u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
    } else {
        for (size_t i = 0u; i < n; ++i) {
            uint32_t u;
            memcpy(&u, &x[i], 4u);
            u &= 0x7FFFFFFFu;
            uint8_t keep = (uint8_t)(u <= u_cut || u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
    }
    if (pruned_out) *pruned_out = pruned;
}

#endif /* SPEAR_USECASE_VALUATION_FILTER_H */

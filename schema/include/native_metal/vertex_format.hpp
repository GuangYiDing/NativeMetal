// SPDX-License-Identifier: BSD-2-Clause-Patent
// What the formats of vertex data are made of, by the numbers of MTLVertexFormat, which are those of MTLAttributeFormat too. For
// the places that read vertex data without the hardware's vertex fetch: patches (nm_tess.h) and the [[stage_in]] of a kernel
// (air_stage_in.hpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nm_vertex {

enum Kind : uint8_t { kNoFormat, kU8, kS8, kU16, kS16, kU32, kS32, kF16, kF32, kS1010102, kU1010102, kRG11B10, kRGB9E5 };
struct Format {
    Kind kind = kNoFormat;
    uint8_t lanes = 0;
    bool normalized = false;
    bool bgra = false;
    constexpr uint32_t bytes() const {
        switch (kind) {
            case kNoFormat: return 0;
            case kU8: case kS8: return lanes;
            case kU16: case kS16: case kF16: return 2u * lanes;
            case kU32: case kS32: case kF32: return 4u * lanes;
            default: return 4;
        }
    }
    constexpr bool integers() const { return !normalized && kind >= kU8 && kind <= kS32; }
};

constexpr Format vertex_format(uint32_t f) {
    constexpr struct { uint8_t first; Kind kind; bool normalized; } k234[] = {
        {1, kU8, false}, {4, kS8, false}, {7, kU8, true}, {10, kS8, true}, {13, kU16, false}, {16, kS16, false}, {19, kU16, true},
        {22, kS16, true}, {25, kF16, false}};
    constexpr struct { uint8_t first; Kind kind; } k1234[] = {{28, kF32}, {32, kS32}, {36, kU32}};
    constexpr struct { Kind kind; bool normalized; } k1[] = {
        {kU8, false}, {kS8, false}, {kU8, true}, {kS8, true}, {kU16, false}, {kS16, false}, {kU16, true}, {kS16, true}, {kF16, false}};
    for (const auto &r : k234)
        if (f >= r.first && f < r.first + 3u) return {r.kind, (uint8_t)(f - r.first + 2u), r.normalized, false};
    for (const auto &r : k1234)
        if (f >= r.first && f < r.first + 4u) return {r.kind, (uint8_t)(f - r.first + 1u), false, false};
    if (f >= 45u && f <= 53u) return {k1[f - 45u].kind, 1, k1[f - 45u].normalized, false};
    switch (f) {
        case 40: return {kS1010102, 4, true, false};
        case 41: return {kU1010102, 4, true, false};
        case 42: return {kU8, 4, true, true};
        case 54: return {kRG11B10, 3, false, false};
        case 55: return {kRGB9E5, 3, false, false};
        default: return {};
    }
}

// ---- Reading on the CPU

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exponent = (h >> 10) & 31u, mantissa = h & 0x3ffu;
    uint32_t bits;
    if (exponent == 31u) bits = sign | 0x7f800000u | mantissa << 13;
    else if (exponent) bits = sign | (exponent + 112u) << 23 | mantissa << 13;
    else {
        const float f = std::ldexp((float)mantissa, -24);
        return sign ? -f : f;
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
// An unsigned float with 5 bits of exponent.
inline float small_float(uint32_t v, uint32_t mantissa_bits) {
    return half_to_float((uint16_t)((v >> mantissa_bits) << 10 | (v & ((1u << mantissa_bits) - 1u)) << (10u - mantissa_bits)));
}
// The attribute as the shader gets it: four words, floats or (with `floats` off) the integers. Missing lanes are 0, 0, 0, 1.
inline void fetch(const Format &f, const uint8_t *p, bool floats, uint32_t out[4]) {
    double value[4] = {0, 0, 0, 1};
    uint32_t word = 0;
    if (f.bytes() == 4u) memcpy(&word, p, 4);
    auto snorm = [](int32_t v, int32_t most) { return std::max((double)v / most, -1.0); };
    for (uint32_t i = 0; i < f.lanes; ++i) {
        double &v = value[f.bgra && i < 3u ? 2u - i : i];
        switch (f.kind) {
            case kU8: v = f.normalized ? p[i] / 255.0 : p[i]; break;
            case kS8: v = f.normalized ? snorm((int8_t)p[i], 127) : (int8_t)p[i]; break;
            case kU16: { uint16_t x; memcpy(&x, p + 2u * i, 2); v = f.normalized ? x / 65535.0 : x; break; }
            case kS16: { int16_t x; memcpy(&x, p + 2u * i, 2); v = f.normalized ? snorm(x, 32767) : x; break; }
            case kU32: { uint32_t x; memcpy(&x, p + 4u * i, 4); v = x; break; }
            case kS32: { int32_t x; memcpy(&x, p + 4u * i, 4); v = x; break; }
            case kF16: { uint16_t x; memcpy(&x, p + 2u * i, 2); v = half_to_float(x); break; }
            case kF32: { float x; memcpy(&x, p + 4u * i, 4); v = x; break; }
            case kU1010102: v = i < 3u ? ((word >> (10u * i)) & 1023u) / 1023.0 : (word >> 30) / 3.0; break;
            case kS1010102: v = i < 3u ? snorm((int32_t)(word << (22u - 10u * i)) >> 22, 511) : snorm((int32_t)word >> 30, 1); break;
            case kRG11B10: v = i < 2u ? small_float((word >> (11u * i)) & 2047u, 6) : small_float(word >> 22, 5); break;
            case kRGB9E5: v = std::ldexp((double)((word >> (9u * i)) & 511u), (int)(word >> 27) - 24); break;
            case kNoFormat: break;
        }
    }
    for (uint32_t i = 0; i < 4u; ++i) {
        if (floats || !f.integers()) {
            const float x = (float)value[i];
            memcpy(&out[i], &x, 4);
        } else {
            out[i] = (uint32_t)(int64_t)value[i];
        }
    }
}

} // namespace nm_vertex

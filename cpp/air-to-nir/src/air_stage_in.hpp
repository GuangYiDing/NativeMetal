// SPDX-License-Identifier: BSD-2-Clause-Patent
// [[stage_in]] of a kernel. Compute has no vertex fetch, so the kernel itself reads its attributes from the buffers that the
// pipeline's MTLStageInputOutputDescriptor names (NmAirStageIn) and converts them.
//
// Which element a thread reads: 0 with a constant step, else the x (or y) of its position in the grid, divided by the step rate,
// looked up in the index buffer with an indexed step, plus the x (or y) of the stage-in region's origin. That the origin is added,
// and only after the look-up, follows from what MoltenVK (MVKCmdDraw.mm) sets as origin: first vertex and first instance, or the
// vertex offset of an indexed draw.
#pragma once

#include "air_to_nir_internal.hpp"
// Relative, so that nothing that builds this directory needs another include path.
#include "../../../schema/include/native_metal/vertex_format.hpp"

#include <algorithm>
#include <cstdint>

namespace nm::air {

// What a step function (MTLStepFunction) means for a kernel.
struct StageInStep {
    bool valid = true;
    bool constant = false;
    bool y = false;
    bool indexed = false;
};
inline StageInStep stage_in_step(uint32_t function) {
    switch (function) {
        case 0: return {true, true, false, false};
        case 1:                                          // PerVertex, what a new layout descriptor says
        case 5: return {true, false, false, false};      // ThreadPositionInGridX
        case 2:                                          // PerInstance
        case 6: return {true, false, true, false};       // ThreadPositionInGridY
        case 7: return {true, false, false, true};       // ThreadPositionInGridXIndexed
        case 8: return {true, false, true, true};        // ThreadPositionInGridYIndexed
        default: return {false, false, false, false};    // The steps of patches
    }
}

#ifdef NM_AIR_HAS_MESA

// An attribute as the vertex fetch would give it: `lanes` values of 32 bits, floats or (`fp` off) integers; what the format does
// not have is 0, 0, 0, 1. load(byte, bits) reads from the element. nullptr: the format does not go with the type.
template <class Load>
nir_def *stage_in_value(nir_builder *b, const nm_vertex::Format &f, uint32_t lanes, bool fp, const Load &load) {
    using enum nm_vertex::Kind;
    if (f.kind == kNoFormat || lanes > 4u || (!fp && !f.integers())) return nullptr;
    // An integer of `bits` bits, normalized or not.
    auto number = [&](nir_def *v, uint32_t bits, bool negative) {
        if (!fp) return v;
        nir_def *x = negative ? nir_i2f32(b, v) : nir_u2f32(b, v);
        if (!f.normalized) return x;
        x = nir_fmul_imm(b, x, 1.0 / static_cast<double>((1u << (negative ? bits - 1u : bits)) - 1u));
        return negative ? nir_fmax(b, x, nir_imm_float(b, -1.0f)) : x;
    };
    const bool packed = f.kind >= kS1010102;
    nir_def *word = packed ? load(0u, 32u) : nullptr;
    nir_def *rgb = f.kind == kRG11B10 ? nir_format_unpack_11f11f10f(b, word) : f.kind == kRGB9E5 ? nir_format_unpack_r9g9b9e5(b, word) : nullptr;
    nir_def *v[4];
    for (uint32_t i = 0; i < lanes; ++i) {
        const uint32_t from = f.bgra && i < 3u ? 2u - i : i, scalar_bits = 8u * f.bytes() / f.lanes;
        const bool negative = f.kind == kS8 || f.kind == kS16 || f.kind == kS32 || f.kind == kS1010102;
        if (i >= f.lanes) {
            v[i] = i < 3u ? nir_imm_int(b, 0) : fp ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1);
        } else if (rgb) {
            v[i] = nir_channel(b, rgb, i);
        } else if (packed) {
            const uint32_t bits = i < 3u ? 10u : 2u;
            nir_def *top = nir_ishl_imm(b, word, 32u - bits - 10u * i);
            v[i] = number(negative ? nir_ishr_imm(b, top, 32u - bits) : nir_ushr_imm(b, top, 32u - bits), bits, negative);
        } else {
            nir_def *raw = load(from * scalar_bits / 8u, scalar_bits);
            v[i] = f.kind == kF32 ? raw : f.kind == kF16 ? nir_f2f32(b, raw)
                 : number(negative ? nir_i2i32(b, raw) : nir_u2u32(b, raw), scalar_bits, negative);
        }
    }
    return nir_vec(b, v, lanes);
}

#endif // NM_AIR_HAS_MESA

} // namespace nm::air

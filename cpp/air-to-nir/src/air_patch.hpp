// SPDX-License-Identifier: BSD-2-Clause-Patent
// Post-tessellation vertex functions ([[patch(quad, 16)]] vertex ...). The front end draws their triangles as ordinary ones, so
// such a function is an ordinary vertex shader with other inputs: see patch_layout.h for where they come from.
#pragma once

#include "air_to_nir_internal.hpp"
// Relative, so that nothing that builds this directory needs another include path.
#include "../../../schema/include/native_metal/patch_layout.h"

#include <algorithm>
#include <string>

namespace nm::air {

// The locations of the attributes. False: one of them is known only from a function constant.
inline bool patch_attributes(const AirEntryPointMeta &entry, NmPatchAttributes &out) {
    out = {};
    bool known = true;
    auto add = [&](uint32_t &mask, const AirArgMeta &a) {
        if (a.location_index_global_val_id != UINT32_MAX || !a.has_location_index || a.location_index > 30u) known = false;
        else mask |= 1u << a.location_index;
    };
    for (const AirArgMeta &a : entry.inputs) {
        if (a.kind == AirArgKind::PatchInput) add(out.patch, a);
        if (a.kind == AirArgKind::PatchControlPoints)
            for (const AirArgMeta &field : a.control_point_fields) add(out.control_point, field);
    }
    return known;
}

// The inputs that arrive as vertex attributes. False: any other input.
inline bool patch_arg_as_vertex_input(const AirArgMeta &arg, AirArgMeta &out) {
    uint32_t location;
    switch (arg.kind) {
        case AirArgKind::PositionInPatch: location = NM_PATCH_IN_POSITION; break;
        case AirArgKind::PatchId: location = NM_PATCH_IN_PATCH_ID; break;
        case AirArgKind::InstanceId: location = NM_PATCH_IN_INSTANCE_ID; break;
        case AirArgKind::BaseInstance: location = NM_PATCH_IN_BASE_INSTANCE; break;
        default: return false;
    }
    out = arg;
    out.kind = AirArgKind::VertexInput;
    out.location_index = location;
    out.has_location_index = true;
    return true;
}

// The function Apple's compiler calls for control point `n` of a patch_control_point<T>.
inline bool is_control_point_function(const std::string &name) {
    static const std::string suffix = ".MTL_CONTROL_POINT_FN";
    return name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

#ifdef NM_AIR_HAS_MESA

class PatchRecord {
public:
    bool valid() const { return address_ != nullptr; }

    // At the start of the shader, for every use in it.
    void begin(nir_builder *b, NmPatchAttributes attributes, uint32_t control_points) {
        b_ = b;
        attributes_ = attributes;
        control_points_ = control_points;
        struct _nir_load_input_indices x{};
        x.base = NM_PATCH_IN_RECORD;
        x.range = 1;
        x.dest_type = nir_type_uint32;
        x.io_semantics.location = VERT_ATTRIB_GENERIC0 + static_cast<uint32_t>(NM_PATCH_IN_RECORD);
        x.io_semantics.num_slots = 1;
        address_ = nir_pack_64_2x32(b, _nir_build_load_input(b, 2, 32, nir_imm_int(b, 0), x));
        b->shader->num_inputs = std::max<unsigned>(b->shader->num_inputs, NM_PATCH_IN_RECORD + 1u);
    }
    nir_def *patch_attribute(const AirArgMeta &attribute, unsigned lanes, unsigned bits, bool fp) const {
        return load(nir_imm_int(b_, static_cast<int>(16u * nm_patch_rank(attributes_.patch, attribute.location_index))), attribute,
                    lanes, bits, fp);
    }
    nir_def *control_point_attribute(nir_def *index, const AirArgMeta &attribute, unsigned lanes, unsigned bits, bool fp) const {
        const uint32_t at = nm_patch_control_points_offset(attributes_) +
                            16u * nm_patch_rank(attributes_.control_point, attribute.location_index);
        nir_def *n = nir_u2u32(b_, index);
        if (control_points_) n = nir_umin_imm(b_, n, control_points_ - 1u);  // stay in the record
        return load(nir_iadd_imm(b_, nir_imul_imm(b_, n, nm_patch_control_point_stride(attributes_)), at), attribute, lanes, bits, fp);
    }

private:
    // Always 32-bit words in memory; narrower types are what the vertex fetch of an ordinary function gives, narrowed.
    nir_def *load(nir_def *offset, const AirArgMeta &attribute, unsigned lanes, unsigned bits, bool fp) const {
        struct _nir_load_global_indices x{};
        x.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
        x.align_mul = 16;
        nir_def *v = _nir_build_load_global(b_, lanes, 32, nir_iadd(b_, address_, nir_u2u64(b_, offset)), x);
        if (bits == 1) return nir_ine_imm(b_, v, 0);
        if (bits >= 32) return v;
        if (fp) return nir_f2f16(b_, v);
        const bool negative = attribute.type_name.rfind("char", 0) == 0 || attribute.type_name.rfind("short", 0) == 0;
        return negative ? nir_i2iN(b_, v, bits) : nir_u2uN(b_, v, bits);  // the same bits; nothing is saturated
    }

    nir_builder *b_ = nullptr;
    nir_def *address_ = nullptr;
    NmPatchAttributes attributes_{};
    uint32_t control_points_ = 0;
};

#endif // NM_AIR_HAS_MESA

} // namespace nm::air

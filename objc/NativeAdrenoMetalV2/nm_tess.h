// SPDX-License-Identifier: BSD-2-Clause-Patent
// Tessellation on the CPU: the tessellation factors, the vertex data and the arguments of a patch draw become triangles in the
// domain of the patch, instances and records (native_metal/patch_layout.h). Plain C++, tested by tests/nm_tess_test.cpp.
//
// What Metal does with factors, scales and indices is from Apple's Metal Programming Guide ("Tessellation"). What it leaves open
// was looked up in the answers of an Apple M3 Max that the metal2vulkan project publishes
// (github.com/steelbrain/metal2vulkan, metal2vulkan-conformance/recordings/tessellation-*.json): the scale is rounded to half and
// multiplied before clamping; a scale or an edge factor that is not above 0 discards the patch, +infinity is the maximum; an
// inside factor is only clamped; the per-instance factor step counts the base instance.
//
// The points and triangles are those of Microsoft's reference tessellator for Direct3D 11, whose four partitionings are Metal's.
#pragma once

#include "native_metal/patch_layout.h"
#include "native_metal/vertex_format.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace nm_tess {
// The macros and helpers of the reference stay in here.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#pragma clang diagnostic ignored "-Wshift-count-negative"
#endif
#include "../../cpp/pm4-a740/third_party/tessellator/tessellator.cpp"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#undef min
#undef max
#undef UNREACHABLE

// The values of MTLPatchType, MTLTessellationPartitionMode, MTLTessellationFactorStepFunction and MTLVertexStepFunction.
enum Domain : uint32_t { kTriangle = 1, kQuad = 2 };
enum Partition : uint32_t { kPow2 = 0, kInteger = 1, kFractionalOdd = 2, kFractionalEven = 3 };
enum FactorStep : uint32_t { kFactorConstant = 0, kFactorPerPatch = 1, kFactorPerInstance = 2, kFactorPerPatchAndInstance = 3 };
enum VertexStep : uint32_t { kStepConstant = 0, kStepPerVertex = 1, kStepPerInstance = 2, kStepPerPatch = 3, kStepPerControlPoint = 4 };

// What a render pipeline says.
struct State {
    uint32_t domain = 0;
    uint32_t partition = kPow2;
    uint32_t max_factor = 16;
    uint32_t factor_step = kFactorConstant;
    uint32_t control_points = 0;       // of the vertex function
    uint32_t control_point_index_bytes = 0;  // 0, 2 or 4
    bool scaled = false;               // tessellationFactorScaleEnabled
    bool counter_clockwise = false;
    NmPatchAttributes attributes{};    // that the vertex function reads
    NmPatchAttributes floats{};        // ... as floating point
};

// Memory of a buffer from an offset to its end. Reading behind it gives zeros.
struct Bytes {
    const uint8_t *data = nullptr;
    uint64_t size = 0;
    bool read(uint64_t offset, void *out, size_t n) const {
        if (!data || offset > size || size - offset < n) {
            memset(out, 0, n);
            return false;
        }
        memcpy(out, data + offset, n);
        return true;
    }
};

// ---- Numbers

using nm_vertex::half_to_float;
// To the nearest number a half holds, ties to the even one.
inline float round_to_half(float f) {
    if (!(std::fabs(f) < 65520.0f)) return std::isnan(f) ? f : std::copysign(INFINITY, f);
    int e = 0;
    (void)std::frexp(f, &e);
    const int unit = std::max(e, -13) - 11;
    return std::ldexp(std::nearbyint(std::ldexp(f, -unit)), unit);
}

// ---- Factors

struct Factors {
    float edge[4] = {1, 1, 1, 1};
    float inside[2] = {1, 1};
    bool operator==(const Factors &o) const { return memcmp(this, &o, sizeof(o)) == 0; }
    struct Hash {
        size_t operator()(const Factors &f) const {
            uint32_t w[6];
            memcpy(w, &f, sizeof(w));
            uint64_t h = 0xcbf29ce484222325ull;
            for (uint32_t v : w) h = (h ^ v) * 0x100000001b3ull;
            return (size_t)(h ^ h >> 32);
        }
    };
};
inline uint32_t factor_bytes(uint32_t domain) { return domain == kQuad ? 12u : 8u; }  // MTL(Quad|Triangle)TessellationFactorsHalf

// False: the patch is discarded.
inline bool read_factors(const State &s, const Bytes &buffer, uint64_t offset, float scale, Factors *out) {
    uint16_t half[6] = {};
    if (!buffer.read(offset, half, factor_bytes(s.domain))) return false;
    const uint32_t edges = s.domain == kQuad ? 4u : 3u, insides = s.domain == kQuad ? 2u : 1u;
    const float by = s.scaled ? round_to_half(scale) : 1.0f, most = (float)std::clamp(s.max_factor, 1u, 64u);
    // The reference leaves powers of two to its caller. It rounds up to integers itself, but patches with equal factors share.
    auto rounded = [&](float f) {
        if (s.partition == kPow2) return (float)std::bit_ceil((uint32_t)std::ceil(f));
        return s.partition == kInteger ? std::ceil(f) : f;
    };
    *out = {};
    for (uint32_t i = 0; i < edges; ++i) {
        const float f = half_to_float(half[i]) * by;
        if (!(f > 0.0f)) return false;
        out->edge[i] = std::min(rounded(std::clamp(f, 1.0f, most)), most);
    }
    for (uint32_t i = 0; i < insides; ++i) {
        const float f = half_to_float(half[edges + i]) * by;
        out->inside[i] = f > 1.0f ? std::min(rounded(std::min(f, most)), most) : 1.0f;
    }
    return true;
}

struct Mesh {
    Factors factors;
    std::vector<float> points;      // 3 per vertex: u v 0 in a quad, u v w in a triangle
    std::vector<uint16_t> indices;  // of triangles
};
inline std::unique_ptr<CHWTessellator> make_tessellator() {
    auto t = std::make_unique<CHWTessellator>();
    // The other two partitionings leave the parity as it is, which is nothing in a new object.
    t->Init(PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD, PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CW);
    return t;
}
inline Mesh make_mesh(const State &s, const Factors &f, CHWTessellator &t) {
    static constexpr PIPE_TESSELLATOR_PARTITIONING kPartition[] = {
        PIPE_TESSELLATOR_PARTITIONING_POW2, PIPE_TESSELLATOR_PARTITIONING_INTEGER, PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD,
        PIPE_TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN};
    // Direct3D looks at the domain with v pointing down, Metal with v pointing up: MoltenVK asks Metal for clockwise triangles where
    // Vulkan wants counter-clockwise ones in a domain with the origin at the upper left, and Mesa asks the reference for those as CCW.
    t.Init(kPartition[s.partition & 3u],
           s.counter_clockwise ? PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CW : PIPE_TESSELLATOR_OUTPUT_TRIANGLE_CCW);
    if (s.domain == kQuad) t.TessellateQuadDomain(f.edge[0], f.edge[1], f.edge[2], f.edge[3], f.inside[0], f.inside[1]);
    else t.TessellateTriDomain(f.edge[0], f.edge[1], f.edge[2], f.inside[0]);
    Mesh m;
    m.factors = f;
    const DOMAIN_POINT *p = t.GetPoints();
    const int points = t.GetPointCount(), indices = t.GetIndexCount();
    m.points.reserve((size_t)points * 3u);
    for (int i = 0; i < points; ++i) m.points.insert(m.points.end(), {p[i].u, p[i].v, s.domain == kQuad ? 0.0f : 1.0f - p[i].u - p[i].v});
    const auto *index = t.GetIndices();
    m.indices.reserve((size_t)indices);
    for (int i = 0; i < indices; ++i) m.indices.push_back((uint16_t)index[i]);  // at most 65 x 65 points
    return m;
}

// ---- Vertex formats

using nm_vertex::fetch;
using nm_vertex::Format;
using nm_vertex::vertex_format;
using nm_vertex::kNoFormat;

// ---- A draw

struct Attribute {
    uint32_t location = 0;
    uint32_t format = 0;        // MTLVertexFormat
    uint32_t step = kStepPerControlPoint;
    uint32_t step_rate = 1;
    uint64_t stride = 0;
    Bytes memory;               // from the first element's attribute on
};
struct Draw {
    uint32_t control_points = 0;
    uint32_t first = 0, count = 0, instances = 1, base_instance = 0;
    bool indexed_patches = false;         // patch_indices is there
    Bytes patch_indices;                  // uint32_t
    Bytes control_point_indices;          // when the state has index bytes
    Bytes factors;
    uint64_t factor_instance_stride = 0;
    float scale = 0;                      // as Metal: a scale that is enabled and never set discards everything
    std::vector<Attribute> attributes;
};

struct Run {                    // one instanced, indexed draw
    uint32_t mesh = 0;
    uint32_t first_instance = 0, instances = 0;
};
struct Plan {
    std::vector<Mesh> meshes;
    std::vector<Run> runs;
    std::vector<NmPatchInstance> instances;  // `record` is an offset in `records` until bind()
    std::vector<uint32_t> records;
    void bind(uint64_t records_address) {
        for (NmPatchInstance &i : instances) {
            const uint64_t a = records_address + i.record[0];
            i.record[0] = (uint32_t)a;
            i.record[1] = (uint32_t)(a >> 32);
        }
    }
};

inline void write_attribute(const Attribute &a, bool floats, uint64_t element, uint32_t *out) {
    const Format f = vertex_format(a.format);
    uint8_t raw[16];
    (void)a.memory.read(element * a.stride, raw, f.bytes());
    fetch(f, raw, floats, out);
}

constexpr uint64_t kMostInstances = 1u << 22, kMostRecordBytes = 1u << 28;

// False: too much for one draw.
inline bool make_plan(const State &s, const Draw &d, Plan *plan) {
    if (!d.count || !d.instances) return true;
    const uint32_t record_bytes = nm_patch_record_size(s.attributes, s.control_points);
    const uint32_t patch_words = nm_patch_control_points_offset(s.attributes) / 4u;
    const uint32_t point_words = nm_patch_control_point_stride(s.attributes) / 4u;
    bool per_instance = false;  // records differ between the instances
    for (const Attribute &a : d.attributes) per_instance = per_instance || a.step == kStepPerInstance;
    if ((uint64_t)d.count * d.instances > kMostInstances ||
        (uint64_t)d.count * (per_instance ? d.instances : 1u) * record_bytes > kMostRecordBytes) return false;

    const auto tessellator = make_tessellator();
    constexpr uint32_t kNone = ~0u;
    std::vector<uint32_t> record_of(d.count, kNone);
    std::unordered_map<Factors, uint32_t, Factors::Hash> mesh_of;
    for (uint32_t n = 0; n < d.instances; ++n) {
        const uint32_t instance = d.base_instance + n;
        if (per_instance) std::fill(record_of.begin(), record_of.end(), kNone);
        for (uint32_t i = 0; i < d.count; ++i) {
            const uint32_t draw_patch = d.first + i;
            uint64_t at = 0;
            if (s.factor_step == kFactorPerPatch || s.factor_step == kFactorPerPatchAndInstance)
                at += (uint64_t)draw_patch * factor_bytes(s.domain);
            if (s.factor_step == kFactorPerInstance || s.factor_step == kFactorPerPatchAndInstance)
                at += instance * d.factor_instance_stride;
            Factors f;
            if (!read_factors(s, d.factors, at, d.scale, &f)) continue;

            uint32_t patch = draw_patch;
            if (d.indexed_patches) (void)d.patch_indices.read(4ull * draw_patch, &patch, 4);
            if (record_of[i] == kNone) {
                record_of[i] = (uint32_t)(plan->records.size() * 4u);
                plan->records.resize(plan->records.size() + record_bytes / 4u);
                uint32_t *const r = plan->records.data() + record_of[i] / 4u;
                auto element = [&](const Attribute &a, uint32_t point) -> uint64_t {
                    switch (a.step) {
                        case kStepConstant: return 0;
                        case kStepPerInstance: return a.step_rate ? (uint64_t)d.base_instance + n / a.step_rate : 0u;
                        case kStepPerPatch: return patch;
                        default: return point;
                    }
                };
                for (const Attribute &a : d.attributes) {
                    if (a.location > 30u) continue;
                    const uint32_t bit = 1u << a.location;
                    if (s.attributes.patch & bit)
                        write_attribute(a, (s.floats.patch & bit) != 0u, element(a, patch),
                                        r + 4u * nm_patch_rank(s.attributes.patch, a.location));
                }
                for (uint32_t c = 0; s.attributes.control_point && c < s.control_points; ++c) {
                    const uint64_t slot = (uint64_t)patch * d.control_points + c;
                    uint32_t point = (uint32_t)slot;
                    if (s.control_point_index_bytes) {
                        point = 0;  // little endian: a 16-bit index is the low half
                        (void)d.control_point_indices.read(slot * s.control_point_index_bytes, &point, s.control_point_index_bytes);
                    }
                    for (const Attribute &a : d.attributes) {
                        if (a.location > 30u) continue;
                        const uint32_t bit = 1u << a.location;
                        if (s.attributes.control_point & bit)
                            write_attribute(a, (s.floats.control_point & bit) != 0u, element(a, point),
                                            r + patch_words + c * point_words + 4u * nm_patch_rank(s.attributes.control_point, a.location));
                    }
                }
            }

            // Draws keep the order of the patches; neighbours with equal factors share one.
            if (plan->runs.empty() || !(plan->meshes[plan->runs.back().mesh].factors == f)) {
                const auto [known, fresh] = mesh_of.try_emplace(f, (uint32_t)plan->meshes.size());
                if (fresh) plan->meshes.push_back(make_mesh(s, f, *tessellator));
                plan->runs.push_back({known->second, (uint32_t)plan->instances.size(), 0});
            }
            ++plan->runs.back().instances;
            plan->instances.push_back({{record_of[i], 0}, patch, instance, d.base_instance, 0});
        }
    }
    return true;
}
}  // namespace nm_tess

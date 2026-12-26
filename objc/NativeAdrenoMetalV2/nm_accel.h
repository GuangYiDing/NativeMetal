// SPDX-License-Identifier: MIT
// Builds a primitive acceleration structure of triangles on the CPU (native_metal/accel_layout.h). Plain C++, tested by
// tests/nm_accel_test.cpp.
//
// The nodes are encoded as Mesa's turnip does it on the GPU: nm_accel_encode() is a port of
// src/freedreno/vulkan/bvh/encode.comp to C++:
//
//   Copyright (c) 2022 Friedrich Vock
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
//   Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice (including the next paragraph) shall be included in all copies or
//   substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
//   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
//   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The tree before that is a binary one, split where the surface area heuristic over 16 bins is lowest.
#ifndef NM_ACCEL_H
#define NM_ACCEL_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "native_metal/accel_layout.h"
#include "native_metal/vertex_format.hpp"

// Triangles of all geometries together. The node numbers, the parents and the sizes would allow more; the memory that the build
// needs on the CPU, about 200 bytes for each, is what limits it.
static constexpr uint64_t kNmAccelMaxTriangles = 1u << 24;

struct NmAccelTriangle {
    float v[3][3];
    uint32_t primitive; // Its number in the geometry
    uint32_t geometry;
    bool opaque;
};

struct NmAccelBox {
    float min[3] = {INFINITY, INFINITY, INFINITY};
    float max[3] = {-INFINITY, -INFINITY, -INFINITY};
    void add(const float p[3]) {
        for (int c = 0; c < 3; ++c) min[c] = std::min(min[c], p[c]), max[c] = std::max(max[c], p[c]);
    }
    void add(const NmAccelBox &b) { add(b.min), add(b.max); }
    float half_area() const {
        const float x = max[0] - min[0], y = max[1] - min[1], z = max[2] - min[2];
        return x < 0 ? 0 : x * y + y * z + z * x;
    }
};

// How many nodes `triangles` triangles need at most. An internal node of the encoder either has eight children or nothing but
// leaves, two at least. With f and p of them there are n + f + p nodes, of which all but the root are a child: 7 f + p <= n - 1,
// and 2 p <= n. More leaf parents are always worth more than the seventh of a full node that each of them costs.
static inline uint64_t nm_accel_max_nodes(uint64_t triangles) {
    if (triangles < 2) return 1;
    const uint64_t p = triangles / 2;
    return triangles + p + (triangles - 1 - p) / 7;
}
static inline uint64_t nm_accel_nodes_offset(uint64_t nodes) {
    return (sizeof(NmAccelHeader) + 4 * nodes + NM_ACCEL_NODE_BYTES - 1) / NM_ACCEL_NODE_BYTES * NM_ACCEL_NODE_BYTES;
}
static inline uint64_t nm_accel_bytes_of_nodes(uint64_t nodes) { return nm_accel_nodes_offset(nodes) + nodes * NM_ACCEL_NODE_BYTES; }
static inline uint64_t nm_accel_max_bytes(uint64_t triangles) { return nm_accel_bytes_of_nodes(nm_accel_max_nodes(triangles)); }

// A triangle with a coordinate that is not a number, infinite or so large that differences and rounding could leave the range of
// a float cannot be hit, and must not spoil the boxes of the others.
static inline bool nm_accel_is_active(const NmAccelTriangle &t) {
    for (const auto &p : t.v) for (float x : p) if (!(std::fabs(x) < 0x1p125f)) return false;
    return true;
}

// One MTLAccelerationStructureTriangleGeometryDescriptor. A pointer comes with the number of bytes behind it.
struct NmAccelGeometry {
    const uint8_t *vertices = nullptr, *indices = nullptr, *matrix = nullptr; // indices, matrix: may be null
    uint64_t vertex_bytes = 0, index_bytes = 0, matrix_bytes = 0;
    uint64_t stride = 0;    // 0: that of the format
    uint32_t format = 30;   // MTLAttributeFormat, whose numbers are those of MTLVertexFormat; 30 = Float3
    bool index32 = false;
    bool row_major = false; // The matrix is 3 rows of 4 instead of 4 columns of 3
    bool opaque = false;
    uint64_t triangles = 0;
};

// Adds the triangles of a geometry. One that lies outside of its buffers stays in the list, where nothing hits it. False: a vertex
// format that has no positions, or too many triangles.
static inline bool nm_accel_read(const NmAccelGeometry &g, uint32_t number, std::vector<NmAccelTriangle> *out) {
    const nm_vertex::Format format = nm_vertex::vertex_format(g.format);
    const uint64_t size = format.bytes(), stride = g.stride ? g.stride : size;
    if (!size || format.integers() || g.triangles > kNmAccelMaxTriangles - std::min<uint64_t>(out->size(), kNmAccelMaxTriangles)) return false;
    float m[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    if (g.matrix && g.matrix_bytes < 48) return false;
    for (int i = 0; i < 12 && g.matrix; ++i) std::memcpy(g.row_major ? &m[i / 4][i % 4] : &m[i % 3][i / 3], g.matrix + 4 * i, 4);
    const uint32_t index_size = g.index32 ? 4 : 2;
    out->reserve(out->size() + g.triangles);
    for (uint64_t t = 0; t < g.triangles; ++t) {
        NmAccelTriangle r{{}, static_cast<uint32_t>(t), number, g.opaque};
        for (uint64_t k = 0; k < 3; ++k) {
            uint64_t vertex = 3 * t + k;
            bool there = true;
            if (g.indices) {
                there = (vertex + 1) * index_size <= g.index_bytes;
                uint32_t index = 0;
                if (there) std::memcpy(&index, g.indices + vertex * index_size, index_size);
                vertex = index;
            }
            there = there && vertex <= g.vertex_bytes / stride && vertex * stride + size <= g.vertex_bytes;
            float p[4] = {NAN, NAN, NAN, 1};
            if (there) {
                uint32_t bits[4];
                nm_vertex::fetch(format, g.vertices + vertex * stride, true, bits);
                std::memcpy(p, bits, 12);
            }
            for (int c = 0; c < 3; ++c) r.v[k][c] = g.matrix ? m[c][0] * p[0] + m[c][1] * p[1] + m[c][2] * p[2] + m[c][3] : p[c];
        }
        out->push_back(r);
    }
    return true;
}

namespace nm_accel {

static constexpr uint32_t kLeaf = 1u << 31; // In a child: the rest is the number of the triangle, else of the internal node

struct Internal {
    NmAccelBox box;
    uint32_t child[2];
};

struct Tree {
    std::vector<uint32_t> order; // The active triangles
    std::vector<NmAccelBox> box; // of each triangle
    std::vector<Internal> nodes; // 0 is the root, when there are two triangles or more
};

static inline void make_tree(const std::vector<NmAccelTriangle> &triangles, Tree &t) {
    t.order.clear(), t.nodes.clear();
    t.box.assign(triangles.size(), {});
    for (uint32_t i = 0; i < triangles.size(); ++i) {
        if (!nm_accel_is_active(triangles[i])) continue;
        for (const auto &p : triangles[i].v) t.box[i].add(p);
        t.order.push_back(i);
    }
    if (t.order.size() < 2) return;
    const auto center = [&](uint32_t triangle, int axis) { return 0.5f * t.box[triangle].min[axis] + 0.5f * t.box[triangle].max[axis]; };

    struct Job { uint32_t first, count, node, slot; };
    std::vector<Job> jobs{{0, static_cast<uint32_t>(t.order.size()), NM_ACCEL_NO_NODE, 0}};
    t.nodes.reserve(t.order.size() - 1);
    while (!jobs.empty()) {
        const Job j = jobs.back();
        jobs.pop_back();
        uint32_t *const at = t.order.data() + j.first;
        if (j.count == 1) {
            t.nodes[j.node].child[j.slot] = kLeaf | at[0];
            continue;
        }
        const uint32_t me = static_cast<uint32_t>(t.nodes.size());
        t.nodes.emplace_back();
        if (j.node != NM_ACCEL_NO_NODE) t.nodes[j.node].child[j.slot] = me;
        NmAccelBox all, centers;
        for (uint32_t i = 0; i < j.count; ++i) {
            all.add(t.box[at[i]]);
            const float c[3] = {center(at[i], 0), center(at[i], 1), center(at[i], 2)};
            centers.add(c);
        }
        t.nodes[me].box = all;

        constexpr uint32_t kBins = 16;
        int best_axis = -1;
        uint32_t best_bin = 0;
        float best_cost = INFINITY;
        const auto bin_of = [&](uint32_t triangle, int axis) {
            const float extent = centers.max[axis] - centers.min[axis];
            const float place = (center(triangle, axis) - centers.min[axis]) / extent * kBins;
            return std::min(place > 0 ? static_cast<uint32_t>(place) : 0u, kBins - 1);
        };
        for (int axis = 0; axis < 3 && j.count > 2; ++axis) {
            if (!(centers.max[axis] > centers.min[axis])) continue;
            NmAccelBox bin[kBins];
            uint32_t in_bin[kBins] = {};
            for (uint32_t i = 0; i < j.count; ++i) {
                const uint32_t b = bin_of(at[i], axis);
                bin[b].add(t.box[at[i]]), ++in_bin[b];
            }
            float right_cost[kBins] = {};
            NmAccelBox side;
            for (uint32_t b = kBins - 1, n = 0; b > 0; --b) {
                side.add(bin[b]), n += in_bin[b];
                right_cost[b] = n ? side.half_area() * static_cast<float>(n) : 0;
            }
            side = {};
            for (uint32_t b = 1, n = 0; b < kBins; ++b) {
                side.add(bin[b - 1]), n += in_bin[b - 1];
                if (n == 0 || n == j.count) continue;
                const float cost = side.half_area() * static_cast<float>(n) + right_cost[b];
                if (cost < best_cost) best_cost = cost, best_axis = axis, best_bin = b;
            }
        }
        uint32_t left = j.count / 2; // Nothing to choose from: any two halves
        if (best_axis >= 0)
            left = static_cast<uint32_t>(std::partition(at, at + j.count, [&](uint32_t i) { return bin_of(i, best_axis) < best_bin; }) - at);
        if (left == 0 || left == j.count) left = j.count / 2;
        jobs.push_back({j.first + left, j.count - left, me, 1});
        jobs.push_back({j.first, left, me, 0});
    }
}

// From here on Mesa's encode.comp. Its three components of a vector are one after the other here.

static inline uint16_t to_bfloat_round_down(float x) {
    const uint32_t i = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((i >> 31 ? i + 0xffff : i) >> 16);
}
// a - b for a >= b, not smaller (larger) than the exact result. The smallest numbers have no mantissa of 24 bits: up means the
// smallest that has, down zero.
static inline float subtract_round_up(float a, float b) {
    const float f = a - b;
    return f <= 0 ? 0 : f < 0x1p-126f ? 0x1p-126f : std::bit_cast<float>(std::bit_cast<uint32_t>(f) + 1);
}
static inline float subtract_round_down(float a, float b) {
    const float f = a - b;
    return f <= 0x1p-126f ? 0 : std::bit_cast<float>(std::bit_cast<uint32_t>(f) - 1);
}
static inline uint32_t extract_mantissa(float f) { return f == 0 ? 0 : (std::bit_cast<uint32_t>(f) & 0x7fffff) | 0x800000; }

static inline void encode_internal(NmAccelInternal *node, const NmAccelBox *children, uint32_t count, uint32_t first_child) {
    NmAccelBox all;
    for (uint32_t i = 0; i < count; ++i) all.add(children[i]);
    std::memset(node, 0, sizeof *node);
    node->first_child = first_child;
    node->child_count = static_cast<uint8_t>(count);
    for (uint32_t i = count; i < NM_ACCEL_WIDTH; ++i) std::memset(node->mantissas[i][0], 0xff, 3);
    for (int c = 0; c < 3 && count; ++c) {
        node->bases[c] = to_bfloat_round_down(all.min[c]);
        const float base = std::bit_cast<float>(uint32_t(node->bases[c]) << 16);
        // The largest offset gets 8 bits. Rounding it up to them may increase the exponent.
        const uint32_t exponent = (std::bit_cast<uint32_t>(subtract_round_up(all.max[c], base)) + 0xffff) >> 23;
        node->exponents[c] = static_cast<uint8_t>(exponent);
        for (uint32_t i = 0; i < count; ++i) {
            const float low = subtract_round_down(children[i].min[c], base), high = subtract_round_up(children[i].max[c], base);
            const uint32_t low_shift = 16 + exponent - (std::bit_cast<uint32_t>(low) >> 23);
            const uint32_t high_shift = 16 + exponent - (std::bit_cast<uint32_t>(high) >> 23);
            node->mantissas[i][0][c] = static_cast<uint8_t>(low_shift >= 32 ? 0 : extract_mantissa(low) >> low_shift);
            node->mantissas[i][1][c] = static_cast<uint8_t>(high_shift >= 32 ? extract_mantissa(high) != 0
                                                                             : (extract_mantissa(high) + ((1u << high_shift) - 1)) >> high_shift);
        }
    }
}

static inline void encode_leaf(NmAccelLeaf *node, const NmAccelTriangle &t) {
    std::memset(node, 0, sizeof *node);
    node->id = t.primitive;
    std::memcpy(node->vertices, t.v, sizeof node->vertices);
    node->geometry = t.geometry;
    node->type = NM_ACCEL_NODE_LEAF | (t.opaque ? 0u : static_cast<uint32_t>(NM_ACCEL_NODE_NON_OPAQUE));
}

} // namespace nm_accel

// Writes the structure to `memory`, which holds `bytes` bytes and which the GPU sees at `address`, a multiple of 64. Returns the
// bytes that are used: nm_accel_max_bytes() of the triangles are always enough. 0: not enough memory, nothing was written.
static inline uint64_t nm_accel_encode(const std::vector<NmAccelTriangle> &triangles, const nm_accel::Tree &tree, void *memory, uint64_t bytes, uint64_t address) {
    using namespace nm_accel;
    // Each internal node with the number of its first child. The children are numbered in the order in which this gets to them.
    struct Wide { uint32_t number, first_child, count, child[NM_ACCEL_WIDTH]; };
    std::vector<Wide> wide;
    uint32_t nodes = 1;
    if (tree.order.size() > 1) wide.push_back({0, 1, 2, {tree.nodes[0].child[0], tree.nodes[0].child[1]}});
    for (size_t w = 0; w < wide.size(); ++w) {
        Wide n = wide[w];
        while (n.count < NM_ACCEL_WIDTH) { // Open the child with the largest surface
            int largest = -1;
            float area = -INFINITY;
            for (uint32_t i = 0; i < n.count; ++i) {
                if (n.child[i] & kLeaf) continue;
                const float a = tree.nodes[n.child[i]].box.half_area();
                if (a > area) area = a, largest = static_cast<int>(i);
            }
            if (largest < 0) break;
            const Internal &open = tree.nodes[n.child[largest]];
            n.child[n.count++] = open.child[1];
            n.child[largest] = open.child[0];
        }
        n.first_child = nodes;
        nodes += n.count;
        wide[w] = n;
        for (uint32_t i = 0; i < n.count; ++i)
            if (!(n.child[i] & kLeaf)) wide.push_back({n.first_child + i, 0, 2, {tree.nodes[n.child[i]].child[0], tree.nodes[n.child[i]].child[1]}});
    }

    const uint64_t offset = nm_accel_nodes_offset(nodes), used = nm_accel_bytes_of_nodes(nodes);
    if (used > bytes) return 0;
    uint8_t *const base = static_cast<uint8_t *>(memory), *const root = base + offset;
    const auto set_parent = [&](uint32_t child, uint32_t parent) { std::memcpy(root - uint64_t(child) * 4 - 4, &parent, 4); };
    const auto leaf = [&](uint32_t number) { return reinterpret_cast<NmAccelLeaf *>(root + uint64_t(number) * NM_ACCEL_NODE_BYTES); };
    const auto internal = [&](uint32_t number) { return reinterpret_cast<NmAccelInternal *>(root + uint64_t(number) * NM_ACCEL_NODE_BYTES); };

    NmAccelBox all;
    uint32_t flags = NM_ACCEL_INSTANCE_ALL_OPAQUE | NM_ACCEL_INSTANCE_ALL_NON_OPAQUE;
    for (uint32_t i : tree.order) {
        all.add(tree.box[i]);
        flags &= ~static_cast<uint32_t>(triangles[i].opaque ? NM_ACCEL_INSTANCE_ALL_NON_OPAQUE : NM_ACCEL_INSTANCE_ALL_OPAQUE);
    }
    set_parent(0, NM_ACCEL_NO_NODE);
    if (tree.order.empty()) encode_internal(internal(0), nullptr, 0, 0);
    else if (tree.order.size() == 1) encode_leaf(leaf(0), triangles[tree.order[0]]);
    for (const Wide &n : wide) {
        NmAccelBox children[NM_ACCEL_WIDTH];
        for (uint32_t i = 0; i < n.count; ++i) {
            const uint32_t triangle = n.child[i] & ~kLeaf;
            children[i] = n.child[i] & kLeaf ? tree.box[triangle] : tree.nodes[n.child[i]].box;
            set_parent(n.first_child + i, n.number);
            if (n.child[i] & kLeaf) encode_leaf(leaf(n.first_child + i), triangles[triangle]);
        }
        encode_internal(internal(n.number), children, n.count, n.first_child);
    }

    NmAccelHeader h{};
    for (int c = 0; c < 3 && !tree.order.empty(); ++c) h.bounds_min[c] = all.min[c], h.bounds_max[c] = all.max[c];
    h.nodes = address + offset;
    h.instance_flags = flags;
    h.compacted_size = h.size = used;
    h.self = address;
    std::memcpy(base, &h, sizeof h);
    return used;
}

static inline uint64_t nm_accel_build(const std::vector<NmAccelTriangle> &triangles, void *memory, uint64_t bytes, uint64_t address) {
    if (triangles.size() > kNmAccelMaxTriangles) return 0;
    nm_accel::Tree tree;
    nm_accel::make_tree(triangles, tree);
    return nm_accel_encode(triangles, tree, memory, bytes, address);
}

#endif

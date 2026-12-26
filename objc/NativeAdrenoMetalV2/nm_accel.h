// SPDX-License-Identifier: MIT
// Acceleration structures on the CPU (native_metal/accel_layout.h): builds those of triangles and bounding boxes and those of
// instances, refits and copies them. Plain C++, tested by tests/nm_accel_test.cpp.
//
// The nodes are encoded as Mesa's turnip does it on the GPU: nm_accel::encode() is a port of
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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#include "native_metal/accel_layout.h"
#include "native_metal/vertex_format.hpp"

// Primitives of all geometries together, or instances. The node numbers, the parents and the sizes would allow more; the memory that
// the build needs on the CPU, about 200 bytes for each, is what limits it.
static constexpr uint64_t kNmAccelMaxPrimitives = 1u << 24;

// Where the memory for a build comes from. The test has its own, which fails.
#ifndef NM_ACCEL_REALLOC
#define NM_ACCEL_REALLOC std::realloc
#define NM_ACCEL_FREE std::free
#endif

// The front end is compiled without exceptions, so a std::vector that gets no memory would end the program. This one says so. Everything
// here knows its largest size before it starts: whoever adds something has reserved the room for it.
template <class T> class NmAccelArray {
    static_assert(std::is_trivially_copyable_v<T>);
    T *data_ = nullptr;
    size_t size_ = 0, room_ = 0;

public:
    NmAccelArray() = default;
    NmAccelArray(NmAccelArray &&o) noexcept : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)), room_(std::exchange(o.room_, 0)) {}
    NmAccelArray &operator=(NmAccelArray &&) = delete;
    ~NmAccelArray() { NM_ACCEL_FREE(data_); }
    bool reserve(size_t count) { // False: there is no memory. What is in it stays
        if (count <= room_) return true;
        void *const p = count > SIZE_MAX / sizeof(T) ? nullptr : NM_ACCEL_REALLOC(static_cast<void *>(data_), count * sizeof(T));
        if (!p) return false;
        data_ = static_cast<T *>(p), room_ = count;
        return true;
    }
    bool resize(size_t count) {
        if (!reserve(count)) return false;
        while (size_ < count) push_back(T());
        size_ = count;
        return true;
    }
    void push_back(const T &v) { ::new (static_cast<void *>(data_ + size_++)) T(v); }
    void pop_back() { --size_; }
    void clear() { size_ = 0; }
    T &back() { return data_[size_ - 1]; }
    T &operator[](size_t i) { return data_[i]; }
    const T &operator[](size_t i) const { return data_[i]; }
    T *data() { return data_; }
    const T *data() const { return data_; }
    size_t size() const { return size_; }
    bool empty() const { return !size_; }
    T *begin() { return data_; }
    T *end() { return data_ + size_; }
    const T *begin() const { return data_; }
    const T *end() const { return data_ + size_; }
};

// What can go wrong. `why` may be null.
static constexpr char kNmAccelNoMemory[] = "not enough memory for the build";
static constexpr char kNmAccelTooSmall[] = "the acceleration structure is too small";
static constexpr char kNmAccelOthers[] = "refitting with something else than the structure was built from";
static inline bool nm_accel_fail(const char **why, const char *text) {
    if (why) *why = text;
    return false;
}

struct NmAccelPrimitive {
    float v[3][3]; // of a box: the lower corner, the upper one, nothing
    uint32_t primitive; // Its number in the geometry
    uint32_t geometry;
    bool opaque;
    bool box = false;
    uint32_t table_offset = 0; // of the geometry
};

struct NmAccelBox {
    float min[3] = {INFINITY, INFINITY, INFINITY};
    float max[3] = {-INFINITY, -INFINITY, -INFINITY};
    void add(const float p[3]) {
        for (int c = 0; c < 3; ++c) min[c] = std::min(min[c], p[c]), max[c] = std::max(max[c], p[c]);
    }
    void add(const NmAccelBox &b) {
        for (int c = 0; c < 3; ++c) min[c] = std::min(min[c], b.min[c]), max[c] = std::max(max[c], b.max[c]);
    }
    float half_area() const {
        const float x = max[0] - min[0], y = max[1] - min[1], z = max[2] - min[2];
        return x < 0 ? 0 : x * y + y * z + z * x;
    }
    bool empty() const { return !(max[0] >= min[0]); }
};

// How many nodes `leaves` primitives or instances need at most. An internal node of the encoder either has eight children or nothing but
// leaves, two at least. With f and p of them there are n + f + p nodes, of which all but the root are a child: 7 f + p <= n - 1,
// and 2 p <= n. More leaf parents are always worth more than the seventh of a full node that each of them costs.
static inline uint64_t nm_accel_max_nodes(uint64_t leaves) {
    if (leaves < 2) return 1;
    const uint64_t p = leaves / 2;
    return leaves + p + (leaves - 1 - p) / 7;
}
static inline uint64_t nm_accel_nodes_offset(uint64_t nodes, uint64_t instances) {
    return (sizeof(NmAccelHeader) + instances * sizeof(NmAccelInstance) + 4 * nodes + NM_ACCEL_NODE_BYTES - 1) / NM_ACCEL_NODE_BYTES * NM_ACCEL_NODE_BYTES;
}
static inline uint64_t nm_accel_bytes_of_nodes(uint64_t nodes, uint64_t instances) { return nm_accel_nodes_offset(nodes, instances) + nodes * NM_ACCEL_NODE_BYTES; }
static inline uint64_t nm_accel_max_bytes(uint64_t primitives) { return nm_accel_bytes_of_nodes(nm_accel_max_nodes(primitives), 0); }
static inline uint64_t nm_accel_max_bytes_of_instances(uint64_t instances) { return nm_accel_bytes_of_nodes(nm_accel_max_nodes(instances), instances); }

// A primitive with a coordinate that is not a number, infinite or so large that differences and rounding could leave the range of
// a float cannot be hit, and must not spoil the boxes of the others. Neither can a box whose corners are the wrong way round.
static inline bool nm_accel_in_range(float x) { return std::fabs(x) < 0x1p125f; }
static inline bool nm_accel_is_active(const NmAccelPrimitive &t) {
    for (int k = 0; k < (t.box ? 2 : 3); ++k) for (float x : t.v[k]) if (!nm_accel_in_range(x)) return false;
    return !t.box || (t.v[0][0] <= t.v[1][0] && t.v[0][1] <= t.v[1][1] && t.v[0][2] <= t.v[1][2]);
}
static inline NmAccelBox nm_accel_box_of(const NmAccelPrimitive &t) {
    NmAccelBox b;
    if (nm_accel_is_active(t)) for (int k = 0; k < (t.box ? 2 : 3); ++k) b.add(t.v[k]);
    return b;
}

// One MTLAccelerationStructureTriangleGeometryDescriptor or, with `boxes`, MTLAccelerationStructureBoundingBoxGeometryDescriptor.
// A pointer comes with the number of bytes behind it.
struct NmAccelGeometry {
    const uint8_t *vertices = nullptr, *indices = nullptr, *matrix = nullptr; // indices, matrix: may be null
    uint64_t vertex_bytes = 0, index_bytes = 0, matrix_bytes = 0;
    uint64_t stride = 0;    // 0: that of the format
    uint32_t format = 30;   // MTLAttributeFormat, whose numbers are those of MTLVertexFormat; 30 = Float3
    bool index32 = false;
    bool row_major = false; // The matrix is 3 rows of 4 instead of 4 columns of 3
    bool opaque = false;
    bool boxes = false;     // `vertices` holds MTLAxisAlignedBoundingBox: 24 bytes, the lower corner and the upper one
    uint64_t count = 0;     // of triangles or boxes
    uint32_t table_offset = 0; // intersectionFunctionTableOffset
};

// Twelve floats: 4 columns of 3, or 3 rows of 4
static inline void nm_accel_read_matrix(const uint8_t *from, bool row_major, float (*m)[4]) {
    for (int i = 0; i < 12; ++i) std::memcpy(row_major ? &m[i / 4][i % 4] : &m[i % 3][i / 3], from + 4 * i, 4);
}

// How many things of `size` bytes, `stride` apart, lie in `bytes` bytes
static inline uint64_t nm_accel_fit(uint64_t bytes, uint64_t size, uint64_t stride) { return bytes < size ? 0 : (bytes - size) / stride + 1; }

// Adds the primitives of a geometry. The count is only what a program says: no memory is asked for more primitives than the buffers
// hold, and those behind the end of a buffer, which nothing could hit, are left out; whoever wants to know compares the counts. A
// triangle with an index of no vertex stays in the list, where nothing hits it. False: a vertex format that has no positions, no
// matrix, too many primitives, no memory.
static inline bool nm_accel_read(const NmAccelGeometry &g, uint32_t number, NmAccelArray<NmAccelPrimitive> *out, const char **why = nullptr) {
    if (g.count > kNmAccelMaxPrimitives - std::min<uint64_t>(out->size(), kNmAccelMaxPrimitives)) return nm_accel_fail(why, "too many primitives");
    if (g.boxes) {
        const uint64_t stride = g.stride ? g.stride : 24, count = std::min(g.count, nm_accel_fit(g.vertex_bytes, 24, stride));
        if (!out->reserve(out->size() + count)) return nm_accel_fail(why, kNmAccelNoMemory);
        for (uint64_t i = 0; i < count; ++i) {
            NmAccelPrimitive r{{{NAN}}, static_cast<uint32_t>(i), number, g.opaque, true, g.table_offset};
            std::memcpy(r.v, g.vertices + i * stride, 24);
            out->push_back(r);
        }
        return true;
    }
    const nm_vertex::Format format = nm_vertex::vertex_format(g.format);
    const uint64_t size = format.bytes(), stride = g.stride ? g.stride : size;
    if (!size || format.integers()) return nm_accel_fail(why, "a vertex format without positions");
    float m[3][4] = {};
    if (g.matrix && g.matrix_bytes < 48) return nm_accel_fail(why, "no matrix at this place of its buffer");
    if (g.matrix) nm_accel_read_matrix(g.matrix, g.row_major, m);
    const uint32_t index_size = g.index32 ? 4 : 2;
    const uint64_t vertices = nm_accel_fit(g.vertex_bytes, size, stride), count = std::min(g.count, (g.indices ? g.index_bytes / index_size : vertices) / 3);
    if (!out->reserve(out->size() + count)) return nm_accel_fail(why, kNmAccelNoMemory);
    for (uint64_t t = 0; t < count; ++t) {
        NmAccelPrimitive r{{}, static_cast<uint32_t>(t), number, g.opaque, false, g.table_offset};
        for (uint64_t k = 0; k < 3; ++k) {
            uint64_t vertex = 3 * t + k;
            if (g.indices) {
                uint32_t index = 0;
                std::memcpy(&index, g.indices + vertex * index_size, index_size);
                vertex = index;
            }
            float p[4] = {NAN, NAN, NAN, 1};
            if (vertex < vertices) {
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

static constexpr uint32_t kLeaf = 1u << 31; // In a child: the rest is the number of the primitive, else of the internal node

struct Internal {
    NmAccelBox box;
    uint32_t child[2];
};

struct Tree {
    NmAccelArray<uint32_t> order; // The primitives that are in it
    NmAccelArray<NmAccelBox> box; // of each primitive
    NmAccelArray<Internal> nodes; // 0 is the root, when there are two primitives or more
};

// From t.box and t.order. False: no memory
static inline bool split(Tree &t) {
    t.nodes.clear();
    if (t.order.size() < 2) return true;
    const auto center = [&](uint32_t i, int axis) { return t.box[i].empty() ? 0 : 0.5f * t.box[i].min[axis] + 0.5f * t.box[i].max[axis]; };

    struct Job { uint32_t first, count, node, slot; };
    NmAccelArray<Job> jobs; // Those that wait have nothing in common, so there are never more of them than primitives
    if (!jobs.reserve(t.order.size()) || !t.nodes.reserve(t.order.size() - 1)) return false;
    jobs.push_back({0, static_cast<uint32_t>(t.order.size()), NM_ACCEL_NO_NODE, 0});
    while (!jobs.empty()) {
        const Job j = jobs.back();
        jobs.pop_back();
        uint32_t *const at = t.order.data() + j.first;
        if (j.count == 1) {
            t.nodes[j.node].child[j.slot] = kLeaf | at[0];
            continue;
        }
        const uint32_t me = static_cast<uint32_t>(t.nodes.size());
        t.nodes.push_back({});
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
        const auto bin_of = [&](uint32_t i, int axis) {
            const float extent = centers.max[axis] - centers.min[axis];
            const float place = (center(i, axis) - centers.min[axis]) / extent * kBins;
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
    return true;
}

static inline bool make_tree(std::span<const NmAccelPrimitive> primitives, Tree &t) {
    t.order.clear();
    if (!t.order.reserve(primitives.size()) || !t.box.resize(primitives.size())) return false;
    for (uint32_t i = 0; i < primitives.size(); ++i) {
        t.box[i] = nm_accel_box_of(primitives[i]);
        if (!t.box[i].empty()) t.order.push_back(i);
    }
    return split(t);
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

// A child with an empty box gets one that nothing hits, like those that are not there.
static inline void encode_internal(NmAccelInternal *node, const NmAccelBox *children, uint32_t count, uint32_t first_child, uint32_t type) {
    NmAccelBox all;
    for (uint32_t i = 0; i < count; ++i) all.add(children[i]);
    std::memset(node, 0, sizeof *node);
    node->first_child = first_child;
    node->child_count = static_cast<uint8_t>(count);
    node->type = static_cast<uint16_t>(type >> 16);
    for (uint32_t i = 0; i < NM_ACCEL_WIDTH; ++i) if (i >= count || children[i].empty()) std::memset(node->mantissas[i][0], 0xff, 3);
    for (int c = 0; c < 3 && !all.empty(); ++c) {
        node->bases[c] = to_bfloat_round_down(all.min[c]);
        const float base = std::bit_cast<float>(uint32_t(node->bases[c]) << 16);
        // The largest offset gets 8 bits. Rounding it up to them may increase the exponent.
        const uint32_t exponent = (std::bit_cast<uint32_t>(subtract_round_up(all.max[c], base)) + 0xffff) >> 23;
        node->exponents[c] = static_cast<uint8_t>(exponent);
        for (uint32_t i = 0; i < count; ++i) {
            if (children[i].empty()) continue;
            const float low = subtract_round_down(children[i].min[c], base), high = subtract_round_up(children[i].max[c], base);
            const uint32_t low_shift = 16 + exponent - (std::bit_cast<uint32_t>(low) >> 23);
            const uint32_t high_shift = 16 + exponent - (std::bit_cast<uint32_t>(high) >> 23);
            node->mantissas[i][0][c] = static_cast<uint8_t>(low_shift >= 32 ? 0 : extract_mantissa(low) >> low_shift);
            node->mantissas[i][1][c] = static_cast<uint8_t>(high_shift >= 32 ? extract_mantissa(high) != 0
                                                                             : (extract_mantissa(high) + ((1u << high_shift) - 1)) >> high_shift);
        }
    }
}

static inline void encode_leaf(NmAccelLeaf *node, const NmAccelPrimitive &t) {
    std::memset(node, 0, sizeof *node);
    node->id = t.primitive;
    std::memcpy(node->vertices, t.v, t.box ? 24 : 36);
    node->geometry = t.geometry;
    node->table_offset = t.table_offset;
    node->type = NM_ACCEL_NODE_LEAF | (t.opaque ? 0u : static_cast<uint32_t>(NM_ACCEL_NODE_NON_OPAQUE)) | (t.box ? static_cast<uint32_t>(NM_ACCEL_NODE_BOX) : 0u);
}

static inline NmAccelHeader read_header(const void *memory) {
    NmAccelHeader h;
    std::memcpy(&h, memory, sizeof h);
    return h;
}
// Whether the `bytes` bytes that the GPU sees at `address` begin with a structure that was built there. In a heap there may be anything.
static inline bool is_built(const void *memory, uint64_t bytes, uint64_t address) {
    if (bytes < sizeof(NmAccelHeader)) return false;
    const NmAccelHeader h = read_header(memory);
    return h.self == address && h.node_count > 0 && h.instance_count <= kNmAccelMaxPrimitives && h.size <= bytes && h.nodes == address + nm_accel_nodes_offset(h.node_count, h.instance_count) &&
           h.size == nm_accel_bytes_of_nodes(h.node_count, h.instance_count);
}
static inline void set_bounds(NmAccelHeader &h, const NmAccelBox &b) {
    for (int c = 0; c < 3; ++c) h.bounds_min[c] = b.empty() ? 0 : b.min[c], h.bounds_max[c] = b.empty() ? 0 : b.max[c];
}

// Writes the parents, the nodes and the header without its flags to `memory`, which holds `bytes` bytes and which the GPU sees at
// `address`, a multiple of 64. leaf(node, i) writes the leaf for primitive i. `type` is that of all internal nodes. Returns the
// bytes that are used. 0: not enough memory, there or for the work; nothing was written.
template <class Leaf>
static inline uint64_t encode(const Tree &tree, uint32_t type, uint64_t instances, const Leaf &leaf, void *memory, uint64_t bytes, uint64_t address, const char **why) {
    // Each internal node with the number of its first child. The children are numbered in the order in which this gets to them.
    struct Wide { uint32_t number, first_child, count, child[NM_ACCEL_WIDTH]; };
    NmAccelArray<Wide> wide; // All nodes that are no leaves
    if (!wide.reserve(nm_accel_max_nodes(tree.order.size()) - tree.order.size())) return nm_accel_fail(why, kNmAccelNoMemory);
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

    const uint64_t offset = nm_accel_nodes_offset(nodes, instances), used = nm_accel_bytes_of_nodes(nodes, instances);
    if (used > bytes) return nm_accel_fail(why, kNmAccelTooSmall);
    uint8_t *const root = static_cast<uint8_t *>(memory) + offset;
    const auto set_parent = [&](uint32_t child, uint32_t parent) { std::memcpy(root - uint64_t(child) * 4 - 4, &parent, 4); };
    const auto node = [&](uint32_t number) { return static_cast<void *>(root + uint64_t(number) * NM_ACCEL_NODE_BYTES); };

    NmAccelBox all;
    for (uint32_t i : tree.order) all.add(tree.box[i]);
    set_parent(0, NM_ACCEL_NO_NODE);
    if (tree.order.empty()) encode_internal(static_cast<NmAccelInternal *>(node(0)), nullptr, 0, 0, type);
    else if (tree.order.size() == 1) leaf(static_cast<NmAccelLeaf *>(node(0)), tree.order[0]);
    for (const Wide &n : wide) {
        NmAccelBox children[NM_ACCEL_WIDTH];
        for (uint32_t i = 0; i < n.count; ++i) {
            const uint32_t which = n.child[i] & ~kLeaf;
            children[i] = n.child[i] & kLeaf ? tree.box[which] : tree.nodes[which].box;
            set_parent(n.first_child + i, n.number);
            if (n.child[i] & kLeaf) leaf(static_cast<NmAccelLeaf *>(node(n.first_child + i)), which);
        }
        encode_internal(static_cast<NmAccelInternal *>(node(n.number)), children, n.count, n.first_child, type);
    }

    NmAccelHeader h{};
    set_bounds(h, all);
    h.nodes = address + offset;
    h.compacted_size = h.size = used;
    h.instance_count = instances;
    h.self = address;
    h.node_count = nodes;
    std::memcpy(memory, &h, sizeof h);
    return used;
}

// New contents for the leaves; the tree stays as it is and gets new boxes. leaf(node, box) writes one again and says where it is,
// or returns false: then half of the structure is new, and it becomes one that was never built. The children of a node come behind it.
template <class Leaf> static inline bool refit(void *memory, NmAccelHeader &h, const Leaf &leaf, const char **why) {
    uint8_t *const root = static_cast<uint8_t *>(memory) + (h.nodes - h.self);
    NmAccelArray<NmAccelBox> box;
    if (!box.resize(h.node_count)) return nm_accel_fail(why, kNmAccelNoMemory);
    const auto spoilt = [&] {
        std::memset(memory, 0, sizeof h);
        return nm_accel_fail(why, kNmAccelOthers);
    };
    for (uint32_t n = h.node_count; n-- > 0;) {
        void *const at = root + uint64_t(n) * NM_ACCEL_NODE_BYTES;
        NmAccelLeaf as_leaf;
        std::memcpy(&as_leaf, at, sizeof as_leaf);
        if (as_leaf.type & NM_ACCEL_NODE_LEAF) {
            if (!leaf(static_cast<NmAccelLeaf *>(at), &box[n])) return spoilt();
            continue;
        }
        NmAccelInternal node;
        std::memcpy(&node, at, sizeof node);
        if (!node.child_count) continue;
        if (node.first_child <= n || node.first_child + uint64_t(node.child_count) > h.node_count || node.child_count > NM_ACCEL_WIDTH) return spoilt();
        for (uint32_t i = 0; i < node.child_count; ++i) box[n].add(box[node.first_child + i]);
        encode_internal(static_cast<NmAccelInternal *>(at), &box[node.first_child], node.child_count, node.first_child, uint32_t(node.type) << 16);
    }
    set_bounds(h, box[0]);
    return true;
}

struct Flags { // of a structure, from its primitives
    uint32_t all = NM_ACCEL_ALL_OPAQUE | NM_ACCEL_ALL_NON_OPAQUE | NM_ACCEL_ALL_BOXES;
    void add(const NmAccelPrimitive &t) {
        all &= ~static_cast<uint32_t>(t.opaque ? NM_ACCEL_ALL_NON_OPAQUE : NM_ACCEL_ALL_OPAQUE);
        if (!t.box) all &= ~static_cast<uint32_t>(NM_ACCEL_ALL_BOXES);
    }
};

} // namespace nm_accel

// Builds a structure of primitives and returns its size. nm_accel_max_bytes() of their number are always enough; 0: they are more than
// `bytes`, or there is no memory for the work. What was there before stays then.
static inline uint64_t nm_accel_encode(std::span<const NmAccelPrimitive> primitives, const nm_accel::Tree &tree, void *memory, uint64_t bytes, uint64_t address, const char **why = nullptr) {
    const uint64_t used = nm_accel::encode(tree, 0, 0, [&](NmAccelLeaf *node, uint32_t i) { nm_accel::encode_leaf(node, primitives[i]); }, memory, bytes, address, why);
    if (!used) return 0;
    nm_accel::Flags flags;
    for (uint32_t i : tree.order) flags.add(primitives[i]);
    NmAccelHeader h = nm_accel::read_header(memory);
    h.flags = flags.all;
    std::memcpy(memory, &h, sizeof h);
    return used;
}
static inline uint64_t nm_accel_build(std::span<const NmAccelPrimitive> primitives, void *memory, uint64_t bytes, uint64_t address, const char **why = nullptr) {
    if (primitives.size() > kNmAccelMaxPrimitives) return nm_accel_fail(why, "too many primitives");
    nm_accel::Tree tree;
    if (!nm_accel::make_tree(primitives, tree)) return nm_accel_fail(why, kNmAccelNoMemory);
    return nm_accel_encode(primitives, tree, memory, bytes, address, why);
}

// Moves the primitives of a structure to where `primitives` has them, which are those of nm_accel_read() for the same geometries.
// One that could not be hit when the structure was built is not in it and stays so. False: they are others, or there is no memory for
// the work.
static inline bool nm_accel_refit(std::span<const NmAccelPrimitive> primitives, void *memory, const char **why = nullptr) {
    NmAccelHeader h = nm_accel::read_header(memory);
    if (!h.nodes || h.flags & NM_ACCEL_OF_INSTANCES) return nm_accel_fail(why, kNmAccelOthers);
    NmAccelArray<size_t> first; // of each geometry
    if (!first.resize(primitives.empty() ? 0 : size_t(primitives.back().geometry) + 1)) return nm_accel_fail(why, kNmAccelNoMemory);
    for (size_t i = primitives.size(); i-- > 0;) if (!primitives[i].primitive && primitives[i].geometry < first.size()) first[primitives[i].geometry] = i;
    nm_accel::Flags flags;
    if (!nm_accel::refit(memory, h, [&](NmAccelLeaf *node, NmAccelBox *box) {
            if (node->geometry >= first.size()) return false;
            const uint64_t i = first[node->geometry] + uint64_t(node->id);
            if (i >= primitives.size() || primitives[i].geometry != node->geometry || primitives[i].primitive != node->id) return false;
            NmAccelPrimitive p = primitives[i];
            *box = nm_accel_box_of(p);
            if (box->empty()) std::memset(p.v, 0, sizeof p.v), p.box = false; // A triangle without an area: nothing hits it
            else flags.add(p);
            nm_accel::encode_leaf(node, p);
            return true;
        }, why)) return false;
    h.flags = flags.all;
    std::memcpy(memory, &h, sizeof h);
    return true;
}

// `from` with everything that belongs to it, to where the GPU sees `address`. 0: `bytes` are not enough.
static inline uint64_t nm_accel_copy(const void *from, void *to, uint64_t bytes, uint64_t address) {
    NmAccelHeader h = nm_accel::read_header(from);
    const uint64_t used = h.nodes ? h.size : sizeof h;
    if (used > bytes) return 0;
    std::memmove(to, from, used);
    if (h.nodes) h.nodes = address + (h.nodes - h.self), h.self = address;
    std::memcpy(to, &h, sizeof h);
    return used;
}

// What a descriptor of an instance says
struct NmAccelInstanceOf {
    float object_to_world[3][4];
    uint32_t options; // MTLAccelerationStructureInstanceOptions
    uint32_t mask, table_offset, user_id;
    const void *structure; // what the CPU sees of a structure of primitives that has been built; null: none
};

namespace nm_accel {

// The record for the shader, the leaf for the hardware, and where the instance is in the world. The matrix may have no inverse: a
// program may scale to zero what it wants to hide.
struct Instance { NmAccelInstance record; NmAccelLeaf leaf; NmAccelBox box; };
static inline Instance make_instance(const NmAccelInstanceOf &in, uint32_t number, bool wide_masks) {
    Instance out{};
    NmAccelInstance &r = out.record;
    r.user_id = in.user_id;
    r.flags = in.options << 24;
    r.table_offset = in.table_offset;
    std::memcpy(r.object_to_world, in.object_to_world, sizeof r.object_to_world);
    out.leaf.id = number;
    out.leaf.type = NM_ACCEL_NODE_LEAF | NM_ACCEL_NODE_INSTANCES;
    if (!in.structure) return out;
    const NmAccelHeader h = read_header(in.structure);
    r.structure = h.self;
    r.nodes = h.nodes;

    double m[3][4], inverse[3][4];
    for (int i = 0; i < 12; ++i) m[i / 4][i % 4] = in.object_to_world[i / 4][i % 4];
    const auto minor = [&](int row, int column) { // with its sign
        const int a = (row + 1) % 3, b = (row + 2) % 3, c = (column + 1) % 3, d = (column + 2) % 3;
        return m[a][c] * m[b][d] - m[a][d] * m[b][c];
    };
    const double det = m[0][0] * minor(0, 0) + m[0][1] * minor(0, 1) + m[0][2] * minor(0, 2);
    bool there = h.nodes && (h.flags & (NM_ACCEL_ALL_OPAQUE | NM_ACCEL_ALL_NON_OPAQUE)) != (NM_ACCEL_ALL_OPAQUE | NM_ACCEL_ALL_NON_OPAQUE) && std::fabs(det) > 0;
    for (int i = 0; i < 3 && there; ++i) {
        for (int k = 0; k < 3; ++k) inverse[i][k] = minor(k, i) / det;
        inverse[i][3] = 0 - (inverse[i][0] * m[0][3] + inverse[i][1] * m[1][3] + inverse[i][2] * m[2][3]);
        for (int k = 0; k < 4; ++k) {
            there &= std::fabs(inverse[i][k]) < 0x1p127;
            r.world_to_object[i][k] = there ? static_cast<float>(inverse[i][k]) : 0;
        }
    }
    for (int c = 0; c < 3 && there; ++c) {
        double low = m[c][3], high = m[c][3];
        for (int k = 0; k < 3; ++k) {
            const double a = m[c][k] * h.bounds_min[k], b = m[c][k] * h.bounds_max[k];
            low += std::min(a, b), high += std::max(a, b);
        }
        there = std::fabs(low) < 0x1p124 && std::fabs(high) < 0x1p124;
        if (!there) break;
        // Not smaller than it is, for the box of a floor has no height
        out.box.min[c] = std::nextafter(static_cast<float>(low), -INFINITY);
        out.box.max[c] = std::nextafter(static_cast<float>(high), INFINITY);
    }
    r.mask = there ? wide_masks ? in.mask : in.mask & 0xff : 0;
    if (!r.mask) return out.box = NmAccelBox(), out;
    std::memcpy(out.leaf.vertices, out.box.min, 12);
    std::memcpy(out.leaf.vertices[1], out.box.max, 12);
    uint32_t flags = h.flags & 0xff;
    constexpr uint32_t opacity = NM_ACCEL_ALL_OPAQUE | NM_ACCEL_ALL_NON_OPAQUE; // The same bits as in the options
    if (in.options & opacity) flags = (flags & ~opacity) | (in.options & opacity);
    flags |= (wide_masks ? 0xff : r.mask) << 8;
    std::memcpy(&out.leaf.vertices[2][0], &flags, 4);
    return out;
}

} // namespace nm_accel

// Builds a structure of instances. All of them are in the tree, also those that nothing can hit now: refitting may change that.
// nm_accel_max_bytes_of_instances() of their number are always enough; 0: they are more than `bytes`, or there is no memory for the work.
static inline uint64_t nm_accel_build_instances(std::span<const NmAccelInstanceOf> instances, bool wide_masks, void *memory, uint64_t bytes, uint64_t address, const char **why = nullptr) {
    if (instances.size() > kNmAccelMaxPrimitives) return nm_accel_fail(why, "too many instances");
    NmAccelArray<nm_accel::Instance> made;
    nm_accel::Tree tree;
    if (!made.reserve(instances.size()) || !tree.box.reserve(instances.size()) || !tree.order.reserve(instances.size())) return nm_accel_fail(why, kNmAccelNoMemory);
    for (uint32_t i = 0; i < instances.size(); ++i) {
        made.push_back(nm_accel::make_instance(instances[i], i, wide_masks));
        tree.box.push_back(made.back().box);
        tree.order.push_back(i);
    }
    if (!nm_accel::split(tree)) return nm_accel_fail(why, kNmAccelNoMemory);
    const uint64_t used = nm_accel::encode(tree, NM_ACCEL_NODE_INSTANCES, instances.size(), [&](NmAccelLeaf *node, uint32_t i) { std::memcpy(node, &made[i].leaf, sizeof *node); },
                                           memory, bytes, address, why);
    if (!used) return 0;
    NmAccelHeader h = nm_accel::read_header(memory);
    h.flags = NM_ACCEL_OF_INSTANCES | (wide_masks ? static_cast<uint32_t>(NM_ACCEL_WIDE_MASKS) : 0u);
    std::memcpy(memory, &h, sizeof h);
    for (size_t i = 0; i < made.size(); ++i) std::memcpy(static_cast<uint8_t *>(memory) + sizeof h + i * sizeof(NmAccelInstance), &made[i].record, sizeof(NmAccelInstance));
    return used;
}
// False: it is another number of instances, or there is no memory for the work
static inline bool nm_accel_refit_instances(std::span<const NmAccelInstanceOf> instances, void *memory, const char **why = nullptr) {
    NmAccelHeader h = nm_accel::read_header(memory);
    if (!h.nodes || !(h.flags & NM_ACCEL_OF_INSTANCES) || h.instance_count != instances.size()) return nm_accel_fail(why, kNmAccelOthers);
    if (!nm_accel::refit(memory, h, [&](NmAccelLeaf *node, NmAccelBox *box) {
            const uint32_t i = node->id;
            if (i >= instances.size()) return false;
            const nm_accel::Instance made = nm_accel::make_instance(instances[i], i, h.flags & NM_ACCEL_WIDE_MASKS);
            std::memcpy(node, &made.leaf, sizeof *node);
            std::memcpy(static_cast<uint8_t *>(memory) + sizeof h + i * sizeof(NmAccelInstance), &made.record, sizeof(NmAccelInstance));
            *box = made.box;
            return true;
        }, why)) return false;
    std::memcpy(memory, &h, sizeof h);
    return true;
}

#endif

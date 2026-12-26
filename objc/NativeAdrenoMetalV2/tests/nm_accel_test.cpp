// SPDX-License-Identifier: MIT
// Host test of nm_accel.h: is the tree complete, do the boxes in the nodes contain everything below them, and does a ray find
// the nearest triangle through it. The nodes are read by ray_model.hpp, which was written from their description, and the
// nearest triangle comes from testing all of them with another formula. Build and run:
//   c++ -std=c++20 -Wall -Wextra -I../../schema/include tests/nm_accel_test.cpp -o /tmp/nm_accel_test && /tmp/nm_accel_test
#include <cstddef>
#include <cstdlib>
static size_t g_asked = 0, g_largest = 0, g_fails_at = ~size_t(0); // The number of requests for memory, the largest one, and the one that gets none
static void *test_realloc(void *p, size_t bytes) {
    g_largest = g_largest < bytes ? bytes : g_largest;
    return g_asked++ == g_fails_at ? nullptr : std::realloc(p, bytes);
}
#define NM_ACCEL_REALLOC test_realloc
#define NM_ACCEL_FREE std::free
#include "../nm_accel.h"
#include "../nm_ray_switch.h"
#include "../../../cpp/air-to-nir/tests/ray_model.hpp"

#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <string>

using namespace nm::air::test;

static int g_failed = 0;
static bool check(bool ok, const std::string &what) {
    if (!ok && ++g_failed < 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return ok;
}

using Triangles = std::vector<NmAccelPrimitive>; // and boxes
static Vec corner(const NmAccelPrimitive &t, int k) { return {t.v[k][0], t.v[k][1], t.v[k][2]}; }

struct Built {
    std::vector<uint64_t> memory; // With a guard behind what the structure may use
    uint64_t used = 0;
    static constexpr uint64_t kAddress = 0x4000001000;
    uint8_t *bytes() { return reinterpret_cast<uint8_t *>(memory.data()); }
    NmAccelHeader header() {
        NmAccelHeader h;
        std::memcpy(&h, bytes(), sizeof h);
        return h;
    }
    RayNode node(uint32_t n) { return {reinterpret_cast<const uint32_t *>(bytes() + (header().nodes - kAddress) + 64ull * n)}; }
    uint32_t parent(uint32_t n) {
        uint32_t p;
        std::memcpy(&p, bytes() + (header().nodes - kAddress) - 4ull * n - 4, 4);
        return p;
    }
};

static Built build(const Triangles &t) {
    Built b;
    const uint64_t most = nm_accel_max_bytes(t.size());
    b.memory.assign(most / 8 + 8, 0xa5a5a5a5a5a5a5a5ull);
    b.used = nm_accel_build(t, b.memory.data(), most, Built::kAddress);
    check(b.used != 0 && b.used <= most, "the size that is asked for is enough");
    for (uint64_t i = b.used; i < b.memory.size() * 8; ++i)
        if (!check(b.bytes()[i] == 0xa5, "nothing is written behind the end")) break;
    return b;
}

struct Box { Vec low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300}; };

// Walks through all nodes below `n`; returns the box around their triangles.
static void contain(Box &box, const Vec &p) { for (int c = 0; c < 3; ++c) box.low[c] = std::min(box.low[c], p[c]), box.high[c] = std::max(box.high[c], p[c]); }
static Box walk(Built &b, const Triangles &t, uint32_t n, uint32_t nodes, std::set<uint32_t> &seen, std::set<uint32_t> &found, int depth, int &deepest) {
    Box box;
    deepest = std::max(deepest, depth);
    if (!check(n < nodes, "a node number inside of the structure") || !check(seen.insert(n).second, "a node has one parent")) return box;
    const RayNode node = b.node(n);
    check(!node.instances() && node.extra_primitives() == 0, "type of a node");
    if (node.leaf()) {
        uint32_t i = 0; // Triangles are numbered in the order of the list, so (geometry, primitive) names one
        while (i < t.size() && !(t[i].primitive == node.word[0] && t[i].geometry == node.word[10])) ++i;
        if (!check(i < t.size(), "a leaf is one of the triangles")) return box;
        check(found.insert(i).second, "each triangle once");
        if (!nm_accel_is_active(t[i])) { // It could be hit once
            check(!node.box_primitive() && node.vertex(0) == node.vertex(1) && node.vertex(0) == node.vertex(2), "a triangle that nothing hits any more");
            return box;
        }
        check(node.non_opaque() == !t[i].opaque && node.box_primitive() == t[i].box, "opaque or not, a box or not");
        check(node.word[11] == t[i].table_offset, "the place in a table of functions");
        for (int k = 0; k < (t[i].box ? 2 : 3); ++k) check(node.vertex(static_cast<uint32_t>(k)) == corner(t[i], k), "the vertices of a leaf"), contain(box, corner(t[i], k));
        return box;
    }
    const uint32_t count = node.children();
    check(count >= (n ? 2u : 0u) && count <= 8, "number of children");
    Box in[8];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t child = node.word[0] + i;
        if (child < nodes) check(b.parent(child) == n, "the parent of a node");
        in[i] = walk(b, t, child, nodes, seen, found, depth + 1, deepest);
        if (in[i].low[0] <= in[i].high[0]) contain(box, in[i].low), contain(box, in[i].high);
    }
    for (uint32_t i = 0; i < 8; ++i)
        for (uint32_t c = 0; c < 3; ++c) {
            const double low = node.bound(i, 0, c), high = node.bound(i, 1, c);
            if (i >= count || in[i].low[0] > in[i].high[0]) {
                check(node.bits(80 + 8 * (6 * i + c), 8) > node.bits(80 + 8 * (6 * i + 3 + c), 8), "a child that is not there has no box");
                continue;
            }
            check(low <= in[i].low[c] && high >= in[i].high[c], "the box of a child contains it");
            // and is not much larger: 1/128 of the parent for the 8 bits, 1/64 of the larger coordinate for the base
            const double slack = (box.high[c] - box.low[c]) / 32 + std::max(std::fabs(box.low[c]), std::fabs(box.high[c])) / 32 + 1e-37;
            check(low >= in[i].low[c] - slack && high <= in[i].high[c] + slack, "the box of a child is close to it");
        }
    return box;
}

struct Hit { double t = -1; uint32_t primitive = 0, geometry = 0; };

static Hit trace(Built &b, const float ray[8], uint64_t *tests) {
    float r[8];
    std::copy(ray, ray + 8, r);
    Hit hit;
    std::vector<uint32_t> stack{0};
    while (!stack.empty()) {
        const uint32_t n = stack.back();
        stack.pop_back();
        const RayNode node = b.node(n);
        const std::array<uint32_t, 5> a = ray_intersection(node, r, 0xf);
        ++*tests;
        const uint32_t count = a[0] >> 4 & 15;
        if (!count) continue;
        if (node.leaf()) {
            // For a box the instruction says only that there is something: the test takes the place where the ray enters it
            const double t = node.box_primitive() ? enters_box(node.vertex(0), node.vertex(1), {r[0], r[1], r[2]}, {r[4], r[5], r[6]}, r[3], r[7]) : std::bit_cast<float>(a[2]);
            hit = {t, a[1], node.word[10]};
            r[7] = static_cast<float>(t);
        } else {
            for (uint32_t i = 0; i < count; ++i) stack.push_back(a[1] + (a[3] >> (8 + 3 * i) & 7)); // The nearest comes last
        }
    }
    return hit;
}

static double distance(const NmAccelPrimitive &t, const float ray[8]) {
    if (t.box) return enters_box(corner(t, 0), corner(t, 1), {ray[0], ray[1], ray[2]}, {ray[4], ray[5], ray[6]}, ray[3], ray[7]);
    const double d = hits_triangle(corner(t, 0), corner(t, 1), corner(t, 2), {ray[0], ray[1], ray[2]}, {ray[4], ray[5], ray[6]});
    return d >= ray[3] && d <= ray[7] ? d : -1;
}

// reach: how far from zero the rays start; 0: near the triangle that they go to, as far as fifty times its size
static void test(const std::string &name, const Triangles &t, std::mt19937 &random, float reach, int rays, Built *made = nullptr, uint32_t gone = 0) {
    Built b = made ? *made : build(t);
    uint32_t active = 0, boxes = 0, opaque = 0;
    for (const NmAccelPrimitive &x : t) if (nm_accel_is_active(x)) ++active, boxes += x.box, opaque += x.opaque;
    const NmAccelHeader h = b.header();
    check(h.nodes % 64 == 0 && h.self == Built::kAddress && h.size == b.used && h.compacted_size == b.used && h.instance_count == 0, name + ": header");
    check(h.flags == ((opaque == active ? 4u : 0u) | (opaque == 0 ? 8u : 0u) | (boxes == active ? 64u : 0u)), name + ": what all primitives have in common");
    const uint32_t nodes = static_cast<uint32_t>((b.used - (h.nodes - Built::kAddress)) / 64);
    check(h.node_count == nodes, name + ": number of nodes");
    std::set<uint32_t> seen, found;
    int deepest = 0;
    const Box box = walk(b, t, 0, nodes, seen, found, 0, deepest);
    check(seen.size() == nodes, name + ": every node is used");
    check(found.size() == active + gone, name + ": every triangle that can be hit is there");
    check(b.parent(0) == 0xffffffffu, name + ": the root has no parent");
    for (int c = 0; c < 3 && active; ++c) check(h.bounds_min[c] == box.low[c] && h.bounds_max[c] == box.high[c], name + ": bounds");

    std::uniform_real_distribution<float> u(-1, 1);
    uint64_t tests = 0;
    int hits = 0;
    for (int i = 0; i < rays; ++i) {
        // From somewhere towards a point near a triangle, or along an axis
        float ray[8] = {u(random) * reach, u(random) * reach, u(random) * reach, 0, 0, 0, 0, INFINITY};
        if (i % 4 == 3) ray[4 + i / 4 % 3] = u(random) < 0 ? -1.f : 1.f;
        else {
            float to[3] = {u(random) * reach, u(random) * reach, u(random) * reach};
            if (active) {
                uint32_t which;
                do which = static_cast<uint32_t>(random() % t.size()); while (!nm_accel_is_active(t[which]));
                const float a = std::fabs(u(random)), c = std::fabs(u(random)) * (1 - a);
                for (int k = 0; k < 3; ++k) to[k] = t[which].box ? t[which].v[0][k] * a + t[which].v[1][k] * (1 - a) : t[which].v[0][k] * a + t[which].v[1][k] * c + t[which].v[2][k] * (1 - a - c);
                const float size = std::fabs(t[which].v[1][0] - t[which].v[0][0]) * 50;
                for (int k = 0; k < 3 && reach == 0; ++k) ray[k] = to[k] + u(random) * size;
            }
            for (int k = 0; k < 3; ++k) ray[4 + k] = to[k] - ray[k];
        }
        if (i % 3 == 1) ray[7] = 1.0f + u(random);
        if (i % 5 == 2) ray[3] = 0.5f + 0.4f * u(random);
        const Hit hit = trace(b, ray, &tests);
        double nearest = -1;
        for (const NmAccelPrimitive &x : t) {
            if (!nm_accel_is_active(x)) continue;
            const double d = distance(x, ray);
            if (d >= 0 && (nearest < 0 || d < nearest)) nearest = d;
        }
        // At the edge of a triangle the two formulas may differ: the ray counts only when no neighbour decides it
        if ((hit.t < 0) != (nearest < 0) || std::fabs(hit.t - nearest) > 1e-4 * (1 + nearest)) {
            double closest_edge = 1e9;
            for (const NmAccelPrimitive &x : t) {
                if (!nm_accel_is_active(x)) continue;
                const Vec d{ray[4], ray[5], ray[6]}, o{ray[0], ray[1], ray[2]};
                const Vec a = corner(x, 0) - o, bb = corner(x, 1) - o, c = corner(x, 2) - o;
                const double p = dot(d, cross(c, bb)), q = dot(d, cross(a, c)), r = dot(d, cross(bb, a)), s = std::fabs(p) + std::fabs(q) + std::fabs(r);
                if (s > 0) closest_edge = std::min({closest_edge, std::fabs(p) / s, std::fabs(q) / s, std::fabs(r) / s});
            }
            check(closest_edge < 1e-9, name + ": ray " + std::to_string(i) + " hits at " + std::to_string(hit.t) + ", nearest " + std::to_string(nearest));
        } else if (hit.t >= 0) {
            ++hits;
            bool there = false;
            for (const NmAccelPrimitive &x : t)
                there |= x.primitive == hit.primitive && x.geometry == hit.geometry && std::fabs(distance(x, ray) - hit.t) <= 1e-4 * (1 + hit.t);
            check(there, name + ": the triangle it names is there");
        }
    }
    std::printf("%s: %u of %zu primitives, %u nodes of at most %llu, depth %d, %d of %d rays hit, %.1f nodes tested for a ray\n", name.c_str(), active, t.size(),
                nodes, (unsigned long long)nm_accel_max_nodes(t.size()), deepest, hits, rays, rays ? double(tests) / rays : 0.0);
}

static Triangles soup(uint32_t count, std::mt19937 &random, float place, float size) {
    std::uniform_real_distribution<float> u(-1, 1);
    Triangles t(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float at[3] = {u(random) * place, u(random) * place, u(random) * place};
        for (auto &p : t[i].v) for (int c = 0; c < 3; ++c) p[c] = at[c] + u(random) * size;
        t[i].primitive = i / 3, t[i].geometry = i % 3, t[i].opaque = i % 2, t[i].table_offset = i % 3 * 5 + 2;
    }
    return t;
}

static bool read(const NmAccelGeometry &g, uint32_t number, Triangles *out, const char **why = nullptr) {
    NmAccelArray<NmAccelPrimitive> t;
    const bool ok = nm_accel_read(g, number, &t, why);
    out->insert(out->end(), t.begin(), t.end());
    return ok;
}

static void test_read() {
    const float v[] = {0, 0, 0, 9, 1, 0, 0, 9, 0, 1, 0, 9, 1, 1, 5, 9}; // Stride 16
    const uint16_t i16[] = {0, 1, 2, 1, 3, 2, 0, 1, 40};
    const uint32_t i32[] = {0, 1, 2, 1, 3, 2, 0, 1, 0x10000001};
    const auto bytes = [](const auto &a) { return reinterpret_cast<const uint8_t *>(a); };
    for (bool wide : {false, true}) {
        NmAccelGeometry g;
        g.vertices = bytes(v), g.vertex_bytes = sizeof v, g.stride = 16, g.opaque = true;
        g.indices = wide ? bytes(i32) : bytes(i16), g.index_bytes = wide ? sizeof i32 : sizeof i16, g.index32 = wide;
        g.count = 4, g.table_offset = 11;
        Triangles t;
        check(read(g, 7, &t) && t.size() == 3, "indexed triangles, of which the last one has no indices");
        check(t[1].v[1][0] == 1 && t[1].v[1][1] == 1 && t[1].v[1][2] == 5 && t[1].v[2][1] == 1 && t[1].primitive == 1 && t[1].geometry == 7 && t[1].opaque && t[1].table_offset == 11, "an index");
        check(nm_accel_is_active(t[0]) && nm_accel_is_active(t[1]) && !nm_accel_is_active(t[2]), "an index of no vertex");
    }
    // Columns: x' = 2 y + 10, y' = 3 z + 20, z' = 4 x + 30, once by columns and once by rows
    const float columns[] = {0, 0, 4, 2, 0, 0, 0, 3, 0, 10, 20, 30}, rows[] = {0, 2, 0, 10, 0, 0, 3, 20, 4, 0, 0, 30};
    for (bool row_major : {false, true}) {
        const float p[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        NmAccelGeometry g;
        g.vertices = bytes(p), g.vertex_bytes = sizeof p, g.count = 1; // The stride is that of the format
        g.matrix = row_major ? bytes(rows) : bytes(columns), g.matrix_bytes = 48, g.row_major = row_major;
        Triangles t;
        check(read(g, 0, &t) && t[0].v[0][0] == 14 && t[0].v[0][1] == 29 && t[0].v[0][2] == 34 && t[0].v[2][0] == 26 && t[0].v[2][2] == 58, "a matrix");
        g.matrix_bytes = 47;
        check(!read(g, 0, &t), "a matrix that is not there");
    }
    const uint16_t half[] = {0x3c00, 0xc000, 0x3800, 0, 0, 0, 0, 0, 0}; // 1, -2, 0.5
    NmAccelGeometry g;
    g.vertices = bytes(half), g.vertex_bytes = sizeof half, g.format = 26, g.count = 1;
    Triangles t;
    check(read(g, 0, &t) && t[0].v[0][0] == 1 && t[0].v[0][1] == -2 && t[0].v[0][2] == 0.5f && nm_accel_is_active(t[0]), "vertices of halves");
    g.format = 34;
    check(!read(g, 0, &t), "vertices of integers");
    g.format = 0;
    check(!read(g, 0, &t), "no format");
    g.format = 30, g.count = ~0ull;
    check(!read(g, 0, &t), "too many");
    check(t.size() == 1, "nothing is added when it fails");

    const float b[] = {-1, -2, -3, 1, 2, 3, 99, 0, 0, 0, 5, -1, 5, 99, 7, 8, 9, 7, 8, 9}; // Stride 28
    g = {};
    g.vertices = bytes(b), g.vertex_bytes = sizeof b, g.stride = 28, g.boxes = true, g.count = 4, g.table_offset = 12;
    t.clear();
    check(read(g, 2, &t) && t.size() == 3 && t[0].box && t[0].v[0][2] == -3 && t[0].v[1][1] == 2 && t[0].geometry == 2 && t[2].primitive == 2 && t[2].table_offset == 12, "boxes");
    check(nm_accel_is_active(t[0]) && !nm_accel_is_active(t[1]) && nm_accel_is_active(t[2]), "a box that is none and one without a size");

    // The count is what a program says, the memory for it is asked for only when the buffers have so many
    const float nine[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const uint32_t six[] = {0, 1, 2, 3, 4, 5};
    const struct { bool boxes, indexed; uint64_t bytes, stride, there; } cases[] = {
        {false, false, 72, 0, 2}, {false, false, 71, 0, 1}, {false, false, 35, 0, 0}, {false, false, 0, 0, 0}, {false, false, 40, 14, 1}, {false, false, 39, 14, 0}, {false, false, 72, 1, 20},
        {false, true, 72, 0, 2}, {false, true, 12, 0, 2}, {true, false, 72, 0, 3}, {true, false, 47, 0, 1}, {true, false, 52, 28, 2}, {true, false, 23, 0, 0}};
    for (const auto &c : cases) {
        g = {};
        g.vertices = bytes(nine), g.vertex_bytes = c.bytes, g.stride = c.stride, g.boxes = c.boxes, g.count = kNmAccelMaxPrimitives;
        if (c.indexed) g.indices = bytes(six), g.index_bytes = sizeof six, g.index32 = true;
        t.clear();
        g_largest = 0;
        check(read(g, 0, &t) && t.size() == c.there && g_largest <= 20 * sizeof(NmAccelPrimitive), "of 16777216 primitives there are " + std::to_string(c.there) + ", not " + std::to_string(t.size()) + ", and " + std::to_string(g_largest) + " bytes are asked for");
        g.count = 1;
        t.clear();
        check(read(g, 0, &t) && t.size() == std::min<uint64_t>(c.there, 1), "one primitive of " + std::to_string(c.there));
    }
}

// Each request for memory fails once. Every time there is a reason, what is in the structure stays, and nothing is lost (the sanitizer looks).
static void test_no_memory(std::mt19937 &random) {
    Triangles t = soup(300, random, 10, 1);
    for (uint32_t i = 0; i < t.size(); ++i) t[i].geometry = 0, t[i].primitive = i;
    const uint64_t bytes = nm_accel_max_bytes(t.size()), of_instances = nm_accel_max_bytes_of_instances(40);
    std::vector<uint64_t> part(bytes / 8);
    check(nm_accel_build(t, part.data(), bytes, 0x1000), "a part");
    std::vector<NmAccelInstanceOf> in(40);
    for (size_t i = 0; i < in.size(); ++i) in[i] = {{{1, 0, 0, float(i)}, {0, 1, 0, 0}, {0, 0, 1, 0}}, 0, 0xff, 0, 0, part.data()};
    NmAccelGeometry g;
    g.vertices = reinterpret_cast<const uint8_t *>(t[0].v), g.vertex_bytes = 36, g.count = 1;
    std::vector<uint64_t> triangles(bytes / 8), instances(of_instances / 8);
    const struct { const char *name; std::vector<uint64_t> *memory; std::function<bool(const char **)> work; } all[] = {
        {"a build", &triangles, [&](const char **why) { return nm_accel_build(t, triangles.data(), bytes, 0x1000, why) != 0; }},
        {"a refit", &triangles, [&](const char **why) { return nm_accel_refit(t, triangles.data(), why); }},
        {"a build of instances", &instances, [&](const char **why) { return nm_accel_build_instances(in, false, instances.data(), of_instances, 0x1000, why) != 0; }},
        {"a refit of instances", &instances, [&](const char **why) { return nm_accel_refit_instances(in, instances.data(), why); }},
        {"reading", &triangles, [&](const char **why) { Triangles out; return read(g, 0, &out, why); }}};
    for (const auto &[name, memory, work] : all) {
        size_t failed = 0;
        for (bool done = false; !done; ++failed) {
            const std::vector<uint64_t> before = *memory;
            const char *why = nullptr;
            g_asked = 0, g_fails_at = failed;
            done = work(&why);
            g_fails_at = ~size_t(0);
            if (done) break;
            if (!check(why && std::string(why) == kNmAccelNoMemory && *memory == before, std::string(name) + " without request " + std::to_string(failed) + " for memory: " + (why ? why : "no reason"))) break;
        }
        check(failed > 0, std::string(name) + " asks for memory");
    }
    const char *why = nullptr;
    check(!nm_accel_build(t, triangles.data(), bytes / 2, 0x1000, &why) && why && std::string(why) == kNmAccelTooSmall, "the reason when a structure is too small");
}

static Triangles boxes(uint32_t count, std::mt19937 &random, float place, float size) {
    Triangles t = soup(count, random, place, size);
    for (NmAccelPrimitive &x : t) {
        x.box = true;
        for (int c = 0; c < 3; ++c) if (x.v[0][c] > x.v[1][c]) std::swap(x.v[0][c], x.v[1][c]);
    }
    return t;
}

// The same tree with the primitives elsewhere, and copies of it
static void test_refit(std::mt19937 &random) {
    Triangles t = soup(400, random, 10, 1);
    const Triangles b = boxes(100, random, 10, 1);
    for (uint32_t i = 0; i < 100; ++i) t.push_back(b[i]), t.back().geometry = 3, t.back().primitive = i;
    std::stable_sort(t.begin(), t.end(), [](const NmAccelPrimitive &x, const NmAccelPrimitive &y) { return x.geometry < y.geometry; }); // As nm_accel_read() leaves them
    Built s = build(t);
    std::uniform_real_distribution<float> u(-1, 1);
    for (int step = 0; step < 3; ++step) {
        for (NmAccelPrimitive &x : t) {
            const float by[3] = {u(random), u(random) + 1, u(random)};
            for (auto &v : x.v) for (int c = 0; c < 3; ++c) v[c] += by[c];
            x.opaque = step != 1 && x.primitive % 2, x.table_offset = x.geometry * 7 + static_cast<uint32_t>(step);
        }
        uint32_t gone = 0;
        if (step == 2) for (size_t i = 0; i < t.size(); i += 7) t[i].v[1][1] = NAN, ++gone;
        check(nm_accel_refit(t, s.memory.data()), "refitting");
        test("moved " + std::to_string(step + 1) + " times", t, random, 20, 300, &s, gone);
    }
    Triangles other = t;
    other.pop_back();
    const std::vector<uint64_t> before = s.memory;
    // It is half new then. Nothing may trace rays through that, so it becomes a structure that was never built
    check(!nm_accel_refit(other, s.memory.data()) && !s.header().nodes, "one is missing");
    s.memory = before;
    check(!nm_accel_refit({}, s.memory.data()) && !s.header().nodes, "all are missing");
    s.memory = before;

    check(nm_accel::is_built(s.bytes(), s.used, Built::kAddress), "it is built");
    check(!nm_accel::is_built(s.bytes(), s.used - 1, Built::kAddress) && !nm_accel::is_built(s.bytes(), 100, Built::kAddress), "but not in less memory");
    check(!nm_accel::is_built(s.bytes(), s.used, Built::kAddress + 64), "nor at another address");
    std::vector<uint64_t> anything(s.used / 8, 0x4000001000);
    check(!nm_accel::is_built(anything.data(), s.used, Built::kAddress), "memory with anything in it is no structure");
    std::fill(anything.begin(), anything.end(), 0);
    check(!nm_accel::is_built(anything.data(), s.used, 0), "nor is empty memory");

    // A copy is the same structure at another address: only two words of the header differ
    std::vector<uint64_t> copy(s.used / 8 + 1, 0x7777777777777777ull);
    check(nm_accel_copy(s.memory.data(), copy.data(), s.used - 1, 0x9000) == 0 && copy[0] == 0x7777777777777777ull, "too little memory for a copy");
    check(nm_accel_copy(s.memory.data(), copy.data(), s.used, 0x9000) == s.used && copy.back() == 0x7777777777777777ull, "a copy");
    NmAccelHeader h = s.header(), k;
    std::memcpy(&k, copy.data(), sizeof k);
    check(nm_accel::is_built(copy.data(), s.used, 0x9000), "a copy is built");
    check(k.self == 0x9000 && k.nodes - k.self == h.nodes - h.self && std::equal(copy.begin() + 16, copy.end() - 1, s.memory.begin() + 16), "what a copy has");
    k.self = h.self, k.nodes = h.nodes;
    check(!std::memcmp(&k, &h, sizeof h), "the header of a copy");
    std::vector<uint64_t> nothing(16), to(16, 1);
    check(nm_accel_copy(nothing.data(), to.data(), 128, 0x9000) == 128 && to == nothing, "a copy of what was never built");
}

// ---- Instances

static Matrix some_matrix(std::mt19937 &random, float place, int kind) {
    std::uniform_real_distribution<double> u(-1, 1);
    Matrix m{};
    for (auto &row : m) for (int c = 0; c < 3; ++c) row[c] = kind == 0 ? 0 : u(random) * 2;
    for (int i = 0; i < 3; ++i) m[i][i] += kind == 0 ? 1 : 0.5, m[i][3] = u(random) * place;
    if (kind == 2) for (auto &row : m) row[1] = 0; // Flat: it has no inverse
    for (auto &row : m) for (double &x : row) x = static_cast<float>(x);
    return m;
}

static void test_instances(std::mt19937 &random) {
    const int kinds = 4;
    std::vector<Triangles> what{soup(60, random, 2, 1), soup(1, random, 1, 2), boxes(20, random, 2, 1), {}};
    for (auto &x : what[1]) x.opaque = true;
    std::vector<Built> of;
    for (const Triangles &t : what) {
        of.push_back(build(t));
        NmAccelHeader h = of.back().header(); // Each at an address of its own
        const uint64_t move = 0x100000 * of.size();
        h.self += move, h.nodes += move;
        std::memcpy(of.back().memory.data(), &h, sizeof h);
    }
    for (const uint32_t count : {0u, 1u, 2u, 9u, 200u, 3000u}) for (const bool wide : {false, true}) {
        std::vector<NmAccelInstanceOf> in(count);
        std::vector<Matrix> to_world(count);
        std::vector<uint64_t> memory;
        uint64_t used = 0;
        const uint64_t most = nm_accel_max_bytes_of_instances(count);
        for (int step = 0; step < 3; ++step) { // Built, then refitted twice
            for (uint32_t i = 0; i < count; ++i) {
                to_world[i] = some_matrix(random, 20, random() % 10 == 0 ? 2 : random() % 3 == 0 ? 0 : 1);
                for (int k = 0; k < 12; ++k) in[i].object_to_world[k / 4][k % 4] = static_cast<float>(to_world[i][k / 4][k % 4]);
                in[i].options = random() % 16;
                if ((in[i].options & 12) == 12) in[i].options &= ~8u;
                in[i].mask = random() % 8 == 0 ? 0x100 : 1u << random() % 8;
                in[i].table_offset = i * 3, in[i].user_id = i ^ 0xabcd;
                const uint32_t which = random() % (kinds + 1);
                in[i].structure = which == kinds ? nullptr : of[which].memory.data();
            }
            if (!step) {
                memory.assign(most / 8 + 8, 0xa5a5a5a5a5a5a5a5ull);
                used = nm_accel_build_instances(in, wide, memory.data(), most, Built::kAddress);
                check(used && used <= most && memory[most / 8] == 0xa5a5a5a5a5a5a5a5ull, "a structure of instances");
            } else check(nm_accel_refit_instances(in, memory.data()), "refitting instances");
            NmAccelHeader h;
            std::memcpy(&h, memory.data(), sizeof h);
            check(h.instance_count == count && h.size == used && h.flags == (0x100u | (wide ? 0x200u : 0u)) && h.nodes % 64 == 0, "header of instances");
            const uint8_t *const root = reinterpret_cast<const uint8_t *>(memory.data()) + (h.nodes - Built::kAddress);

            // Every instance is there once, its box contains all its corners, and its record fits to it
            std::set<uint32_t> found;
            const std::function<Box(uint32_t)> walk_instances = [&](uint32_t n) {
                Box box;
                const RayNode node{reinterpret_cast<const uint32_t *>(root + 64ull * n)};
                if (!check(n < h.node_count && node.instances() && found.size() <= count, "a node of instances")) return box;
                if (!node.leaf()) {
                    for (uint32_t i = 0; i < node.children(); ++i) {
                        const Box in_child = walk_instances(node.word[0] + i);
                        uint32_t parent;
                        std::memcpy(&parent, root - 4ull * (node.word[0] + i) - 4, 4);
                        check(parent == n, "the parent of a node of instances");
                        for (uint32_t c = 0; c < 3; ++c) {
                            if (in_child.low[0] > in_child.high[0]) check(node.bound(i, 0, c) > node.bound(i, 1, c), "nothing hits a child that is not there");
                            else check(node.bound(i, 0, c) <= in_child.low[c] && node.bound(i, 1, c) >= in_child.high[c], "the box around instances");
                        }
                        if (in_child.low[0] <= in_child.high[0]) contain(box, in_child.low), contain(box, in_child.high);
                    }
                    return box;
                }
                const uint32_t i = node.word[0];
                if (!check(i < count && found.insert(i).second, "each instance once")) return box;
                NmAccelInstance record;
                std::memcpy(&record, reinterpret_cast<const uint8_t *>(memory.data()) + 128 * (i + 1), sizeof record);
                check(record.user_id == (i ^ 0xabcd) && record.table_offset == i * 3 && record.flags == in[i].options << 24, "what the program says about an instance");
                uint32_t which = 0;
                while (which < kinds && in[i].structure != of[which].memory.data()) ++which;
                const Matrix &m = to_world[i];
                const Vec x{m[0][0], m[1][0], m[2][0]}, y{m[0][1], m[1][1], m[2][1]}, z{m[0][2], m[1][2], m[2][2]};
                const bool there = which < 3 && dot(cross(x, y), z) != 0 && (wide || in[i].mask < 0x100);
                check(record.mask == (there ? in[i].mask : 0), "mask of an instance");
                if (!there) return check(!(node.word[7] & 0xff00), "nothing hits an instance that is not there"), box;
                check(record.structure == of[which].header().self && record.nodes == of[which].header().nodes, "the structure of an instance");
                Matrix to_object;
                for (int k = 0; k < 12; ++k) to_object[k / 4][k % 4] = record.world_to_object[k / 4][k % 4];
                for (const NmAccelPrimitive &t : what[which]) for (int k = 0; k < (t.box ? 2 : 3); ++k) {
                    const Vec p = corner(t, k), w = apply(m, p, 1), back = apply(to_object, w, 1);
                    contain(box, w);
                    for (int c = 0; c < 3; ++c) check(std::fabs(back[c] - p[c]) < 1e-3 * (1 + std::fabs(p[c])) * std::max(1.0, 1 / std::fabs(dot(cross(x, y), z))), "the way back into an instance");
                }
                for (int c = 0; c < 3; ++c) check(node.vertex(0)[c] <= box.low[c] && node.vertex(1)[c] >= box.high[c], "the box of an instance");
                const uint32_t opacity = in[i].options & 12 ? in[i].options & 12 : which == 1 ? 4 : 0;
                check(node.word[7] == ((wide ? 0xffu : in[i].mask) << 8 | opacity | (which == 2 ? 64 : 0)), "what all in an instance have in common");
                return Box{node.vertex(0), node.vertex(1)};
            };
            walk_instances(0);
            check(found.size() == count, "every instance is there");
            check(nm_accel::is_built(memory.data(), nm_accel_max_bytes_of_instances(count), Built::kAddress), "a structure of instances is built");
        }
        if (count) check(!nm_accel_refit_instances(std::vector<NmAccelInstanceOf>(count + 1), memory.data()), "another number of instances");
        check(!nm_accel_refit({}, memory.data()), "instances are no triangles");
        if (count == 9) check(nm_accel_build_instances(in, wide, memory.data(), 128 * 10, Built::kAddress) == 0, "not enough memory for instances");
    }
    std::printf("instances, moved twice\n");
}

static void test_switch() {
    check(!nm_ray_switch(nullptr, "Blender", nullptr) && !nm_ray_switch(nullptr, "Blender", "debug=0x14e -v") && !nm_ray_switch("", "Blender", ""), "no ray tracing for a program that nobody named");
    check(nm_ray_switch("1", "Blender", nullptr) && !nm_ray_switch("0", "Blender", "nm-rt=Blender") && nm_ray_switch("yes", "Blender", "nm-rt=Blender"), "the environment comes first");
    const char *const words = "-v nm-rt=VFXTool,Blender nm-x=1 xnm-rt=Other nm-rt=Third";
    for (const char *name : {"VFXTool", "Blender", "Third"}) check(nm_ray_switch(nullptr, name, words), std::string("a program with a name in the boot words: ") + name);
    for (const char *name : {"Other", "Blend", "Blender2", "VFXTool,Blender", "nm-x=1", "", "Third "}) check(!nm_ray_switch(nullptr, name, words), std::string("no program of the boot words: ") + name);
    check(!nm_ray_switch(nullptr, nullptr, words) && !nm_ray_switch(nullptr, "a", "nm-rt=") && !nm_ray_switch(nullptr, "a", "nm-rt=,, b"), "boot words without names");
}

int main() {
    test_switch();
    std::mt19937 random(829);
    for (uint32_t n : {0u, 1u, 2u, 3u, 4u, 7u, 8u, 9u, 10u, 15u, 16u, 17u, 33u, 64u, 65u, 200u, 3000u})
        test("soup of " + std::to_string(n), soup(n, random, 10, n > 100 ? 0.5f : 5.f), random, 20, n > 1000 ? 600 : 300);
    test("large triangles", soup(300, random, 1, 30), random, 40, 300);
    test("far from zero", soup(500, random, 1, 0.1f), random, 2, 0);
    Triangles far = soup(500, random, 1, 0.1f);
    for (auto &t : far) for (auto &p : t.v) p[0] += 5000, p[1] -= 70000, p[2] += 0.001f;
    test("moved far away", far, random, 100000, 300);
    Triangles same(100, soup(1, random, 1, 1)[0]);
    for (uint32_t i = 0; i < same.size(); ++i) same[i].primitive = i;
    test("the same triangle a hundred times", same, random, 5, 100);
    Triangles grid; // A flat floor
    for (uint32_t i = 0; i < 40 * 40; ++i) {
        const float x = float(i % 40) - 20, y = float(i / 40) - 20;
        for (uint32_t half = 0; half < 2; ++half) {
            NmAccelPrimitive t{{{x + half, y, 0}, {x + 1, y + half, 0}, {x, y + 1, 0}}, 2 * i + half, 0, true};
            grid.push_back(t);
        }
    }
    test("floor", grid, random, 15, 500);
    Triangles row; // Each a hundredth larger and further away than the one before: no split is even
    for (uint32_t i = 0; i < 1000; ++i) {
        const float s = std::pow(1.05f, float(i)) * 1e-10f;
        row.push_back({{{s, s, s}, {s * 1.04f, s, s}, {s, s * 1.04f, s}}, i, 0, false});
    }
    test("row", row, random, 0, 300);
    Triangles tiny = soup(200, random, 1e-39f, 1e-40f);
    test("numbers without a full mantissa", tiny, random, 1, 0);
    Triangles huge = soup(200, random, 1e37f, 1e36f);
    test("very large numbers", huge, random, 1, 0);
    Triangles holes = soup(100, random, 10, 2);
    for (uint32_t i = 0; i < 100; i += 3) holes[i].v[i / 3 % 3][i % 2] = i % 4 == 0 ? NAN : i % 4 == 1 ? INFINITY : -1e38f;
    test("with triangles that cannot be hit", holes, random, 20, 300);

    test("boxes", boxes(300, random, 10, 1), random, 20, 300);
    Triangles mixed = boxes(50, random, 10, 2);
    for (const NmAccelPrimitive &x : soup(50, random, 10, 2)) mixed.push_back(x), mixed.back().geometry += 3;
    test("boxes and triangles", mixed, random, 20, 300);
    test_refit(random);
    test_instances(random);

    // Too little memory: nothing is touched
    const Triangles t = soup(50, random, 1, 1);
    std::vector<uint64_t> memory(1000, 0x5555555555555555ull);
    check(nm_accel_build(t, memory.data(), 200, 0x1000) == 0 && memory[0] == 0x5555555555555555ull, "not enough memory");
    // The bound on the number of nodes, for every number of triangles that a formula could get wrong
    for (uint32_t n = 1; n < 400; ++n) {
        const Triangles x = soup(n, random, 1, 0.2f);
        nm_accel::Tree tree;
        nm_accel::make_tree(x, tree);
        const uint64_t most = nm_accel_max_bytes(n);
        std::vector<uint64_t> m(most / 8);
        if (!check(nm_accel_encode(x, tree, m.data(), most, 0) != 0, "nodes of " + std::to_string(n) + " triangles")) break;
    }
    test_read();
    test_no_memory(random);
    if (g_failed) return std::fprintf(stderr, "nm_accel_test: %d failures\n", g_failed), 1;
    std::printf("nm_accel_test: PASS\n");
}

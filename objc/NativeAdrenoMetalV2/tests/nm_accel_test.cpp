// SPDX-License-Identifier: MIT
// Host test of nm_accel.h: is the tree complete, do the boxes in the nodes contain everything below them, and does a ray find
// the nearest triangle through it. The nodes are read by ray_model.hpp, which was written from their description, and the
// nearest triangle comes from testing all of them with another formula. Build and run:
//   c++ -std=c++20 -Wall -Wextra -I../../schema/include tests/nm_accel_test.cpp -o /tmp/nm_accel_test && /tmp/nm_accel_test
#include "../nm_accel.h"
#include "../../../cpp/air-to-nir/tests/ray_model.hpp"

#include <cstdio>
#include <random>
#include <set>
#include <string>

using namespace nm::air::test;

static int g_failed = 0;
static bool check(bool ok, const std::string &what) {
    if (!ok && ++g_failed < 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return ok;
}

using Triangles = std::vector<NmAccelTriangle>;
static Vec corner(const NmAccelTriangle &t, int k) { return {t.v[k][0], t.v[k][1], t.v[k][2]}; }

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
        check(node.non_opaque() == !t[i].opaque && !node.box_primitive(), "opaque or not");
        for (int k = 0; k < 3; ++k) {
            check(node.vertex(static_cast<uint32_t>(k)) == corner(t[i], k), "the vertices of a leaf");
            for (int c = 0; c < 3; ++c) box.low[c] = std::min(box.low[c], corner(t[i], k)[c]), box.high[c] = std::max(box.high[c], corner(t[i], k)[c]);
        }
        return box;
    }
    const uint32_t count = node.children();
    check(count >= (n ? 2u : 0u) && count <= 8, "number of children");
    Box in[8];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t child = node.word[0] + i;
        if (child < nodes) check(b.parent(child) == n, "the parent of a node");
        in[i] = walk(b, t, child, nodes, seen, found, depth + 1, deepest);
        for (int c = 0; c < 3; ++c) box.low[c] = std::min(box.low[c], in[i].low[c]), box.high[c] = std::max(box.high[c], in[i].high[c]);
    }
    for (uint32_t i = 0; i < 8; ++i)
        for (uint32_t c = 0; c < 3; ++c) {
            const double low = node.bound(i, 0, c), high = node.bound(i, 1, c);
            if (i >= count) {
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
            hit = {std::bit_cast<float>(a[2]), a[1], node.word[10]};
            r[7] = std::bit_cast<float>(a[2]);
        } else {
            for (uint32_t i = 0; i < count; ++i) stack.push_back(a[1] + (a[3] >> (8 + 3 * i) & 7)); // The nearest comes last
        }
    }
    return hit;
}

static double distance(const NmAccelTriangle &t, const float ray[8]) {
    const double d = hits_triangle(corner(t, 0), corner(t, 1), corner(t, 2), {ray[0], ray[1], ray[2]}, {ray[4], ray[5], ray[6]});
    return d >= ray[3] && d <= ray[7] ? d : -1;
}

// reach: how far from zero the rays start; 0: near the triangle that they go to, as far as fifty times its size
static void test(const std::string &name, const Triangles &t, std::mt19937 &random, float reach, int rays) {
    Built b = build(t);
    uint32_t active = 0;
    for (const NmAccelTriangle &x : t) active += nm_accel_is_active(x);
    const NmAccelHeader h = b.header();
    check(h.nodes % 64 == 0 && h.self == Built::kAddress && h.size == b.used, name + ": header");
    const uint32_t nodes = static_cast<uint32_t>((b.used - (h.nodes - Built::kAddress)) / 64);
    std::set<uint32_t> seen, found;
    int deepest = 0;
    const Box box = walk(b, t, 0, nodes, seen, found, 0, deepest);
    check(seen.size() == nodes, name + ": every node is used");
    check(found.size() == active, name + ": every triangle that can be hit is there");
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
                for (int k = 0; k < 3; ++k) to[k] = t[which].v[0][k] * a + t[which].v[1][k] * c + t[which].v[2][k] * (1 - a - c);
                const float size = std::fabs(t[which].v[1][0] - t[which].v[0][0]) * 50;
                for (int k = 0; k < 3 && reach == 0; ++k) ray[k] = to[k] + u(random) * size;
            }
            for (int k = 0; k < 3; ++k) ray[4 + k] = to[k] - ray[k];
        }
        if (i % 3 == 1) ray[7] = 1.0f + u(random);
        if (i % 5 == 2) ray[3] = 0.5f + 0.4f * u(random);
        const Hit hit = trace(b, ray, &tests);
        double nearest = -1;
        for (const NmAccelTriangle &x : t) {
            if (!nm_accel_is_active(x)) continue;
            const double d = distance(x, ray);
            if (d >= 0 && (nearest < 0 || d < nearest)) nearest = d;
        }
        // At the edge of a triangle the two formulas may differ: the ray counts only when no neighbour decides it
        if ((hit.t < 0) != (nearest < 0) || std::fabs(hit.t - nearest) > 1e-4 * (1 + nearest)) {
            double closest_edge = 1e9;
            for (const NmAccelTriangle &x : t) {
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
            for (const NmAccelTriangle &x : t)
                there |= x.primitive == hit.primitive && x.geometry == hit.geometry && std::fabs(distance(x, ray) - hit.t) <= 1e-4 * (1 + hit.t);
            check(there, name + ": the triangle it names is there");
        }
    }
    std::printf("%s: %u of %zu triangles, %u nodes of at most %llu, depth %d, %d of %d rays hit, %.1f nodes tested for a ray\n", name.c_str(), active, t.size(),
                nodes, (unsigned long long)nm_accel_max_nodes(t.size()), deepest, hits, rays, rays ? double(tests) / rays : 0.0);
}

static Triangles soup(uint32_t count, std::mt19937 &random, float place, float size) {
    std::uniform_real_distribution<float> u(-1, 1);
    Triangles t(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float at[3] = {u(random) * place, u(random) * place, u(random) * place};
        for (auto &p : t[i].v) for (int c = 0; c < 3; ++c) p[c] = at[c] + u(random) * size;
        t[i].primitive = i / 3, t[i].geometry = i % 3, t[i].opaque = i % 2;
    }
    return t;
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
        g.triangles = 4;
        Triangles t;
        check(nm_accel_read(g, 7, &t) && t.size() == 4, "indexed triangles");
        check(t[1].v[1][0] == 1 && t[1].v[1][1] == 1 && t[1].v[1][2] == 5 && t[1].v[2][1] == 1 && t[1].primitive == 1 && t[1].geometry == 7 && t[1].opaque, "an index");
        check(nm_accel_is_active(t[0]) && nm_accel_is_active(t[1]) && !nm_accel_is_active(t[2]) && !nm_accel_is_active(t[3]), "indices and vertices outside of the buffers");
    }
    // Columns: x' = 2 y + 10, y' = 3 z + 20, z' = 4 x + 30, once by columns and once by rows
    const float columns[] = {0, 0, 4, 2, 0, 0, 0, 3, 0, 10, 20, 30}, rows[] = {0, 2, 0, 10, 0, 0, 3, 20, 4, 0, 0, 30};
    for (bool row_major : {false, true}) {
        const float p[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        NmAccelGeometry g;
        g.vertices = bytes(p), g.vertex_bytes = sizeof p, g.triangles = 1; // The stride is that of the format
        g.matrix = row_major ? bytes(rows) : bytes(columns), g.matrix_bytes = 48, g.row_major = row_major;
        Triangles t;
        check(nm_accel_read(g, 0, &t) && t[0].v[0][0] == 14 && t[0].v[0][1] == 29 && t[0].v[0][2] == 34 && t[0].v[2][0] == 26 && t[0].v[2][2] == 58, "a matrix");
        g.matrix_bytes = 47;
        check(!nm_accel_read(g, 0, &t), "a matrix that is not there");
    }
    const uint16_t half[] = {0x3c00, 0xc000, 0x3800, 0, 0, 0, 0, 0, 0}; // 1, -2, 0.5
    NmAccelGeometry g;
    g.vertices = bytes(half), g.vertex_bytes = sizeof half, g.format = 26, g.triangles = 1;
    Triangles t;
    check(nm_accel_read(g, 0, &t) && t[0].v[0][0] == 1 && t[0].v[0][1] == -2 && t[0].v[0][2] == 0.5f && nm_accel_is_active(t[0]), "vertices of halves");
    g.format = 34;
    check(!nm_accel_read(g, 0, &t), "vertices of integers");
    g.format = 0;
    check(!nm_accel_read(g, 0, &t), "no format");
    g.format = 30, g.triangles = ~0ull;
    check(!nm_accel_read(g, 0, &t), "too many");
    check(t.size() == 1, "nothing is added when it fails");
}

int main() {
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
            NmAccelTriangle t{{{x + half, y, 0}, {x + 1, y + half, 0}, {x, y + 1, 0}}, 2 * i + half, 0, true};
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
    if (g_failed) return std::fprintf(stderr, "nm_accel_test: %d failures\n", g_failed), 1;
    std::printf("nm_accel_test: PASS\n");
}

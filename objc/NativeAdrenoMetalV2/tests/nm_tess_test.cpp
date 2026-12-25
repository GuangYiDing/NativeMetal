// SPDX-License-Identifier: BSD-2-Clause-Patent
// nm_tess.h: factors, the division of a patch, vertex formats and records. Expected numbers are worked out here from what the
// formats and Metal's guide say, or are properties a division must have (the triangles cover the patch once, none is turned).
#include "../nm_tess.h"

#include <cstdio>
#include <set>
#include <string>
#include <utility>

using namespace nm_tess;

static int g_failed = 0;
static void check(bool ok, const std::string &what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    g_failed += !ok;
}
static uint16_t half(float f) {  // only of numbers a half holds
    for (uint32_t h = 0; h < 0x10000u; ++h)
        if (half_to_float((uint16_t)h) == f && std::signbit(half_to_float((uint16_t)h)) == std::signbit(f)) return (uint16_t)h;
    std::printf("FAIL %g is no half\n", f);
    std::exit(1);
}
template <class T> static Bytes bytes(const std::vector<T> &v) { return {(const uint8_t *)v.data(), v.size() * sizeof(T)}; }
static std::vector<uint16_t> record(std::initializer_list<float> f) {
    std::vector<uint16_t> r;
    for (float x : f) r.push_back(half(x));
    return r;
}
static State state(uint32_t domain, uint32_t partition, uint32_t most = 64) {
    State s;
    s.domain = domain;
    s.partition = partition;
    s.max_factor = most;
    return s;
}

static void test_numbers() {
    check(half_to_float(0x3c00) == 1.0f && half_to_float(0xc000) == -2.0f && half_to_float(0x0001) == 0x1p-24f &&
              half_to_float(0x7bff) == 65504.0f && std::isinf(half_to_float(0x7c00)) && std::isnan(half_to_float(0x7e00)),
          "half to float");
    bool same = true;
    for (uint32_t h = 0; h < 0x7c00u; ++h) same = same && round_to_half(half_to_float((uint16_t)h)) == half_to_float((uint16_t)h);
    check(same, "a half stays what it is");
    check(round_to_half(2.0005f) == 2.0f && round_to_half(1.0f + 0x1p-11f) == 1.0f && round_to_half(1.0f + 3 * 0x1p-11f) == 1.0f + 0x1p-9f &&
              round_to_half(0x1p-30f) == 0.0f && round_to_half(-0x1p-15f) == -0x1p-15f && std::isinf(round_to_half(70000.0f)),
          "rounding to a half");
}

static void test_factors() {
    const float inf = INFINITY;
    Factors f;
    State s = state(kQuad, kFractionalOdd, 16);
    auto read = [&](std::vector<uint16_t> r, float scale = 0) { return read_factors(s, bytes(r), 0, scale, &f); };
    check(read({half(1.5f), half(2), half(20), 0x7c00, half(0.5f), half(-3)}) && f.edge[0] == 1.5f && f.edge[1] == 2 && f.edge[2] == 16 &&
              f.edge[3] == 16 && f.inside[0] == 1 && f.inside[1] == 1, "factors are clamped to 1 and the maximum");
    bool gone = true;
    for (uint16_t bad : {(uint16_t)0, (uint16_t)0x8000, half(-1), (uint16_t)0xfc00, (uint16_t)0x7e00})
        for (int e = 0; e < 4; ++e) {
            std::vector<uint16_t> r = record({2, 2, 2, 2, 2, 2});
            r[e] = bad;
            gone = gone && !read(r);
        }
    check(gone, "an edge factor of 0, below 0 or NaN discards the patch");
    check(read({half(2), half(2), half(2), half(2), 0x7e00, 0xfc00}) && f.inside[0] == 1 && f.inside[1] == 1, "an inside factor does not");
    check(!read_factors(s, bytes(record({1, 1})), 0, 0, &f), "factors behind the end of the buffer discard the patch");
    s.scaled = true;
    check(read(record({2, 2, 2, 2, 4, 4}), 2.5f) && f.edge[0] == 5 && f.inside[1] == 10, "the scale");
    check(read(record({0.5f, 0.5f, 0.5f, 0.5f, 1, 1}), 2) && f.edge[0] == 1, "the scale comes before the clamp");
    check(!read(record({2, 2, 2, 2, 2, 2}), 0) && !read(record({2, 2, 2, 2, 2, 2}), -1) && !read(record({2, 2, 2, 2, 2, 2}), NAN) &&
              read(record({2, 2, 2, 2, 2, 2}), inf) && f.edge[0] == 16, "scales that discard the patch");
    s = state(kTriangle, kInteger);
    check(read(record({1.25f, 2, 3, 4.5f})) && f.edge[0] == 2 && f.edge[2] == 3 && f.inside[0] == 5, "a triangle has four factors");
}

// Every triangle has the same sense, together they have the area of the domain, and the outline has the vertices the factors ask for.
static bool whole(const State &s, const Mesh &m, std::string *why) {
    double area = 0;
    int turned = 0;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const float *a = &m.points[m.indices[i] * 3u], *b = &m.points[m.indices[i + 1] * 3u], *c = &m.points[m.indices[i + 2] * 3u];
        const double twice = ((double)b[0] - a[0]) * ((double)c[1] - a[1]) - ((double)c[0] - a[0]) * ((double)b[1] - a[1]);
        // u to the right and v up: positive is counter-clockwise.
        if (s.counter_clockwise ? twice < -1e-9 : twice > 1e-9) ++turned;
        area += std::fabs(twice) / 2;
    }
    std::set<std::pair<float, float>> points;
    for (size_t i = 0; i < m.points.size(); i += 3) points.insert({m.points[i], m.points[i + 1]});
    const double want = s.domain == kQuad ? 1.0 : 0.5;
    *why = "area " + std::to_string(area) + ", turned " + std::to_string(turned) + ", points " + std::to_string(points.size()) + " of " +
           std::to_string(m.points.size() / 3);
    // A fractional factor just above a whole one splits a segment into nothing: points may coincide there.
    const bool distinct = points.size() == m.points.size() / 3 || s.partition == kFractionalOdd || s.partition == kFractionalEven;
    return std::fabs(area - want) < 1e-4 && turned == 0 && distinct && m.indices.size() % 3 == 0;
}

static void test_meshes() {
    const auto t = make_tessellator();
    auto mesh = [&](const State &s, std::initializer_list<float> f) {
        Factors x;
        if (!read_factors(s, bytes(record(f)), 0, 0, &x)) std::exit(1);
        return make_mesh(s, x, *t);
    };
    Mesh m = mesh(state(kQuad, kInteger), {1, 1, 1, 1, 1, 1});
    check(m.points.size() == 12 && m.indices.size() == 6, "a quad with factor 1: four points, two triangles");
    m = mesh(state(kQuad, kInteger), {4, 4, 4, 4, 4, 4});
    check(m.points.size() == 75 && m.indices.size() == 96, "a quad with factor 4: 5 x 5 points, 32 triangles");
    m = mesh(state(kQuad, kInteger), {64, 64, 64, 64, 64, 64});
    check(m.points.size() == 3 * 4225 && m.indices.size() == 3 * 8192, "a quad with factor 64");
    m = mesh(state(kTriangle, kInteger), {1, 1, 1, 1});
    check(m.points.size() == 9 && m.indices.size() == 3, "a triangle with factor 1");
    m = mesh(state(kQuad, kPow2), {3, 3, 3, 3, 3, 3});
    check(m.points.size() == 75, "powers of two: 3 becomes 4");
    // Edge 0 is u = 0, edge 1 v = 0, edge 2 u = 1, edge 3 v = 1.
    m = mesh(state(kQuad, kInteger), {2, 3, 4, 5, 6, 7});
    int on[4] = {};
    for (size_t i = 0; i < m.points.size(); i += 3) {
        on[0] += m.points[i] == 0;
        on[1] += m.points[i + 1] == 0;
        on[2] += m.points[i] == 1;
        on[3] += m.points[i + 1] == 1;
    }
    check(on[0] == 3 && on[1] == 4 && on[2] == 5 && on[3] == 6, "each factor on its edge");
    std::set<float> inner_u, inner_v;
    for (size_t i = 0; i < m.points.size(); i += 3)
        if (m.points[i] > 0 && m.points[i] < 1 && m.points[i + 1] > 0 && m.points[i + 1] < 1) {
            inner_u.insert(m.points[i]);
            inner_v.insert(m.points[i + 1]);
        }
    check(inner_u.size() == 5 && inner_v.size() == 6, "the first inside factor divides u, the second v");

    int bad = 0, made = 0;
    std::string why, first;
    for (uint32_t domain : {kTriangle, kQuad})
        for (uint32_t partition : {kPow2, kInteger, kFractionalOdd, kFractionalEven})
            for (bool ccw : {false, true})
                for (float a : {1.0f, 1.5f, 2.0f, 3.25f, 7.0f, 16.0f, 33.5f, 64.0f})
                    for (float b : {1.0f, 2.5f, 5.0f, 63.0f}) {
                        State s = state(domain, partition);
                        s.counter_clockwise = ccw;
                        const Mesh x = domain == kQuad ? mesh(s, {a, b, b, a, a, b}) : mesh(s, {a, b, a, b});
                        ++made;
                        if (!whole(s, x, &why) && !bad++) first = ": domain " + std::to_string(domain) + " partition " + std::to_string(partition) +
                                                                  " factors " + std::to_string(a) + " " + std::to_string(b) + ": " + why;
                    }
    check(bad == 0, std::to_string(made) + " divisions cover their patch once" + first);
}

static void test_formats() {
    struct Case { uint32_t format, size; std::vector<uint8_t> raw; bool floats; std::vector<double> want; };
    const std::vector<Case> cases = {
        {3, 4, {1, 2, 3, 255}, false, {1, 2, 3, 255}}, {3, 4, {1, 2, 3, 255}, true, {1, 2, 3, 255}},
        {4, 2, {0xff, 0x80}, false, {-1, -128, 0, 1}}, {9, 4, {0, 51, 102, 255}, true, {0, 0.2, 0.4, 1}},
        {11, 3, {0x81, 0x80, 127}, true, {-1, -1, 1, 1}}, {42, 4, {255, 51, 0, 102}, true, {0, 0.2, 1, 0.4}},
        {13, 4, {1, 0, 0xff, 0xff}, false, {1, 65535, 0, 1}}, {18, 8, {0xff, 0xff, 1, 0, 0, 0x80, 2, 0}, false, {-1, 1, -32768, 2}},
        {19, 4, {0xff, 0xff, 0, 0}, true, {1, 0, 0, 1}}, {22, 4, {1, 0x80, 0xff, 0x7f}, true, {-1, 1, 0, 1}},
        {25, 4, {0x00, 0x3c, 0x00, 0xc0}, true, {1, -2, 0, 1}}, {28, 4, {0, 0, 0x80, 0x3f}, true, {1, 0, 0, 1}},
        {30, 12, {0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0, 0xc0}, true, {1, 2, -2, 1}}, {33, 8, {0xfe, 0xff, 0xff, 0xff, 7, 0, 0, 0}, false, {-2, 7, 0, 1}},
        {36, 4, {0xff, 0xff, 0xff, 0xff}, false, {4294967295.0, 0, 0, 1}}, {45, 1, {200}, false, {200, 0, 0, 1}}, {48, 1, {0x81}, true, {-1, 0, 0, 1}},
        {51, 2, {0xff, 0xff}, true, {1, 0, 0, 1}}, {53, 2, {0, 0x3c}, true, {1, 0, 0, 1}},
        // 10 bits from the lowest on: 1023, 0, 341, 2 as unsigned; 511, -511, 0, 1 as signed
        {41, 4, {0xff, 0x03, 0x50, 0x95}, true, {1, 0, 341.0 / 1023, 2.0 / 3}}, {40, 4, {0xff, 0x05, 0x08, 0x40}, true, {1, -511.0 / 511, 0, 1}},
        // 11 bits: 1.0 is exponent 15, mantissa 0 = 0x3c0; 10 bits: 0x1e0
        {54, 4, {0xc0, 0x03, 0x1e, 0x78}, true, {1, 1, 1, 1}},
        // mantissas 256, 128, 0 with exponent 16: 256 / 512 * 2 = 1
        {55, 4, {0x00, 0x01, 0x01, 0x80}, true, {1, 0.5, 0, 1}},
    };
    int bad = 0;
    std::string first;
    for (const Case &c : cases) {
        uint32_t out[4];
        std::vector<uint8_t> raw = c.raw;
        raw.resize(16);
        fetch(vertex_format(c.format), raw.data(), c.floats, out);
        bool ok = vertex_format(c.format).bytes() == c.size;
        for (int i = 0; i < 4; ++i) {
            float f;
            memcpy(&f, &out[i], 4);
            ok = ok && (c.floats ? std::fabs(f - c.want[i]) < 1e-6 : out[i] == (uint32_t)(int64_t)c.want[i]);
        }
        if (!ok && !bad++) first = ": format " + std::to_string(c.format);
    }
    check(bad == 0, std::to_string(cases.size()) + " vertex formats" + first);
    check(vertex_format(0).bytes() == 0 && vertex_format(43).bytes() == 0 && vertex_format(56).bytes() == 0, "no other formats");
}

static void test_plan() {
    // Patches of three control points: a uint per control point (location 0), one per patch (location 1).
    State s = state(kTriangle, kInteger);
    s.control_points = 3;
    s.factor_step = kFactorPerPatch;
    s.attributes = {2, 1};
    std::vector<uint32_t> points, tags;
    for (uint32_t i = 0; i < 24; ++i) points.push_back(1000 + i);
    for (uint32_t i = 0; i < 8; ++i) tags.push_back(70 + i);
    std::vector<uint16_t> factors;
    for (float f : {1.0f, 1.0f, 0.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f}) for (int k = 0; k < 4; ++k) factors.push_back(half(f));
    Draw d;
    d.control_points = 3;
    d.first = 1;
    d.count = 4;  // factors 1, 0, 2, 1
    d.factors = bytes(factors);
    d.attributes = {{0, 36, kStepPerControlPoint, 1, 4, bytes(points)}, {1, 36, kStepPerPatch, 1, 4, bytes(tags)}};
    Plan p;
    check(make_plan(s, d, &p) && p.instances.size() == 3 && p.meshes.size() == 2 && p.runs.size() == 3 && p.runs[2].mesh == p.runs[0].mesh &&
              p.runs[1].first_instance == 1 && p.runs[2].first_instance == 2, "one run per change of the factors, in the order of the patches");
    auto lane = [&](const Plan &q, uint32_t instance, uint32_t vector) { return q.records[q.instances[instance].record[0] / 4 + vector * 4]; };
    check(p.instances[1].patch_id == 3 && lane(p, 1, 0) == 73 && lane(p, 1, 1) == 1009 && lane(p, 1, 3) == 1011 &&
              p.records.size() == 3 * 16, "a record: the patch, then its control points");

    d.count = 1;
    d.instances = 3;
    d.base_instance = 5;
    p = {};
    check(make_plan(s, d, &p) && p.instances.size() == 3 && p.runs.size() == 1 && p.runs[0].instances == 3 && p.records.size() == 16 &&
              p.instances[2].instance_id == 7 && p.instances[2].base_instance == 5, "instances share the record");
    p.bind(0x1fffffff0ull);
    check(p.instances[0].record[0] == 0xfffffff0u && p.instances[0].record[1] == 1u, "records get their address");

    // Factors are found by the draw's patch, vertex data by the index buffer's; control points through their own indices.
    const std::vector<uint32_t> patches = {9, 6, 2};
    std::vector<uint16_t> order;
    for (uint32_t i = 0; i < 24; ++i) order.push_back((uint16_t)(23 - i));
    d.instances = 1;
    d.base_instance = 0;
    d.count = 2;  // draw patches 1 and 2: patch 6, and one whose factors are 0
    d.indexed_patches = true;
    d.patch_indices = bytes(patches);
    d.control_point_indices = bytes(order);
    s.control_point_index_bytes = 2;
    p = {};
    check(make_plan(s, d, &p) && p.instances.size() == 1 && p.instances[0].patch_id == 6 && lane(p, 0, 0) == 76 &&
              lane(p, 0, 1) == 1000 + 23 - 18 && lane(p, 0, 3) == 1000 + 23 - 20, "indices of patches and control points");

    // Factors per instance count the base instance; a layout per instance gives every instance its record.
    d = {};
    d.control_points = 3;
    d.count = 1;
    d.instances = 2;
    d.base_instance = 2;
    d.factors = bytes(factors);
    d.factor_instance_stride = 8;  // instance 2 has factors of 0, instance 3 of 2
    d.attributes = {{0, 36, kStepPerInstance, 2, 4, bytes(points)}};
    s.factor_step = kFactorPerInstance;
    s.control_point_index_bytes = 0;
    s.attributes = {0, 1};
    p = {};
    check(make_plan(s, d, &p) && p.instances.size() == 1 && p.instances[0].instance_id == 3 && p.meshes[0].factors.edge[0] == 2 &&
              lane(p, 0, 0) == 1002, "factors and vertex data per instance");
    d.attributes[0].memory.size = 8;
    p = {};
    check(make_plan(s, d, &p) && lane(p, 0, 0) == 0, "vertex data behind the end of the buffer is 0");
    d.count = d.instances = 1u << 20;
    check(!make_plan(s, d, &p), "a draw that would need too much memory");
}

int main() {
    test_numbers();
    test_factors();
    test_meshes();
    test_formats();
    test_plan();
    std::printf("nm_tess_test: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}

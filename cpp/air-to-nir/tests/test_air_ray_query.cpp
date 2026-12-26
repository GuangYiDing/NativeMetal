// SPDX-License-Identifier: MIT
// Rays through a primitive acceleration structure: intersector and intersection_query in a kernel. The structure comes from the
// front end's builder (nm_accel.h), the kernel is compiled by the real pipeline and runs on the CPU (nir_exec.hpp) with a
// ray_intersection instruction written from its description (ray_model.hpp). What has to come out is found by testing every
// triangle with another formula. So this tests the builder's nodes and the shader's loop against the description of the
// hardware; it cannot test whether the hardware does what the description says.
#include "../../../objc/NativeAdrenoMetalV2/nm_accel.h"
#include "kernel_run.hpp"

#include <cstdio>
#include <random>

using namespace nm::air;
using namespace nm::air::test;

static int g_failed = 0;
static bool check(bool ok, const std::string &what) {
    if (!ok && ++g_failed < 40) std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    return ok;
}
static void done(const std::string &what, int before) { std::printf("%s %s\n", g_failed == before ? "PASS" : "FAIL", what.c_str()); }

using Triangles = std::vector<NmAccelTriangle>;
using Values = Kernel::Values;

struct Ray {
    float origin[3], t_min, direction[3], t_max;
};
// intersection_params, with the numbers of Metal's enumerations
struct Params {
    uint32_t winding = 0, triangle_cull = 0, geometry_cull = 0, opacity_cull = 0, forced_opacity = 0, accept_any = 0, unused[2] = {};
};
struct Answer {
    uint32_t type;
    float distance;
    uint32_t primitive, geometry;
    float coord[2];
    uint32_t front, more;
};
static_assert(sizeof(Ray) == 32 && sizeof(Params) == 32 && sizeof(Answer) == 32);

constexpr uint32_t kStructure = 9; // [[buffer(9)]]

static Bytes build(const Triangles &t, uint32_t buffer = kStructure, const nm_accel::Tree *tree = nullptr) {
    Bytes b(nm_accel_max_bytes(t.size()));
    const uint64_t address = (buffer + 1) * NirExec::kVaStep;
    const uint64_t used = tree ? nm_accel_encode(t, *tree, b.data(), b.size(), address) : nm_accel_build(t, b.data(), b.size(), address);
    check(used != 0, "a structure");
    b.resize(used);
    return b;
}

static Vec corner(const NmAccelTriangle &t, int k) { return {t.v[k][0], t.v[k][1], t.v[k][2]}; }

// What one triangle means for a ray, from Metal's specification: chapter 6.19.3 on winding, culling and opacity
struct Meets { double t = -1; bool front = false, opaque = false; };
static Meets meets(const NmAccelTriangle &t, const Ray &r, const Params &p) {
    Meets m;
    const Vec a = corner(t, 0), b = corner(t, 1), c = corner(t, 2), o{r.origin[0], r.origin[1], r.origin[2]}, d{r.direction[0], r.direction[1], r.direction[2]};
    m.opaque = p.forced_opacity == 1 || (p.forced_opacity == 0 && t.opaque);
    // Clockwise for someone at the origin of the ray, where x is right, y up and z ahead: the normal (b - a) x (c - a) points
    // back to the one who looks. The winding that counts as front is clockwise unless the parameters say otherwise.
    const bool clockwise = dot(cross(b - a, c - a), d) < 0;
    m.front = clockwise == (p.winding == 0);
    if (p.geometry_cull == 1 || (p.triangle_cull == 1 && m.front) || (p.triangle_cull == 2 && !m.front)) return m;
    if ((p.opacity_cull == 1 && m.opaque) || (p.opacity_cull == 2 && !m.opaque)) return m;
    const double at = hits_triangle(a, b, c, o, d);
    if (at >= r.t_min && at <= r.t_max) m.t = at;
    return m;
}

// Whether an answer is right; `counts` says whether a triangle that is not opaque is accepted.
static void judge(const std::string &name, size_t i, const Triangles &t, const Ray &r, const Params &p, const Answer &a, const std::function<bool(const NmAccelTriangle &)> &counts) {
    double nearest = -1;
    const NmAccelTriangle *named = nullptr;
    for (const NmAccelTriangle &x : t) {
        if (!nm_accel_is_active(x)) continue;
        const Meets m = meets(x, r, p);
        if (x.primitive == a.primitive && x.geometry == a.geometry) named = &x;
        if (m.t >= 0 && (m.opaque || counts(x)) && (nearest < 0 || m.t < nearest)) nearest = m.t;
    }
    const std::string ray = name + ": ray " + std::to_string(i);
    if (!check((a.type == 1) == (nearest >= 0) && a.type <= 1, ray + ": type " + std::to_string(a.type) + ", nearest " + std::to_string(nearest))) return;
    if (a.type == 0) return;
    if (!check(named != nullptr, ray + ": names a triangle")) return;
    const Meets m = meets(*named, r, p);
    check(m.t >= 0 && (m.opaque || counts(*named)), ray + ": the triangle it names counts");
    check(std::fabs(m.t - a.distance) <= 1e-5 * (1 + m.t), ray + ": distance " + std::to_string(a.distance) + " of a triangle at " + std::to_string(m.t));
    if (!p.accept_any) check(std::fabs(nearest - a.distance) <= 1e-5 * (1 + nearest), ray + ": distance " + std::to_string(a.distance) + ", nearest " + std::to_string(nearest));
    check(m.front == (a.front != 0), ray + ": side");
    // v0 (1 - x - y) + v1 x + v2 y is where the ray is at that distance
    for (int c = 0; c < 3; ++c) {
        const double from_triangle = named->v[0][c] * (1.0 - a.coord[0] - a.coord[1]) + named->v[1][c] * double(a.coord[0]) + named->v[2][c] * double(a.coord[1]);
        const double from_ray = r.origin[c] + double(a.distance) * r.direction[c];
        check(std::fabs(from_triangle - from_ray) < 1e-3 * (1 + std::fabs(from_ray)), ray + ": barycentric coordinates");
    }
}

// ---- Kernels

struct Lanes { uint32_t origin, direction, t_min, t_max; Values words; uint32_t accept_any; };
static Lanes take_apart(Kernel &k, const Values &in) {
    const auto lane = [&](uint32_t v, Type t, uint32_t n) { return k.op(InstKind::ExtractElement, 0, t, {v, k.constant(I32, n)}); };
    const auto vec3 = [&](uint32_t v) {
        uint32_t r = k.constant(F32.of(3), 0);
        for (uint32_t c = 0; c < 3; ++c) r = k.op(InstKind::InsertElement, 0, F32.of(3), {r, lane(v, F32, c), k.constant(I32, c)});
        return r;
    };
    Lanes l{vec3(in[0]), vec3(in[1]), lane(in[0], F32, 3), lane(in[1], F32, 3), {}, 0};
    // winding, triangle cull, geometry cull, opacity cull | forced opacity; geometry type, curve basis, curve type, control points
    // are what a program without curves has: triangle | bounding_box, all, all, 0
    for (uint32_t c = 0; c < 4; ++c) l.words.push_back(lane(in[2], I32, c));
    l.words.push_back(lane(in[3], I32, 0));
    for (uint32_t v : {3u, ~0u, ~0u, 0u}) l.words.push_back(k.constant(I32, v));
    l.accept_any = k.op(InstKind::Cmp, 33, I1, {lane(in[3], I32, 1), k.constant(I32, 0)});
    return l;
}
static Values pack(Kernel &k, uint32_t type, uint32_t distance, uint32_t primitive, uint32_t geometry, uint32_t coord, uint32_t front, uint32_t more) {
    const auto row = [&](const Values &v) {
        uint32_t r = k.constant(I32.of(4), 0);
        for (uint32_t c = 0; c < 4; ++c) r = k.op(InstKind::InsertElement, 0, I32.of(4), {r, v[c], k.constant(I32, c)});
        return r;
    };
    const auto part = [&](uint32_t n) { return k.cast(11, I32, k.op(InstKind::ExtractElement, 0, F32, {coord, k.constant(I32, n)})); };
    return {row({type, k.cast(11, I32, distance), primitive, geometry}), row({part(0), part(1), k.cast(1, I32, front), k.cast(1, I32, more)})};
}

// intersector<triangle_data>::intersect
static Values intersect(Kernel &k, const Lanes &l, uint32_t structure, uint32_t table = 0) {
    const uint32_t device = k.pointer(I8, 1), thread = k.pointer(I8, 0), v3 = k.type(F32.of(3)), f = k.type(F32), i = k.type(I32);
    if (!table) table = k.call_ids("air.get_null_intersection_function_table", device, {}, {});
    Values args{l.origin, l.direction, l.t_min, l.t_max, structure, table, k.null(thread), k.constant(I64, 0)}, types{v3, v3, f, f, device, device, thread, k.type(I64)};
    for (uint32_t w : l.words) args.push_back(w), types.push_back(i);
    args.push_back(l.accept_any), types.push_back(k.type(I1));
    const uint32_t result = k.structure_type({i, f, i, i, device, k.type(F32.of(2)), k.type(I1)});
    const uint32_t r = k.call_ids("air.intersect.triangle_data", result, args, types);
    return pack(k, k.extract(r, 0, I32), k.extract(r, 1, F32), k.extract(r, 2, I32), k.extract(r, 3, I32), k.extract(r, 5, F32.of(2)), k.extract(r, 6, I1), k.constant(I1, 0));
}

struct Query {
    Kernel &k;
    uint32_t handle;
    std::string tags = ".triangle_data";
    uint32_t type() const { return k.pointer(I8, 0); }
    std::string name(const std::string &call) const { return "air." + call + "_intersection_query" + tags; }
    explicit Query(Kernel &kernel, const std::string &t = ".triangle_data") : k(kernel), handle(0), tags(t) { handle = k.call_ids(name("allocate"), type(), {}, {}); }
    uint32_t get(const std::string &call, Type t) const { return k.call_ids(name(call), k.type(t), {handle}, {type()}); }
    void tell(const std::string &call) const { k.call_ids(name(call), k.void_type(), {handle}, {type()}); }
    void reset(const Lanes &l, uint32_t structure) const {
        const uint32_t v3 = k.type(F32.of(3)), f = k.type(F32);
        // Behind the structure the mask of instances, 0 here, and before the last flag assume_identity_transforms
        Values args{handle, l.origin, l.direction, l.t_min, l.t_max, structure, k.constant(I32, 0)}, types{type(), v3, v3, f, f, k.pointer(I8, 1), k.type(I32)};
        for (uint32_t w : l.words) args.push_back(w), types.push_back(k.type(I32));
        for (uint32_t b : {k.constant(I1, 0), l.accept_any}) args.push_back(b), types.push_back(k.type(I1));
        k.call_ids(name("reset"), k.void_type(), args, types);
    }
    Values committed() const {
        return pack(k, get("get_committed_intersection_type", I32), get("get_committed_distance", F32), get("get_committed_primitive_id", I32), get("get_committed_geometry_id", I32),
                    get("get_committed_triangle_barycentric_coord", F32.of(2)), get("is_committed_triangle_front_facing", I1), get("next", I1));
    }
};

// while (q.next()) if (keep) q.commit_triangle_intersection(); `keep` may end the block it starts in and has to leave one open
static void walk(Kernel &k, const Query &q, const std::function<uint32_t()> &keep) {
    const uint32_t head = k.block(), body = k.block(), yes = k.block(), end = k.block();
    k.branch(head);
    k.at(head);
    k.branch(q.get("next", I1), body, end);
    k.at(body);
    const uint32_t c = keep();
    k.branch(c, yes, head);
    k.at(yes);
    q.tell("commit_triangle_intersection");
    k.branch(head);
    k.at(end);
}

static uint32_t odd_sum(Kernel &k, uint32_t a, uint32_t b) { return k.op(InstKind::Cmp, 33, I1, {k.bin(10, I32, k.bin(0, I32, a, b), k.constant(I32, 1)), k.constant(I32, 0)}); }
static bool odd(const NmAccelTriangle &t) { return (t.primitive + t.geometry) % 2 == 1; }

// ---- Scenes

static Triangles soup(uint32_t count, std::mt19937 &random, float place, float size) {
    std::uniform_real_distribution<float> u(-1, 1);
    Triangles t(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float at[3] = {u(random) * place, u(random) * place, u(random) * place};
        for (auto &p : t[i].v) for (int c = 0; c < 3; ++c) p[c] = at[c] + u(random) * size;
        t[i].primitive = i / 3, t[i].geometry = i % 3, t[i].opaque = i / 5 % 2;
    }
    return t;
}
// A tree that is as deep as one can be: every node has seven triangles and the node with all the others.
static nm_accel::Tree chain(const Triangles &t) {
    nm_accel::Tree tree;
    nm_accel::make_tree(t, tree);
    const uint32_t n = static_cast<uint32_t>(t.size());
    for (uint32_t i = 0; i < n; ++i) tree.order[i] = i;
    for (uint32_t i = n - 1; i-- > 0;) {
        nm_accel::Internal &node = tree.nodes[i];
        node.child[0] = nm_accel::kLeaf | i;
        node.child[1] = i == n - 2 ? nm_accel::kLeaf | (n - 1) : i + 1;
        node.box = tree.box[i];
        node.box.add(i == n - 2 ? tree.box[n - 1] : tree.nodes[i + 1].box);
    }
    return tree;
}
struct Input { std::vector<Ray> rays; std::vector<Params> params; };
static Input rays(const Triangles &t, uint32_t count, float reach, std::mt19937 &random, bool defaults) {
    std::uniform_real_distribution<float> u(-1, 1);
    Input in;
    for (uint32_t i = 0; i < count; ++i) {
        const NmAccelTriangle &goal = t[random() % t.size()];
        const float a = std::fabs(u(random)), b = std::fabs(u(random)) * (1 - a);
        Ray r{};
        for (int c = 0; c < 3; ++c) {
            const float to = goal.v[0][c] * a + goal.v[1][c] * b + goal.v[2][c] * (1 - a - b);
            r.origin[c] = u(random) * reach;
            r.direction[c] = to - r.origin[c];
        }
        r.t_max = i % 3 == 0 ? INFINITY : i % 3 == 1 ? 1.5f + u(random) : 3.f;
        r.t_min = i % 4 == 0 ? 0.3f + 0.3f * u(random) : 0.f;
        Params p;
        if (!defaults) {
            p.winding = random() % 2, p.triangle_cull = random() % 3, p.accept_any = random() % 4 == 0;
            p.geometry_cull = random() % 8 == 0 ? 1 + random() % 2 : 0;
            if (random() % 2) p.forced_opacity = random() % 3; // Not together with the other one: Metal leaves that undefined
            else p.opacity_cull = random() % 3;
        }
        in.rays.push_back(r), in.params.push_back(p);
    }
    return in;
}

static std::vector<Answer> run(Kernel &k, const Input &in, const Kernel::Body &body) {
    k.ray_tracing = true;
    const Type v4 = F32.of(4), i4 = I32.of(4);
    std::vector<uint32_t> split[4];
    for (size_t i = 0; i < in.rays.size(); ++i) {
        uint32_t w[16];
        std::memcpy(w, &in.rays[i], 32), std::memcpy(w + 8, &in.params[i], 32);
        for (int part = 0; part < 4; ++part) split[part].insert(split[part].end(), w + 4 * part, w + 4 * part + 4);
    }
    const std::vector<Bytes> out = k.run({v4, v4, i4, i4}, {to_bytes(split[0]), to_bytes(split[1]), to_bytes(split[2]), to_bytes(split[3])}, {i4, i4},
                                         static_cast<uint32_t>(in.rays.size()), body);
    std::vector<Answer> r(in.rays.size());
    for (size_t i = 0; i < r.size(); ++i) std::memcpy(&r[i], &out[0][16 * i], 16), std::memcpy(&r[i].coord, &out[1][16 * i], 16);
    return r;
}

static void test_scene(const std::string &name, const Triangles &t, float reach, std::mt19937 &random, const nm_accel::Tree *tree = nullptr) {
    for (const bool defaults : {true, false}) {
        const Input in = rays(t, defaults ? 256 : 640, reach, random, defaults);
        const auto all = [](const NmAccelTriangle &) { return true; };
        const std::string how = name + (defaults ? "" : ", all parameters");
        const auto kernel = [&](const Kernel::Body &body, const char *what, const std::function<bool(const NmAccelTriangle &)> &counts) {
            const int before = g_failed;
            Kernel k;
            k.structures = {kStructure};
            k.memory[kStructure] = build(t, kStructure, tree);
            const std::vector<Answer> a = run(k, in, body);
            uint32_t hits = 0;
            for (size_t i = 0; i < a.size(); ++i) judge(how + ", " + what, i, t, in.rays[i], in.params[i], a[i], counts), hits += a[i].type != 0, check(!a[i].more, "next() after the end");
            check(k.leaves_again == 0, how + ": no triangle is tested twice for a ray, but " + std::to_string(k.leaves_again));
            check(hits * 10 > a.size() || t.size() == 1, how + ": enough rays that hit something");
            done(how + ", " + what + ": " + std::to_string(hits) + " of " + std::to_string(a.size()) + " rays hit, " + std::to_string(k.rays_tested / a.size()) + " nodes for a ray", before);
        };
        kernel([](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0)); }, "intersector", all);
        kernel([](Kernel &k, const Values &v) {
            Query q(k);
            q.reset(take_apart(k, v), k.structure(0));
            walk(k, q, [&] { return odd_sum(k, q.get("get_candidate_primitive_id", I32), q.get("get_candidate_geometry_id", I32)); });
            return q.committed();
        }, "intersection_query", odd);
    }
}

// ---- Single things

static Triangles two_walls() { // Facing the origin at z = 1 and 2, clockwise and counterclockwise, both not opaque
    return {{{{-1, -1, 1}, {0, 2, 1}, {1, -1, 1}}, 5, 3, false}, {{{-1, -1, 2}, {1, -1, 2}, {0, 2, 2}}, 6, 4, false}};
}
static Input ahead(uint32_t count = 1) {
    Input in;
    for (uint32_t i = 0; i < count; ++i) in.rays.push_back({{0, 0, 0}, 0, {0, 0, 1}, INFINITY}), in.params.push_back({});
    return in;
}

static void test_candidates() {
    const int before = g_failed;
    Kernel k;
    k.structures = {kStructure};
    k.memory[kStructure] = build(two_walls());
    // The first candidate as it is, without committing it. The order of the walls is that of the distance.
    std::vector<Answer> a = run(k, ahead(), [](Kernel &k, const Values &v) {
        Query q(k);
        q.reset(take_apart(k, v), k.structure(0));
        const uint32_t more = q.get("next", I1);
        return pack(k, q.get("get_candidate_intersection_type", I32), q.get("get_candidate_triangle_distance", F32), q.get("get_candidate_primitive_id", I32),
                    q.get("get_candidate_geometry_id", I32), q.get("get_candidate_triangle_barycentric_coord", F32.of(2)), q.get("is_candidate_triangle_front_facing", I1), more);
    });
    // (0, 0) = -1 (1 - x - y) + 0 x + 1 y for the first coordinate and -1 (1 - x - y) + 2 x - y for the second: x = 1/3, y = 1/3
    check(a[0].type == 1 && a[0].distance == 1 && a[0].primitive == 5 && a[0].geometry == 3 && a[0].front == 1 && a[0].more == 1, "the first candidate");
    check(std::fabs(a[0].coord[0] - 1 / 3.) < 1e-6 && std::fabs(a[0].coord[1] - 1 / 3.) < 1e-6, "its coordinates");
    // The second one, with nothing committed: the ray is still as long as it was
    a = run(k, ahead(), [](Kernel &k, const Values &v) {
        Query q(k);
        q.reset(take_apart(k, v), k.structure(0));
        q.get("next", I1);
        const uint32_t more = q.get("next", I1);
        return pack(k, q.get("get_committed_intersection_type", I32), q.get("get_candidate_triangle_distance", F32), q.get("get_candidate_primitive_id", I32),
                    q.get("get_candidate_geometry_id", I32), q.get("get_candidate_triangle_barycentric_coord", F32.of(2)), q.get("is_candidate_triangle_front_facing", I1), more);
    });
    check(a[0].type == 0 && a[0].distance == 2 && a[0].primitive == 6 && a[0].geometry == 4 && a[0].front == 0 && a[0].more == 1, "the second candidate");
    // Committed, then abort: nothing more comes, and the first one stays
    a = run(k, ahead(), [](Kernel &k, const Values &v) {
        Query q(k);
        q.reset(take_apart(k, v), k.structure(0));
        q.get("next", I1);
        q.tell("commit_triangle_intersection");
        q.tell("abort");
        return q.committed();
    });
    check(a[0].type == 1 && a[0].distance == 1 && a[0].primitive == 5 && a[0].front == 1 && a[0].more == 0, "abort");
    // The ray itself
    Input in = ahead();
    in.rays[0] = {{1, 2, 3}, 0.5f, {4, 5, 6}, 7};
    a = run(k, in, [](Kernel &k, const Values &v) {
        Query q(k);
        q.reset(take_apart(k, v), k.structure(0));
        const auto part = [&](uint32_t vec, uint32_t n) { return k.op(InstKind::ExtractElement, 0, F32, {vec, k.constant(I32, n)}); };
        const uint32_t o = q.get("get_world_space_ray_origin", F32.of(3)), d = q.get("get_candidate_ray_direction", F32.of(3));
        return pack(k, k.cast(11, I32, part(o, 1)), part(d, 2), k.cast(11, I32, q.get("get_ray_min_distance", F32)), k.cast(11, I32, q.get("get_committed_distance", F32)),
                    k.constant(F32.of(2), 0), k.constant(I1, 0), k.constant(I1, 0));
    });
    check(std::bit_cast<float>(a[0].type) == 2 && a[0].distance == 6 && std::bit_cast<float>(a[0].primitive) == 0.5f && std::bit_cast<float>(a[0].geometry) == 7, "the ray");
    done("candidates one by one, abort, the ray", before);
}

static void test_nothing_there() {
    const int before = g_failed;
    const auto kernel = [](bool query, bool null) {
        return [=](Kernel &k, const Values &v) {
            const uint32_t s = null ? k.null(k.pointer(I8, 1)) : k.structure(0);
            if (!query) return intersect(k, take_apart(k, v), s);
            Query q(k);
            q.reset(take_apart(k, v), s);
            return q.committed();
        };
    };
    for (const bool query : {false, true}) {
        const auto nothing = [&](Kernel &k, bool null, const char *what) {
            const std::vector<Answer> a = run(k, ahead(3), kernel(query, null));
            for (const Answer &x : a) check(x.type == 0 && x.primitive == 0 && x.geometry == 0 && x.more == 0 && (query || (x.distance == 0 && x.front == 0)), what);
        };
        Kernel k;
        k.structures = {kStructure};
        k.memory[kStructure] = build({});
        nothing(k, false, "a structure without triangles");
        k.memory[kStructure] = Bytes(256);
        nothing(k, false, "memory of zeros");
        check(k.rays_tested == 0, "memory of zeros has no nodes");
        nothing(k, true, "the null structure");
        std::vector<uint64_t> addresses(32); // The table of addresses, as for an argument that is bound to nil
        for (uint64_t i = 0; i < 31; ++i) addresses[i] = i == kStructure ? 0 : (i + 1) * NirExec::kVaStep;
        k.memory[31] = to_bytes(addresses);
        nothing(k, false, "nothing is bound");
        check(k.rays_tested == 0, "nothing is read where nothing is bound");
    }
    Kernel k; // An object without a ray
    k.structures = {kStructure};
    k.memory[kStructure] = build(two_walls());
    check(run(k, ahead(), [](Kernel &k, const Values &) { return Query(k).committed(); })[0].more == 0, "next() without a ray");
    done("nothing to hit", before);
}

// A bounding box with a sphere in it: the shader finds the distance itself.
static void test_box() {
    const int before = g_failed;
    Bytes b = build({{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, 0, 0, false}});
    NmAccelHeader h;
    std::memcpy(&h, b.data(), sizeof h);
    NmAccelLeaf leaf{};
    leaf.id = 12, leaf.geometry = 34;
    const float box[2][3] = {{-1, -1, 3}, {1, 1, 5}};
    std::memcpy(leaf.vertices, box, sizeof box);
    leaf.type = NM_ACCEL_NODE_LEAF | NM_ACCEL_NODE_BOX | NM_ACCEL_NODE_NON_OPAQUE;
    std::memcpy(b.data() + (h.nodes - h.self), &leaf, sizeof leaf);
    for (const float distance : {3.25f, 20.f}) { // 20 is behind the end of the ray, and does not count
        Kernel k;
        k.structures = {kStructure};
        k.memory[kStructure] = b;
        Input in = ahead();
        in.rays[0].t_max = 10;
        const std::vector<Answer> a = run(k, in, [&](Kernel &k, const Values &v) {
            Query q(k);
            q.reset(take_apart(k, v), k.structure(0));
            const uint32_t more = q.get("next", I1), type = q.get("get_candidate_intersection_type", I32), non_opaque = q.get("is_candidate_non_opaque_bounding_box", I1);
            k.call_ids(q.name("commit_bounding_box_intersection"), k.void_type(), {q.handle, k.constant(F32, std::bit_cast<uint32_t>(distance))}, {q.type(), k.type(F32)});
            const uint32_t t = q.get("get_committed_intersection_type", I32), four = k.constant(I32, 4);
            return pack(k, k.bin(0, I32, k.bin(2, I32, type, four), t), q.get("get_committed_distance", F32), q.get("get_committed_primitive_id", I32), q.get("get_committed_geometry_id", I32),
                        k.constant(F32.of(2), 0), non_opaque, more);
        });
        if (distance < 10) check(a[0].type == 10 && a[0].distance == 3.25f && a[0].primitive == 12 && a[0].geometry == 34 && a[0].front == 1 && a[0].more == 1, "a bounding box");
        else check(a[0].type == 8 && a[0].distance == 10, "a bounding box behind the end of the ray");
        // Without a table of functions a bounding box is never hit
        const std::vector<Answer> i = run(k, in, [](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0)); });
        check(i[0].type == 0, "intersector and a bounding box");
    }
    done("bounding box", before);
}

// A shadow ray from every hit, with an object of its own, while the first one goes on, and an intersector next to them
static void test_several(std::mt19937 &random) {
    const int before = g_failed;
    const Triangles t = soup(200, random, 6, 2);
    const Input in = rays(t, 256, 12, random, true);
    Kernel k;
    k.structures = {kStructure, kStructure + 1};
    k.memory[kStructure] = build(t);
    const Triangles walls = two_walls();
    k.memory[kStructure + 1] = build(walls, kStructure + 1);
    const std::vector<Answer> a = run(k, in, [](Kernel &k, const Values &v) {
        const Lanes l = take_apart(k, v);
        Query q(k), other(k);
        q.reset(l, k.structure(0));
        const Values nearest = intersect(k, l, k.structure(0));
        walk(k, q, [&] { // Keep the candidate when a ray along the z axis finds the wall at 1, which it always does
            Lanes z = l;
            z.origin = k.constant(F32.of(3), 0);
            z.direction = k.op(InstKind::InsertElement, 0, F32.of(3), {z.origin, k.constant(F32, 0x3f800000), k.constant(I32, 2)});
            z.t_min = k.constant(F32, 0);
            z.t_max = k.constant(F32, 0x41200000);
            other.reset(z, k.structure(1));
            walk(k, other, [&] { return k.constant(I1, 1); });
            return k.op(InstKind::Cmp, 32, I1, {other.get("get_committed_primitive_id", I32), k.constant(I32, 5)});
        });
        const Values mine = q.committed();
        return Values{mine[0], k.bin(12, I32.of(4), mine[0], nearest[0])}; // Every candidate was kept, so both found the same
    });
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t rest[4];
        std::memcpy(rest, a[i].coord, 16);
        // Without a hit the distance of a query is the end of the ray, that of an intersector zero
        check(rest[0] == 0 && (rest[1] == 0 || a[i].type == 0) && rest[2] == 0 && rest[3] == 0, "both find the same, ray " + std::to_string(i));
    }
    done("two objects and an intersector", before);
}

static void test_handle_in_memory() {
    const int before = g_failed;
    Kernel k;
    k.structures = {kStructure};
    k.memory[kStructure] = build(two_walls());
    const Kernel::Body body = [](Kernel &k, const Values &v) { // As a compiler that does not optimize leaves it
        Query q(k);
        const uint32_t place = k.local_pointers(q.type(), 1);
        k.store(place, q.handle, 8);
        q.handle = k.load_pointer(q.type(), place);
        q.reset(take_apart(k, v), k.structure(0));
        q.get("next", I1);
        q.tell("commit_triangle_intersection");
        return q.committed();
    };
    const std::vector<Answer> a = run(k, ahead(), body);
    check(a[0].type == 1 && a[0].distance == 1 && a[0].primitive == 5, "an object that is only known by its place in memory");
    done("object in memory", before);
}

static void test_refusals() {
    const int before = g_failed;
    const auto refused = [](Kernel &k, const Kernel::Body &body, const std::string &why, bool on = true) {
        k.structures = {kStructure};
        k.memory[kStructure] = build(two_walls());
        k.ray_tracing = on;
        try {
            const Input in = ahead();
            const Type v4 = F32.of(4), i4 = I32.of(4);
            k.run({v4, v4, i4, i4}, {Bytes(16), Bytes(16), Bytes(16), Bytes(16)}, {i4, i4}, 1, body);
            check(false, "not refused: " + why);
        } catch (const std::runtime_error &e) {
            check(std::string(e.what()).find(why) != std::string::npos, "expected '" + why + "', got: " + e.what());
        }
    };
    const Kernel::Body plain = [](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0)); };
    const auto nothing = [](Kernel &k) { return Values{k.constant(I32.of(4), 0), k.constant(I32.of(4), 0)}; };
    Kernel k;
    refused(k, plain, "refused", false);
    refused(k, [](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.null(k.pointer(I8, 1))); }, "refused", false);
    refused(k, [](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0), k.structure(0)); }, "tables of intersection functions");
    refused(k, [&](Kernel &k, const Values &) { return Query(k, ".instancing.triangle_data"), nothing(k); }, "without instances");
    refused(k, [&](Kernel &k, const Values &) { return Query(k).get("get_committed_primitive_data", I32), nothing(k); }, "not supported");
    refused(k, [&](Kernel &k, const Values &) {
        Query q(k);
        k.call_ids(q.name("reset"), k.void_type(), {q.handle, k.structure(0)}, {q.type(), k.pointer(I8, 1)});
        return nothing(k);
    }, "unexpected arguments (ptr, ptr)");
    refused(k, [&](Kernel &k, const Values &v) {
        Query q(k), other(k);
        q.handle = k.choose(k.op(InstKind::Cmp, 33, I1, {k.op(InstKind::ExtractElement, 0, I32, {v[2], k.constant(I32, 0)}), k.constant(I32, 0)}), q.handle, other.handle, q.type());
        q.tell("abort");
        return nothing(k);
    }, "which of several objects");
    Kernel vertex;
    vertex.vertex = true;
    vertex.ray_tracing = true;
    try {
        vertex.run({}, {}, {F32.of(4)}, 3, [](Kernel &k, const Values &) {
            Query q(k);
            return Values{k.constant(F32.of(4), 0)};
        });
        check(false, "a vertex function is refused");
    } catch (const std::runtime_error &e) { check(std::string(e.what()).find("only in kernels") != std::string::npos, e.what()); }
    done("refusals", before);
}

// The instruction itself is in the program for the hardware.
static void test_instruction() {
    const int before = g_failed;
    setenv("NM_AIR_TEST_ASM", "1", 1);
    std::fflush(stderr);
    Kernel k;
    k.structures = {kStructure};
    k.memory[kStructure] = build(two_walls());
    run(k, ahead(), [](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0)); });
    unsetenv("NM_AIR_TEST_ASM");
    check(k.compiled.disasm_text.find("ray_intersection") != std::string::npos, "ray_intersection in the program");
    bool bound = false;
    for (const NmAirBinding &b : k.compiled.meta.bindings) bound |= b.metal_index == kStructure && b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.access == NM_AIR_ACCESS_READ;
    check(bound, "the structure is a binding");
    done("instruction and binding", before);
}

int main() {
    std::mt19937 random(829);
    try {
        test_instruction();
        test_candidates();
        test_nothing_there();
        test_box();
        test_handle_in_memory();
        test_several(random);
        test_refusals();
        test_scene("one triangle", soup(1, random, 1, 3), 6, random);
        test_scene("9 triangles", soup(9, random, 3, 3), 8, random);
        test_scene("400 triangles", soup(400, random, 6, 1.5f), 12, random);
        const Triangles t = soup(300, random, 6, 1.5f);
        const nm_accel::Tree deep = chain(t); // 43 levels, for a stack of 8
        test_scene("300 triangles, one below the other", t, 12, random, &deep);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        ++g_failed;
    }
    std::printf("test_air_ray_query: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed != 0;
}

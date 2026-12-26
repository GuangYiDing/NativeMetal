// SPDX-License-Identifier: MIT
// Rays through acceleration structures, of primitives and of instances: intersector and intersection_query. The structures come
// from the front end's builder (nm_accel.h), the shader is compiled by the real pipeline and runs on the CPU (nir_exec.hpp) with a
// ray_intersection instruction written from its description (ray_model.hpp). What has to come out is found by putting every triangle
// of every instance into the world and testing it there with another formula. So this tests the builder's nodes and the shader's
// loop against the description of the hardware; it cannot test whether the hardware does what the description says.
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

using Triangles = std::vector<NmAccelPrimitive>; // and boxes
using Values = Kernel::Values;

struct Ray {
    float origin[3], t_min, direction[3], t_max;
};
// intersection_params, with the numbers of Metal's enumerations
struct Params {
    uint32_t winding = 0, triangle_cull = 0, geometry_cull = 0, opacity_cull = 0, forced_opacity = 0, accept_any = 0, mask = ~0u, unused = 0;
};
struct Answer {
    uint32_t type;
    float distance;
    uint32_t primitive, geometry;
    float coord[2];
    uint32_t front, more;
};
static_assert(sizeof(Ray) == 32 && sizeof(Params) == 32 && sizeof(Answer) == 32);

constexpr uint32_t kStructure = 20; // [[buffer(20)]]. The structures that it has instances of are the buffers behind it.

static Bytes build(const Triangles &t, uint32_t buffer = kStructure, const nm_accel::Tree *tree = nullptr) {
    Bytes b(nm_accel_max_bytes(t.size()));
    const uint64_t address = (buffer + 1) * NirExec::kVaStep;
    const uint64_t used = tree ? nm_accel_encode(t, *tree, b.data(), b.size(), address) : nm_accel_build(t, b.data(), b.size(), address);
    check(used != 0, "a structure");
    b.resize(used);
    return b;
}

static Vec corner(const NmAccelPrimitive &t, int k) { return {t.v[k][0], t.v[k][1], t.v[k][2]}; }

// A triangle in the world, of an instance if there are any
struct Thing {
    Vec v[3];
    uint32_t primitive, geometry;
    bool opaque;
    uint32_t instance = 0, user = 0, options = 0, mask = ~0u;
    Matrix to_world{};
    bool mirrored = false;
};
using Things = std::vector<Thing>;
static Things things(const Triangles &t) {
    Things r;
    for (const NmAccelPrimitive &x : t) if (nm_accel_is_active(x) && !x.box) r.push_back({{corner(x, 0), corner(x, 1), corner(x, 2)}, x.primitive, x.geometry, x.opaque});
    return r;
}

// What one triangle means for a ray, from Metal's specification: chapter 6.19.3 on winding, culling and opacity, and
// MTLAccelerationStructureInstanceOptions
struct Meets { double t = -1; bool front = false, opaque = false; };
static Meets meets(const Thing &x, const Ray &r, const Params &p) {
    Meets m;
    const Vec &a = x.v[0], &b = x.v[1], &c = x.v[2], o{r.origin[0], r.origin[1], r.origin[2]}, d{r.direction[0], r.direction[1], r.direction[2]};
    const bool instance_opaque = x.options & 4 ? true : x.options & 8 ? false : x.opaque;
    m.opaque = p.forced_opacity == 1 || (p.forced_opacity == 0 && instance_opaque);
    // Clockwise for someone at the origin of the ray, where x is right, y up and z ahead: the normal (b - a) x (c - a) points
    // back to the one who looks. The winding that counts as front is clockwise unless the parameters or the instance say otherwise.
    // It is that of the triangle in its object: an instance in a mirror does not turn it.
    const bool clockwise = (dot(cross(b - a, c - a), d) < 0) != x.mirrored;
    m.front = clockwise == (p.winding == 0 && !(x.options & 2));
    const bool culled = !(x.options & 1) && ((p.triangle_cull == 1 && m.front) || (p.triangle_cull == 2 && !m.front));
    if (!(x.mask & p.mask) || p.geometry_cull == 1 || culled) return m;
    if ((p.opacity_cull == 1 && m.opaque) || (p.opacity_cull == 2 && !m.opaque)) return m;
    const double at = hits_triangle(a, b, c, o, d);
    if (at >= r.t_min && at <= r.t_max) m.t = at;
    return m;
}

// Whether an answer is right; `counts` says whether a triangle that is not opaque is accepted. Returns the triangle that it names.
static const Thing *judge(const std::string &name, size_t i, const Things &t, const Ray &r, const Params &p, const Answer &a, const std::function<bool(const Thing &)> &counts,
                          uint32_t instance = 0, double precision = 1e-5) {
    double nearest = -1;
    const Thing *named = nullptr;
    for (const Thing &x : t) {
        const Meets m = meets(x, r, p);
        if (x.primitive == a.primitive && x.geometry == a.geometry && x.instance == instance) named = &x;
        if (m.t >= 0 && (m.opaque || counts(x)) && (nearest < 0 || m.t < nearest)) nearest = m.t;
    }
    const std::string ray = name + ": ray " + std::to_string(i);
    if (!check((a.type == 1) == (nearest >= 0) && a.type <= 1, ray + ": type " + std::to_string(a.type) + ", nearest " + std::to_string(nearest))) return nullptr;
    if (a.type == 0) return nullptr;
    if (!check(named != nullptr, ray + ": names a triangle")) return nullptr;
    const Meets m = meets(*named, r, p);
    check(m.t >= 0 && (m.opaque || counts(*named)), ray + ": the triangle it names counts");
    // A ray that nearly lies in the plane of the triangle turns a small error of its place into a larger one of the distance.
    const Vec normal = cross(named->v[1] - named->v[0], named->v[2] - named->v[0]), along{r.direction[0], r.direction[1], r.direction[2]};
    const double steep = std::fabs(dot(normal, along)) / std::sqrt(dot(normal, normal) * dot(along, along)), error = precision * (1 + m.t) / std::max(steep, 0.01);
    check(std::fabs(m.t - a.distance) <= error, ray + ": distance " + std::to_string(a.distance) + " of a triangle at " + std::to_string(m.t));
    if (!p.accept_any) check(std::fabs(nearest - a.distance) <= error, ray + ": distance " + std::to_string(a.distance) + ", nearest " + std::to_string(nearest));
    check(m.front == (a.front != 0), ray + ": side");
    // v0 (1 - x - y) + v1 x + v2 y is where the ray is at that distance
    for (int c = 0; c < 3; ++c) {
        const double from_triangle = named->v[0][c] * (1.0 - a.coord[0] - a.coord[1]) + named->v[1][c] * double(a.coord[0]) + named->v[2][c] * double(a.coord[1]);
        const double from_ray = r.origin[c] + double(a.distance) * r.direction[c];
        check(std::fabs(from_triangle - from_ray) < 100 * precision * (1 + std::fabs(from_ray)), ray + ": barycentric coordinates");
    }
    return named;
}

// ---- Kernels

struct Lanes { uint32_t origin, direction, t_min, t_max; Values words; uint32_t accept_any, mask; };
static Lanes take_apart(Kernel &k, const Values &in) {
    const auto lane = [&](uint32_t v, Type t, uint32_t n) { return k.op(InstKind::ExtractElement, 0, t, {v, k.constant(I32, n)}); };
    const auto vec3 = [&](uint32_t v) {
        uint32_t r = k.constant(F32.of(3), 0);
        for (uint32_t c = 0; c < 3; ++c) r = k.op(InstKind::InsertElement, 0, F32.of(3), {r, lane(v, F32, c), k.constant(I32, c)});
        return r;
    };
    Lanes l{vec3(in[0]), vec3(in[1]), lane(in[0], F32, 3), lane(in[1], F32, 3), {}, 0, 0};
    // winding, triangle cull, geometry cull, opacity cull | forced opacity; geometry type, curve basis, curve type, control points
    // are what a program without curves has: triangle | bounding_box, all, all, 0
    for (uint32_t c = 0; c < 4; ++c) l.words.push_back(lane(in[2], I32, c));
    l.words.push_back(lane(in[3], I32, 0));
    for (uint32_t v : {3u, ~0u, ~0u, 0u}) l.words.push_back(k.constant(I32, v));
    l.accept_any = k.op(InstKind::Cmp, 33, I1, {lane(in[3], I32, 1), k.constant(I32, 0)});
    l.mask = lane(in[3], I32, 2);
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

// Four columns of three as rows of four words
static void put_columns(Kernel &k, Values &rows, const Values &columns) {
    for (uint32_t v : columns) {
        uint32_t r = k.constant(F32.of(4), 0);
        for (uint32_t c = 0; c < 3; ++c) r = k.op(InstKind::InsertElement, 0, F32.of(4), {r, k.op(InstKind::ExtractElement, 0, F32, {v, k.constant(I32, c)}), k.constant(I32, c)});
        rows.push_back(r);
    }
}
static uint32_t pair(Kernel &k, uint32_t a, uint32_t b) {
    const uint32_t first = k.op(InstKind::InsertElement, 0, I32.of(4), {k.constant(I32.of(4), 0), a, k.constant(I32, 0)});
    return k.op(InstKind::InsertElement, 0, I32.of(4), {first, b, k.constant(I32, 1)});
}

// intersector<triangle_data>::intersect or, `instanced`, intersector<instancing, triangle_data, world_space_data>
static Values intersect(Kernel &k, const Lanes &l, uint32_t structure, uint32_t table = 0, bool instanced = false) {
    const uint32_t device = k.pointer(I8, 1), thread = k.pointer(I8, 0), v3 = k.type(F32.of(3)), f = k.type(F32), i = k.type(I32);
    if (!table) table = k.call_ids("air.get_null_intersection_function_table", device, {}, {});
    Values args{l.origin, l.direction, l.t_min, l.t_max, structure}, types{v3, v3, f, f, device};
    if (instanced) args.push_back(l.mask), types.push_back(i);
    for (uint32_t v : {table, k.null(thread), k.constant(I64, 0)}) args.push_back(v);
    for (uint32_t t : {device, thread, k.type(I64)}) types.push_back(t);
    for (uint32_t w : l.words) args.push_back(w), types.push_back(i);
    if (instanced) args.push_back(k.constant(I1, 0)), types.push_back(k.type(I1));
    args.push_back(l.accept_any), types.push_back(k.type(I1));
    Values fields{i, f, i, i, device};
    if (instanced) fields.insert(fields.end(), {i, i});
    fields.insert(fields.end(), {k.type(F32.of(2)), k.type(I1)});
    if (instanced) fields.insert(fields.end(), 8, v3);
    const uint32_t r = k.call_ids(instanced ? "air.intersect.instancing.triangle_data.world_space_data" : "air.intersect.triangle_data", k.structure_type(fields), args, types);
    const uint32_t at = instanced ? 7 : 5;
    Values rows = pack(k, k.extract(r, 0, I32), k.extract(r, 1, F32), k.extract(r, 2, I32), k.extract(r, 3, I32), k.extract(r, at, F32.of(2)), k.extract(r, at + 1, I1), k.constant(I1, 0));
    if (!instanced) return rows;
    rows.push_back(pair(k, k.extract(r, 5, I32), k.extract(r, 6, I32)));
    Values columns;
    for (uint32_t c = 0; c < 8; ++c) columns.push_back(k.extract(r, 9 + c, F32.of(3)));
    put_columns(k, rows, columns);
    return rows;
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
    bool instanced() const { return tags.find("instancing") != std::string::npos; }
    void reset(const Lanes &l, uint32_t structure) const {
        const uint32_t v3 = k.type(F32.of(3)), f = k.type(F32);
        // Behind the structure the mask of instances, 0 without them, and before the last flag assume_identity_transforms
        Values args{handle, l.origin, l.direction, l.t_min, l.t_max, structure, instanced() ? l.mask : k.constant(I32, 0)}, types{type(), v3, v3, f, f, k.pointer(I8, 1), k.type(I32)};
        for (uint32_t w : l.words) args.push_back(w), types.push_back(k.type(I32));
        for (uint32_t b : {k.constant(I1, 0), l.accept_any}) args.push_back(b), types.push_back(k.type(I1));
        k.call_ids(name("reset"), k.void_type(), args, types);
    }
    uint32_t of_instance(const std::string &call) const { return k.call_ids(name(call), k.type(I32), {handle, k.constant(I32, 0)}, {type(), k.type(I32)}); }
    // The columns, as four values or in four places
    Values matrix(const std::string &which, bool places) const {
        Values columns, args{handle}, types{type()};
        const uint32_t v3 = k.type(F32.of(3));
        const std::string call = name("get_" + which + "_transform");
        if (!places) {
            const uint32_t r = k.call_ids(call, k.structure_type({v3, v3, v3, v3}), {handle}, {type()});
            for (uint32_t c = 0; c < 4; ++c) columns.push_back(k.extract(r, c, F32.of(3)));
            return columns;
        }
        for (uint32_t c = 0; c < 4; ++c) args.push_back(k.local(F32.of(3))), types.push_back(k.pointer(F32.of(3), 0));
        k.call_ids(call, k.void_type(), args, types);
        for (uint32_t c = 0; c < 4; ++c) columns.push_back(k.load(F32.of(3), args[c + 1], 16));
        return columns;
    }
    // What there is about the instance of a hit, `which` is committed or candidate
    void add_instance(Values &rows, const std::string &which, bool places) const {
        rows.push_back(pair(k, of_instance("get_" + which + "_instance_id"), of_instance("get_" + which + "_user_instance_id")));
        put_columns(k, rows, matrix(which + "_world_to_object", places));
        put_columns(k, rows, matrix(which + "_object_to_world", places));
        put_columns(k, rows, {get("get_" + which + "_ray_origin", F32.of(3)), get("get_" + which + "_ray_direction", F32.of(3))});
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

// Accepts the triangles with an odd sum of numbers, and no bounding box
static uint32_t keep_odd(Kernel &k, const Query &q) {
    uint32_t sum = k.bin(0, I32, q.get("get_candidate_primitive_id", I32), q.get("get_candidate_geometry_id", I32));
    if (q.instanced()) sum = k.bin(0, I32, sum, q.of_instance("get_candidate_instance_id"));
    const uint32_t is_odd = k.op(InstKind::Cmp, 33, I1, {k.bin(10, I32, sum, k.constant(I32, 1)), k.constant(I32, 0)});
    return k.bin(10, I1, is_odd, k.op(InstKind::Cmp, 32, I1, {q.get("get_candidate_intersection_type", I32), k.constant(I32, 1)}));
}
static bool odd(const Thing &t) { return (t.primitive + t.geometry + t.instance) % 2 == 1; }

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
static Triangles boxes(uint32_t count, std::mt19937 &random, float place, float size) {
    Triangles t = soup(count, random, place, size);
    for (NmAccelPrimitive &x : t) {
        x.box = true, x.geometry += 3;
        for (int c = 0; c < 3; ++c) if (x.v[0][c] > x.v[1][c]) std::swap(x.v[0][c], x.v[1][c]);
    }
    return t;
}
struct Input { std::vector<Ray> rays; std::vector<Params> params; };
static Input rays(const Things &t, uint32_t count, float reach, std::mt19937 &random, bool defaults) {
    std::uniform_real_distribution<float> u(-1, 1);
    Input in;
    for (uint32_t i = 0; i < count; ++i) {
        const Thing &goal = t[random() % t.size()];
        const float a = std::fabs(u(random)), b = std::fabs(u(random)) * (1 - a);
        Ray r{};
        for (int c = 0; c < 3; ++c) {
            const float to = static_cast<float>(goal.v[0][c] * a + goal.v[1][c] * b + goal.v[2][c] * (1 - a - b));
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
            p.mask = static_cast<uint32_t>(random());
        }
        in.rays.push_back(r), in.params.push_back(p);
    }
    return in;
}

static std::vector<Bytes> run(Kernel &k, const Input &in, const std::vector<Type> &out, const Kernel::Body &body) {
    k.ray_tracing = true;
    const Type v4 = F32.of(4), i4 = I32.of(4);
    std::vector<uint32_t> split[4];
    for (size_t i = 0; i < in.rays.size(); ++i) {
        uint32_t w[16];
        std::memcpy(w, &in.rays[i], 32), std::memcpy(w + 8, &in.params[i], 32);
        for (int part = 0; part < 4; ++part) split[part].insert(split[part].end(), w + 4 * part, w + 4 * part + 4);
    }
    return k.run({v4, v4, i4, i4}, {to_bytes(split[0]), to_bytes(split[1]), to_bytes(split[2]), to_bytes(split[3])}, out, static_cast<uint32_t>(in.rays.size()), body);
}
static std::vector<Answer> answers(const std::vector<Bytes> &out) {
    std::vector<Answer> r(out[0].size() / 16);
    for (size_t i = 0; i < r.size(); ++i) std::memcpy(&r[i], &out[0][16 * i], 16), std::memcpy(&r[i].coord, &out[1][16 * i], 16);
    return r;
}
static std::vector<Answer> run(Kernel &k, const Input &in, const Kernel::Body &body) { return answers(run(k, in, {I32.of(4), I32.of(4)}, body)); }

static bool all(const Thing &) { return true; }

static void test_scene(const std::string &name, const Triangles &t, float reach, std::mt19937 &random, const nm_accel::Tree *tree = nullptr) {
    const Things world = things(t);
    for (const bool defaults : {true, false}) {
        const Input in = rays(world, defaults ? 256 : 640, reach, random, defaults);
        const std::string how = name + (defaults ? "" : ", all parameters");
        const auto kernel = [&](const Kernel::Body &body, const char *what, const std::function<bool(const Thing &)> &counts) {
            const int before = g_failed;
            Kernel k;
            k.structures = {kStructure};
            k.memory[kStructure] = build(t, kStructure, tree);
            const std::vector<Answer> a = run(k, in, body);
            uint32_t hits = 0;
            for (size_t i = 0; i < a.size(); ++i) judge(how + ", " + what, i, world, in.rays[i], in.params[i], a[i], counts), hits += a[i].type != 0, check(!a[i].more, "next() after the end");
            check(k.leaves_again == 0, how + ": no triangle is tested twice for a ray, but " + std::to_string(k.leaves_again));
            check(hits * 10 > a.size() || t.size() == 1, how + ": enough rays that hit something");
            done(how + ", " + what + ": " + std::to_string(hits) + " of " + std::to_string(a.size()) + " rays hit, " + std::to_string(k.rays_tested / a.size()) + " nodes for a ray", before);
        };
        kernel([](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0)); }, "intersector", all);
        kernel([](Kernel &k, const Values &v) {
            Query q(k);
            q.reset(take_apart(k, v), k.structure(0));
            walk(k, q, [&] { return keep_odd(k, q); });
            return q.committed();
        }, "intersection_query", odd);
    }
}

// ---- Instances

struct Place { Matrix to_world; uint32_t options, mask, user; int of; }; // of: which structure; -1: none
struct Scene {
    std::vector<Triangles> of;
    std::vector<const nm_accel::Tree *> trees; // For those that do not get the usual one
    std::vector<Place> places;
    bool wide_masks = false;
    bool moved = false; // Build it with everything elsewhere, then refit it
};

static double determinant(const Matrix &m) {
    const Vec x{m[0][0], m[1][0], m[2][0]}, y{m[0][1], m[1][1], m[2][1]}, z{m[0][2], m[1][2], m[2][2]};
    return dot(cross(x, y), z);
}
static Matrix some_matrix(std::mt19937 &random, float reach) { // Turned, stretched and in half of the cases mirrored
    std::uniform_real_distribution<float> u(-1, 1);
    Matrix m;
    do for (auto &row : m) for (int c = 0; c < 4; ++c) row[c] = c == 3 ? u(random) * reach : u(random) * 1.5f;
    while (std::fabs(determinant(m)) < 0.3);
    return m;
}
static Things things(const Scene &s) {
    Things r;
    for (uint32_t i = 0; i < s.places.size(); ++i) {
        const Place &p = s.places[i];
        if (p.of < 0 || determinant(p.to_world) == 0) continue;
        for (Thing t : things(s.of[static_cast<size_t>(p.of)])) {
            for (Vec &v : t.v) v = apply(p.to_world, v, 1);
            t.instance = i, t.user = p.user, t.options = p.options, t.mask = s.wide_masks ? p.mask : p.mask & 0xff;
            t.to_world = p.to_world, t.mirrored = determinant(p.to_world) < 0;
            r.push_back(t);
        }
    }
    return r;
}
static void put(Kernel &k, const Scene &s) {
    k.structures = {kStructure};
    k.of_instances = {kStructure};
    for (uint32_t i = 0; i < s.of.size(); ++i) k.memory[kStructure + 1 + i] = build(s.of[i], kStructure + 1 + i, i < s.trees.size() ? s.trees[i] : nullptr);
    std::vector<NmAccelInstanceOf> in;
    for (const Place &p : s.places) {
        NmAccelInstanceOf n{};
        for (int c = 0; c < 12; ++c) n.object_to_world[c / 4][c % 4] = static_cast<float>(p.to_world[static_cast<size_t>(c / 4)][static_cast<size_t>(c % 4)]);
        n.options = p.options, n.mask = p.mask, n.user_id = p.user;
        n.structure = p.of < 0 ? nullptr : k.memory[kStructure + 1 + static_cast<uint32_t>(p.of)].data();
        in.push_back(n);
    }
    Bytes b(nm_accel_max_bytes_of_instances(in.size()));
    std::vector<NmAccelInstanceOf> before = in;
    if (s.moved) for (size_t i = 0; i < in.size(); ++i) before[i] = in[(i * 7 + 3) % in.size()], before[i].object_to_world[i % 3][3] += 9;
    const uint64_t used = nm_accel_build_instances(before, s.wide_masks, b.data(), b.size(), (kStructure + 1) * NirExec::kVaStep);
    check(used != 0, "a structure of instances");
    if (s.moved) check(nm_accel_refit_instances(in, b.data()), "refitting instances");
    b.resize(used);
    k.memory[kStructure] = b;
}

static const std::vector<Type> &instance_rows(bool query) { // Behind the two of an answer: numbers, both matrices and, for a query, the ray
    static const std::vector<Type> rows[2] = {[] { std::vector<Type> t(3, I32.of(4)); t.resize(11, F32.of(4)); return t; }(), [] { std::vector<Type> t(3, I32.of(4)); t.resize(13, F32.of(4)); return t; }()};
    return rows[query];
}
static void test_instances(const std::string &name, const Scene &s, float reach, std::mt19937 &random) {
    const Things world = things(s);
    for (const bool defaults : {true, false}) {
        const Input in = rays(world, defaults ? 256 : 640, reach, random, defaults);
        for (const bool query : {false, true}) {
            const int before = g_failed;
            const std::string how = name + (defaults ? "" : ", all parameters") + (query ? ", intersection_query" : ", intersector");
            Kernel k;
            put(k, s);
            const std::vector<Bytes> out = run(k, in, instance_rows(query), [&](Kernel &k, const Values &v) {
                if (!query) return intersect(k, take_apart(k, v), k.structure(0), 0, true);
                Query q(k, ".instancing.triangle_data");
                q.reset(take_apart(k, v), k.structure(0));
                walk(k, q, [&] { return keep_odd(k, q); });
                Values rows = q.committed();
                q.add_instance(rows, "committed", defaults);
                return rows;
            });
            const std::vector<Answer> a = answers(out);
            uint32_t hits = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const std::string ray = how + ": ray " + std::to_string(i);
                uint32_t numbers[4];
                std::memcpy(numbers, &out[2][16 * i], 16);
                const auto vec = [&](size_t row) {
                    float f[4];
                    std::memcpy(f, &out[row][16 * i], 16);
                    return Vec{f[0], f[1], f[2]};
                };
                const Thing *hit = judge(how, i, world, in.rays[i], in.params[i], a[i], query ? odd : all, numbers[0], 1e-4);
                check(!a[i].more, ray + ": next() after the end");
                hits += a[i].type != 0;
                if (!hit) {
                    check(a[i].type || (numbers[0] == 0 && numbers[1] == 0 && vec(3) == Vec{} && vec(10) == Vec{}), ray + ": nothing was hit, so there is no instance");
                    continue;
                }
                check(numbers[1] == hit->user, ray + ": the number that the program gave the instance");
                Matrix both[2]; // to the object, to the world
                for (size_t c = 0; c < 8; ++c) for (size_t row = 0; row < 3; ++row) both[c / 4][row][c % 4] = vec(3 + c)[row];
                check(both[1] == hit->to_world, ray + ": the way into the world");
                const auto near = [](const Vec &x, const Vec &y) { return std::fabs(x[0] - y[0]) + std::fabs(x[1] - y[1]) + std::fabs(x[2] - y[2]) < 1e-4 * (1 + std::fabs(y[0]) + std::fabs(y[1]) + std::fabs(y[2])); };
                const Vec origin{in.rays[i].origin[0], in.rays[i].origin[1], in.rays[i].origin[2]}, direction{in.rays[i].direction[0], in.rays[i].direction[1], in.rays[i].direction[2]};
                check(near(apply(hit->to_world, apply(both[0], origin, 1), 1), origin), ray + ": the way into the object and back");
                if (query) check(near(apply(hit->to_world, vec(11), 1), origin) && near(apply(hit->to_world, vec(12), 0), direction), ray + ": the ray in the object");
            }
            check(k.leaves_again == 0, how + ": no triangle is tested twice for a ray, but " + std::to_string(k.leaves_again));
            check(hits * 10 > a.size(), how + ": enough rays that hit something");
            done(how + ": " + std::to_string(hits) + " of " + std::to_string(a.size()) + " rays hit, " + std::to_string(k.rays_tested / a.size()) + " nodes for a ray", before);
        }
    }
}

static Scene some_scene(std::mt19937 &random, uint32_t count, float reach, bool wide) {
    Scene s;
    s.of = {soup(40, random, 2, 1), soup(1, random, 0, 2), soup(30, random, 2, 1), soup(12, random, 2, 1), {}, boxes(8, random, 2, 1)};
    for (NmAccelPrimitive &t : s.of[2]) t.opaque = true;  // Whole structures of a kind get a flag for the hardware
    for (NmAccelPrimitive &t : s.of[3]) t.opaque = false;
    for (const NmAccelPrimitive &b : boxes(6, random, 2, 1)) s.of[0].push_back(b); // Both kinds
    s.wide_masks = wide;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t options = random() % 3 ? 0 : random() % 4;
        if (random() % 3 == 0) options |= random() % 2 ? 4 : 8;
        const uint32_t mask = random() % 3 ? ~0u : wide ? 1u << random() % 32 : 1u << random() % 9;
        s.places.push_back({some_matrix(random, reach), options, mask, static_cast<uint32_t>(random()), static_cast<int>(random() % 8) - 1});
        if (s.places.back().of > 5) s.places.back().of = 0;
        if (i % 13 == 12) for (auto &row : s.places.back().to_world) row[0] = 0; // Flat: it is gone
    }
    s.places[0].of = 0, s.places[0].mask = ~0u;
    return s;
}

// Functions that look at a structure of instances
static void test_structure_functions() {
    const int before = g_failed;
    const Matrix still{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    Scene s;
    s.of = {Triangles{}, {{{{-1, -1, 1}, {0, 2, 1}, {1, -1, 1}}, 5, 3, false}}, {{{{-1, -1, 2}, {1, -1, 2}, {0, 2, 2}}, 6, 4, false}}};
    s.places = {{still, 0, 1, 0, 2}, {still, 0, 1, 0, 1}, {still, 0, 1, 0, -1}, {still, 0, 1, 0, 0}, {still, 0, 1, 0, 2}};
    Kernel k;
    put(k, s);
    Input in;
    for (uint32_t i = 0; i < 7; ++i) {
        in.rays.push_back({{0, 0, 0}, 0, {0, 0, 1}, INFINITY}), in.params.push_back({});
        in.params.back().unused = i; // The number of the instance, 5 and 6 do not exist
    }
    const std::vector<Bytes> out = run(k, in, {I32.of(4), I32.of(4), I32.of(4)}, [](Kernel &k, const Values &v) {
        const uint32_t p = k.pointer(I8, 1), s = k.structure(0), number = k.op(InstKind::ExtractElement, 0, I32, {v[3], k.constant(I32, 3)});
        const uint32_t count = k.call_ids("air.get_instance_count_instance_acceleration_structure", k.type(I32), {s}, {p});
        const uint32_t of = k.call_ids("air.get_primitive_acceleration_structure_instance_acceleration_structure", p, {s, number}, {p, k.type(I32)});
        const uint32_t null = k.call_ids("air.is_null_primitive_acceleration_structure", k.type(I1), {of}, {p});
        Values rows = intersect(k, take_apart(k, v), of);
        rows.push_back(pair(k, count, k.cast(1, I32, null)));
        return rows;
    });
    const std::vector<Answer> a = answers(out);
    for (uint32_t i = 0; i < 7; ++i) {
        uint32_t more[2];
        std::memcpy(more, &out[2][16 * i], 8);
        check(more[0] == 5 && more[1] == (i == 2 || i > 4), "how many instances, and which has no structure: " + std::to_string(i));
        check(a[i].type == (i < 2 || i == 4) && a[i].primitive == (i == 1 ? 5 : i == 0 || i == 4 ? 6 : 0), "a ray through the structure of an instance alone: " + std::to_string(i));
    }
    done("the number of instances and their structures", before);
}

// A candidate in an instance, before anything is committed, and a bounding box there
static void test_candidate_in_instance() {
    const int before = g_failed;
    Scene s;
    s.of = {{{{{-1, -1, 1}, {0, 2, 1}, {1, -1, 1}}, 5, 3, false}, {{{-1, -1, 2}, {1, 1, 3}}, 6, 4, false, true}}};
    s.places = {{{{{2, 0, 0, 1}, {0, 2, 0, 0}, {0, 0, 4, 10}}}, 0, 0xff, 77, 0}};
    Input in;
    in.rays.push_back({{1, 0, 0}, 0, {0, 0, 2}, INFINITY}), in.params.push_back({});
    for (const bool box : {false, true}) {
        Kernel k;
        put(k, s);
        const std::vector<Bytes> out = run(k, in, instance_rows(true), [&](Kernel &k, const Values &v) {
            Query q(k, ".instancing.triangle_data");
            q.reset(take_apart(k, v), k.structure(0));
            q.get("next", I1);
            if (box) q.get("next", I1);
            Values rows = pack(k, q.get("get_candidate_intersection_type", I32), q.get("get_candidate_triangle_distance", F32), q.get("get_candidate_primitive_id", I32),
                               q.get("get_candidate_geometry_id", I32), k.constant(F32.of(2), 0), k.constant(I1, 0), k.constant(I1, 0));
            q.add_instance(rows, "candidate", box);
            return rows;
        });
        const std::vector<Answer> a = answers(out);
        // z = 4 * 1 + 10 after 7 steps of 2
        check(a[0].type == (box ? 2 : 1) && a[0].primitive == (box ? 6 : 5) && a[0].geometry == (box ? 4 : 3) && (box || a[0].distance == 7), "a candidate in an instance");
        const auto row = [&](size_t n, const std::array<float, 4> &want) { check(!std::memcmp(&out[n][0], want.data(), 16), "a candidate in an instance, row " + std::to_string(n)); };
        check(from_bytes<uint32_t>(out[2]) == std::vector<uint32_t>({0, 77, 0, 0}), "a candidate's instance");
        row(3, {0.5f, 0, 0, 0}), row(4, {0, 0.5f, 0, 0}), row(5, {0, 0, 0.25f, 0}), row(6, {-0.5f, 0, -2.5f, 0});
        row(7, {2, 0, 0, 0}), row(8, {0, 2, 0, 0}), row(9, {0, 0, 4, 0}), row(10, {1, 0, 10, 0});
        row(11, {0, 0, -2.5f, 0}), row(12, {0, 0, 0.5f, 0});
    }
    done("candidates in an instance", before);
}

// Every bounding box that a ray meets is a candidate once, in whichever instance, also when the triangles are left out.
static void test_boxes_in_instances(std::mt19937 &random) {
    const int before = g_failed;
    const Scene s = some_scene(random, 40, 6, false);
    Input in = rays(things(s), 640, 8, random, false);
    for (size_t i = 0; i < in.params.size(); ++i) { // An opaque triangle would count by itself and make the ray shorter: there must be none
        Params &p = in.params[i];
        if (i % 2) p.geometry_cull = 1;
        else if (p.geometry_cull != 1) p.forced_opacity = 2, p.opacity_cull = 0;
    }
    Kernel k;
    put(k, s);
    const std::vector<Bytes> out = run(k, in, {I32.of(4)}, [](Kernel &k, const Values &v) {
        Query q(k, ".instancing.triangle_data");
        q.reset(take_apart(k, v), k.structure(0));
        const uint32_t count = k.local(I32), sum = k.local(I32);
        for (uint32_t p : {count, sum}) k.store(p, k.constant(I32, 0), 4);
        walk(k, q, [&] {
            const uint32_t box = k.cast(1, I32, k.op(InstKind::Cmp, 32, I1, {q.get("get_candidate_intersection_type", I32), k.constant(I32, 2)}));
            k.store(count, k.bin(0, I32, k.load(I32, count, 4), box), 4);
            const uint32_t id = k.bin(0, I32, k.bin(2, I32, q.of_instance("get_candidate_instance_id"), k.constant(I32, 100)), q.get("get_candidate_primitive_id", I32));
            k.store(sum, k.bin(0, I32, k.load(I32, sum, 4), k.bin(2, I32, box, id)), 4);
            return k.constant(I1, 0);
        });
        return Values{pair(k, k.load(I32, count, 4), k.load(I32, sum, 4))};
    });
    const std::vector<uint32_t> got = from_bytes<uint32_t>(out[0]);
    uint32_t all_boxes = 0;
    for (size_t n = 0; n < in.rays.size(); ++n) {
        const Ray &r = in.rays[n];
        const Params &p = in.params[n];
        uint32_t count = 0, sum = 0;
        for (uint32_t i = 0; i < s.places.size(); ++i) {
            const Place &place = s.places[i];
            const double det = determinant(place.to_world);
            if (place.of < 0 || det == 0 || !(place.mask & p.mask & 0xff) || p.geometry_cull == 2) continue;
            // The ray in the object by Cramer's rule
            const auto solve = [&](const Vec &b) {
                Vec x;
                for (size_t c = 0; c < 3; ++c) {
                    Matrix m = place.to_world;
                    for (size_t row = 0; row < 3; ++row) m[row][c] = b[row];
                    x[c] = determinant(m) / det;
                }
                return x;
            };
            const Vec o = solve({r.origin[0] - place.to_world[0][3], r.origin[1] - place.to_world[1][3], r.origin[2] - place.to_world[2][3]}), d = solve({r.direction[0], r.direction[1], r.direction[2]});
            for (const NmAccelPrimitive &b : s.of[static_cast<size_t>(place.of)]) {
                const bool opaque = p.forced_opacity ? p.forced_opacity == 1 : place.options & 12 ? (place.options & 4) != 0 : b.opaque;
                if (!b.box || (p.opacity_cull == 1 && opaque) || (p.opacity_cull == 2 && !opaque)) continue;
                if (enters_box(corner(b, 0), corner(b, 1), o, d, r.t_min, r.t_max) >= 0) ++count, sum += i * 100 + b.primitive;
            }
        }
        check(got[4 * n] == count && got[4 * n + 1] == sum, "boxes that ray " + std::to_string(n) + " meets: " + std::to_string(got[4 * n]) + ", not " + std::to_string(count));
        all_boxes += count;
    }
    check(all_boxes > 100, "enough boxes that rays meet");
    done("bounding boxes in instances: " + std::to_string(all_boxes) + " candidates", before);
}

// The same rays in vertex and fragment functions, one for each vertex; a fragment function gets one ray only
static void test_stages(std::mt19937 &random) {
    const Scene s = some_scene(random, 20, 6, false);
    const Things world = things(s);
    for (const bool fragment : {false, true}) for (const bool query : {false, true}) {
        const int before = g_failed;
        Kernel k;
        k.ray_tracing = true;
        (fragment ? k.fragment : k.vertex) = true;
        put(k, s);
        const Input in = rays(world, 16, 6, random, true);
        const uint32_t count = fragment ? 1 : 16;
        const std::vector<Bytes> out = k.run({}, {}, {F32.of(4), F32.of(4), F32.of(4)}, count, [&](Kernel &k, const Values &v) {
            // The ray for this vertex out of a list of constants
            Values words(8);
            for (uint32_t w = 0; w < 8; ++w) for (uint32_t i = 0; i < count; ++i) {
                uint32_t bits;
                std::memcpy(&bits, reinterpret_cast<const char *>(&in.rays[i]) + 4 * w, 4);
                const uint32_t c = k.constant(F32, bits);
                words[w] = i ? k.op(InstKind::Select, 0, F32, {k.op(InstKind::Cmp, 32, I1, {v[0], k.constant(I32, i)}), c, words[w]}) : c;
            }
            const auto four = [&](uint32_t from) {
                uint32_t r = k.constant(F32.of(4), 0);
                for (uint32_t c = 0; c < 4; ++c) r = k.op(InstKind::InsertElement, 0, F32.of(4), {r, words[from + c], k.constant(I32, c)});
                return r;
            };
            uint32_t masks = k.op(InstKind::InsertElement, 0, I32.of(4), {k.constant(I32.of(4), 0), k.constant(I32, ~0ull), k.constant(I32, 2)});
            const Lanes l = take_apart(k, {four(0), four(4), k.constant(I32.of(4), 0), masks});
            Values rows;
            if (query) {
                Query q(k, ".instancing.triangle_data");
                q.reset(l, k.structure(0));
                walk(k, q, [&] { return keep_odd(k, q); });
                rows = q.committed();
                q.add_instance(rows, "committed", false);
            } else rows = intersect(k, l, k.structure(0), 0, true);
            for (uint32_t i = 0; i < 3; ++i) rows[i] = k.cast(11, F32.of(4), rows[i]);
            rows.resize(3);
            return rows;
        });
        const std::vector<Answer> a = answers(out);
        uint32_t hits = 0;
        const std::string how = std::string(fragment ? "fragment" : "vertex") + " function, " + (query ? "intersection_query" : "intersector");
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t instance;
            std::memcpy(&instance, &out[2][16 * i], 4);
            judge(how, i, world, in.rays[i], in.params[i], a[i], query ? odd : all, instance, 1e-4);
            hits += a[i].type;
        }
        check(fragment || hits > 3, how + ": enough rays that hit something");
        done(how, before);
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
    const Bytes b = build({{{{-1, -1, 3}, {1, 1, 5}}, 12, 34, false, true}});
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
    const Input in = rays(things(t), 256, 12, random, true);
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

// The program finds the structures in memory, as MTLResourceID: in an argument buffer or behind an address, one for each ray.
static void test_handles_in_memory() {
    const int before = g_failed;
    const Matrix still{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};
    Scene s;
    const Triangles walls = two_walls();
    s.of = {{walls[0]}, {walls[1]}};
    s.places = {{still, 0, 1, 7, 1}, {still, 0, 1, 8, 0}};
    const uint64_t at = NirExec::kVaStep;
    for (const bool instanced : {false, true}) for (const bool argument_buffer : {false, true}) for (const bool heap : {false, true}) {
        Kernel k;
        put(k, s);
        k.structures.clear();
        k.input_is_argbuf = argument_buffer;
        k.textures_in_heap = heap;
        k.ray_tracing = true;
        // Three rays: the first structure, none, the second one
        const std::vector<uint64_t> handles{(kStructure + 2) * at, 0, (kStructure + 3) * at}, top(3, (kStructure + 1) * at);
        const std::vector<Bytes> out = k.run({I64}, {to_bytes(instanced ? top : handles)}, {I32.of(4), I32.of(4), I32.of(4)}, 3, [&](Kernel &k, const Values &) {
            const uint32_t number = k.thread();
            const uint32_t handle = k.load_pointer(k.pointer(I8, 1), k.gep(I64, k.buffer(0), k.bin(2, I32, number, k.constant(I32, 8)), 1));
            Lanes l;
            l.origin = k.constant(F32.of(3), 0);
            l.direction = k.op(InstKind::InsertElement, 0, F32.of(3), {l.origin, k.constant(F32, 0x3f800000), k.constant(I32, 2)});
            l.t_min = k.constant(F32, 0), l.t_max = k.constant(F32, 0x41200000);
            for (uint32_t v : {0u, 0u, 0u, 0u, 0u, 3u, ~0u, ~0u, 0u}) l.words.push_back(k.constant(I32, v));
            l.accept_any = k.constant(I1, 0), l.mask = k.constant(I32, ~0ull);
            Values rows = intersect(k, l, handle, 0, instanced);
            if (!instanced) rows.push_back(k.constant(I32.of(4), 0));
            rows.resize(3);
            return rows;
        });
        const std::vector<Answer> a = answers(out);
        const std::vector<uint32_t> of = from_bytes<uint32_t>(out[2]);
        for (uint32_t i = 0; i < 3; ++i) {
            const uint32_t want = instanced || i == 0 ? 5 : i == 2 ? 6 : 0;
            check(a[i].type == (want != 0) && a[i].primitive == want && a[i].distance == (want == 6 ? 2 : want == 5 ? 1 : 0) && (!instanced || (of[4 * i] == 1 && of[4 * i + 1] == 8)),
                  "a structure from memory, ray " + std::to_string(i));
        }
    }
    done("structures from memory and argument buffers", before);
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
    refused(k, [&](Kernel &k, const Values &) { return Query(k, ".instancing.triangle_data.max_levels"), nothing(k); }, "only instancing with one level");
    refused(k, [&](Kernel &k, const Values &) { return Query(k, ".primitive_motion"), nothing(k); }, "only instancing with one level");
    refused(k, [&](Kernel &k, const Values &) {
        Query q(k);
        q.tags = ".instancing";
        q.tell("abort");
        return nothing(k);
    }, "an object of another type");
    refused(k, [&](Kernel &k, const Values &) { return k.call_ids("air.get_data_pointer_instance_acceleration_structure", k.pointer(I8, 1), {k.structure(0)}, {k.pointer(I8, 1)}), nothing(k); }, "not supported");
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
        Triangles both = soup(100, random, 5, 2);
        for (const NmAccelPrimitive &x : boxes(100, random, 5, 2)) both.push_back(x);
        test_scene("triangles and boxes", both, 10, random);
        const Triangles t = soup(300, random, 6, 1.5f);
        const nm_accel::Tree deep = chain(t); // 43 levels, for a stack of 8
        test_scene("300 triangles, one below the other", t, 12, random, &deep);

        test_structure_functions();
        test_handles_in_memory();
        test_candidate_in_instance();
        test_boxes_in_instances(random);
        test_stages(random);
        test_instances("one instance", some_scene(random, 1, 1, false), 6, random);
        test_instances("30 instances", some_scene(random, 30, 8, false), 12, random);
        test_instances("30 instances, 32 bits of masks", some_scene(random, 30, 8, true), 12, random);
        Scene s = some_scene(random, 60, 8, false);
        s.moved = true;
        test_instances("60 instances, refitted", s, 12, random);
        // The stack of 8 is not enough for the instance alone, so what lies outside of it is lost
        s = {};
        s.of = {t}, s.trees = {&deep};
        for (uint32_t i = 0; i < 30; ++i) {
            s.places.push_back({some_matrix(random, 0), 0, 0xff, i, 0});
            for (int c = 0; c < 3; ++c) s.places.back().to_world[c][3] = static_cast<float>(std::pow(1.2, i)) * (c + 1);
        }
        test_instances("deep in both levels", s, 40, random);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        ++g_failed;
    }
    std::printf("test_air_ray_query: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed != 0;
}

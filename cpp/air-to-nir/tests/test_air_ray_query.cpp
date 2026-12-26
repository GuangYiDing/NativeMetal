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

constexpr uint32_t kTable = 27, kLimits = 28, kCorners = 29; // Buffers behind those of the structures
// The numbers of the intersection functions, as the driver would give them out: not the places in a table
enum : uint32_t { kNone = 0, kOdd = 7, kSide = 9, kLimit = 12, kBall = 30, kSmallBall = 31, kWorldBall = 45, kFirst = 50, kNever = 51, kAt = 52, kOutside = 53 };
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
    uint32_t offset = 0; // into a table of functions: that of the geometry and, in an instance, its own
};
using Things = std::vector<Thing>;
static Things things(const Triangles &t) {
    Things r;
    for (const NmAccelPrimitive &x : t) if (nm_accel_is_active(x) && !x.box) r.push_back({{corner(x, 0), corner(x, 1), corner(x, 2)}, x.primitive, x.geometry, x.opaque, 0, 0, 0, ~0u, {}, false, x.table_offset});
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
struct Payload { uint32_t pointer = 0, bytes = 0; };
static Values intersect(Kernel &k, const Lanes &l, uint32_t structure, uint32_t table = 0, bool instanced = false, const Payload &payload = {}, bool curves = false) {
    const uint32_t device = k.pointer(I8, 1), thread = k.pointer(I8, 0), v3 = k.type(F32.of(3)), f = k.type(F32), i = k.type(I32);
    if (!table) table = k.call_ids("air.get_null_intersection_function_table", device, {}, {});
    Values args{l.origin, l.direction, l.t_min, l.t_max, structure}, types{v3, v3, f, f, device};
    if (instanced) args.push_back(l.mask), types.push_back(i);
    for (uint32_t v : {table, payload.pointer ? payload.pointer : k.null(thread), k.constant(I64, payload.bytes)}) args.push_back(v);
    for (uint32_t t : {device, thread, k.type(I64)}) types.push_back(t);
    for (uint32_t w : l.words) args.push_back(w), types.push_back(i);
    if (instanced) args.push_back(k.constant(I1, 0)), types.push_back(k.type(I1));
    args.push_back(l.accept_any), types.push_back(k.type(I1));
    Values fields{i, f, i, i, device};
    if (instanced) fields.insert(fields.end(), {i, i});
    fields.insert(fields.end(), {k.type(F32.of(2)), k.type(I1)});
    if (curves) fields.push_back(f);
    if (instanced) fields.insert(fields.end(), 8, v3);
    const uint32_t r = k.call_ids(std::string("air.intersect") + (instanced ? ".instancing" : "") + ".triangle_data" + (curves ? ".curve_data" : "") + (instanced ? ".world_space_data" : ""), k.structure_type(fields), args, types);
    const uint32_t at = instanced ? 7 : 5;
    Values rows = pack(k, k.extract(r, 0, I32), k.extract(r, 1, F32), k.extract(r, 2, I32), k.extract(r, 3, I32), k.extract(r, at, F32.of(2)), k.extract(r, at + 1, I1), k.constant(I1, 0));
    if (!instanced) return rows;
    rows.push_back(pair(k, k.extract(r, 5, I32), k.extract(r, 6, I32)));
    Values columns;
    for (uint32_t c = 0; c < 8; ++c) columns.push_back(k.extract(r, 9 + curves + c, F32.of(3)));
    put_columns(k, rows, columns);
    return rows;
}

struct Query {
    Kernel &k;
    uint32_t handle;
    std::string tags = ".triangle_data";
    uint32_t assume_identity = 0; // The bool to hand over, 0: false
    uint32_t type() const { return k.pointer(I8, 0); }
    std::string name(const std::string &call) const { return "air." + call + "_intersection_query" + tags; }
    explicit Query(Kernel &kernel, const std::string &t = ".triangle_data") : k(kernel), handle(0), tags(t) { handle = k.call_ids(name("allocate"), type(), {}, {}); }
    uint32_t get(const std::string &call, Type t) const { return k.call_ids(name(call), k.type(t), {handle}, {type()}); }
    void tell(const std::string &call) const { k.call_ids(name(call), k.void_type(), {handle}, {type()}); }
    bool instanced() const { return tags.find("instancing") != std::string::npos; }
    void reset(const Lanes &l, uint32_t structure) const {
        const uint32_t v3 = k.type(F32.of(3)), f = k.type(F32);
        // With instances their mask behind the structure and assume_identity_transforms before the last flag
        Values args{handle, l.origin, l.direction, l.t_min, l.t_max, structure}, types{type(), v3, v3, f, f, k.pointer(I8, 1)};
        if (instanced()) args.push_back(l.mask), types.push_back(k.type(I32));
        for (uint32_t w : l.words) args.push_back(w), types.push_back(k.type(I32));
        if (instanced()) args.push_back(assume_identity ? assume_identity : k.constant(I1, 0)), types.push_back(k.type(I1));
        args.push_back(l.accept_any), types.push_back(k.type(I1));
        k.call_ids(name("reset"), k.void_type(), args, types);
    }
    uint32_t of_instance(const std::string &call) const { return get(call, I32); } // Apple's compiler leaves out the level that the header names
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

static std::vector<Bytes> run(Kernel &k, const Input &in, const std::vector<Type> &out, const Kernel::Body &body, const std::vector<Bytes> &more = {}) { // more: buffers 4 and up
    k.ray_tracing = true;
    const Type v4 = F32.of(4), i4 = I32.of(4);
    std::vector<uint32_t> split[4];
    for (size_t i = 0; i < in.rays.size(); ++i) {
        uint32_t w[16];
        std::memcpy(w, &in.rays[i], 32), std::memcpy(w + 8, &in.params[i], 32);
        for (int part = 0; part < 4; ++part) split[part].insert(split[part].end(), w + 4 * part, w + 4 * part + 4);
    }
    std::vector<Type> types{v4, v4, i4, i4};
    std::vector<Bytes> data{to_bytes(split[0]), to_bytes(split[1]), to_bytes(split[2]), to_bytes(split[3])};
    types.resize(4 + more.size(), I32), data.insert(data.end(), more.begin(), more.end());
    return k.run(types, data, out, static_cast<uint32_t>(in.rays.size()), body);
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

struct Place { Matrix to_world; uint32_t options, mask, user; int of; uint32_t offset = 0; }; // of: which structure; -1: none. offset: into a table of functions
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
// The ray in the space of an object, by Cramer's rule
static std::pair<Vec, Vec> into_object(const Matrix &m, const Ray &r) {
    const auto solve = [&](const Vec &b) {
        Vec x;
        for (size_t c = 0; c < 3; ++c) {
            Matrix n = m;
            for (size_t row = 0; row < 3; ++row) n[row][c] = b[row];
            x[c] = determinant(n) / determinant(m);
        }
        return x;
    };
    return {solve({r.origin[0] - m[0][3], r.origin[1] - m[1][3], r.origin[2] - m[2][3]}), solve({r.direction[0], r.direction[1], r.direction[2]})};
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
            t.to_world = p.to_world, t.mirrored = determinant(p.to_world) < 0, t.offset += p.offset;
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
        n.options = p.options, n.mask = p.mask, n.user_id = p.user, n.table_offset = p.offset;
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
            if (place.of < 0 || determinant(place.to_world) == 0 || !(place.mask & p.mask & 0xff) || p.geometry_cull == 2) continue;
            const auto [o, d] = into_object(place.to_world, r);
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

static std::vector<IntersectionFunctionTarget> make_functions(bool instanced);
static Bytes make_table(const std::vector<uint32_t> &numbers);

// The same rays in vertex and fragment functions, one for each vertex; a fragment function gets one ray only
static void test_stages(std::mt19937 &random) {
    const Scene s = some_scene(random, 20, 6, false);
    const Things world = things(s);
    for (const bool fragment : {false, true}) for (const int way : {0, 1, 2}) { // intersector, intersection_query, intersector with a function
        const bool query = way == 1, function = way == 2;
        const int before = g_failed;
        Kernel k;
        k.ray_tracing = true;
        (fragment ? k.fragment : k.vertex) = true;
        put(k, s);
        if (function) k.functions = make_functions(true), k.tables = {kTable}, k.memory[kTable] = make_table({kOdd});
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
            } else rows = intersect(k, l, k.structure(0), function ? k.table(0) : 0, true);
            for (uint32_t i = 0; i < 3; ++i) rows[i] = k.cast(11, F32.of(4), rows[i]);
            rows.resize(3);
            return rows;
        });
        const std::vector<Answer> a = answers(out);
        uint32_t hits = 0;
        const std::string how = std::string(fragment ? "fragment" : "vertex") + " function, " + (query ? "intersection_query" : function ? "intersector with a table" : "intersector");
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t instance;
            std::memcpy(&instance, &out[2][16 * i], 4);
            judge(how, i, world, in.rays[i], in.params[i], a[i], query || function ? odd : all, instance, 1e-4);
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

// ---- Intersection functions

static uint64_t address_of(uint32_t buffer) { return (buffer + 1) * NirExec::kVaStep; }
static Bytes make_table(const std::vector<uint32_t> &numbers) {
    NmAccelTable t{};
    t.count = static_cast<uint32_t>(numbers.size());
    t.buffers[5] = address_of(kLimits), t.buffers[30] = address_of(kCorners);
    Bytes b(sizeof t + 4 * numbers.size());
    std::memcpy(b.data(), &t, sizeof t);
    if (!numbers.empty()) std::memcpy(b.data() + sizeof t, numbers.data(), 4 * numbers.size());
    return b;
}
static uint32_t corners_at(uint32_t instance, uint32_t geometry, uint32_t primitive) { return instance * 512 + geometry * 64 + primitive; }

// Float arithmetic in a function's body
struct Math {
    Kernel &k;
    uint32_t c(float v) const { return k.constant(F32, std::bit_cast<uint32_t>(v)); }
    uint32_t add(uint32_t a, uint32_t b) const { return k.bin(0, F32, a, b); }
    uint32_t sub(uint32_t a, uint32_t b) const { return k.bin(1, F32, a, b); }
    uint32_t mul(uint32_t a, uint32_t b) const { return k.bin(2, F32, a, b); }
    uint32_t part(uint32_t v, uint32_t n, Type t = F32) const { return k.op(InstKind::ExtractElement, 0, t, {v, k.constant(I32, n)}); }
    uint32_t dot(const Values &a, const Values &b) const { return add(add(mul(a[0], b[0]), mul(a[1], b[1])), mul(a[2], b[2])); }
    Values parts(uint32_t v) const { return {part(v, 0), part(v, 1), part(v, 2)}; }
    uint32_t less(uint32_t a, uint32_t b, bool or_equal = false) const { return k.op(InstKind::Cmp, or_equal ? 5 : 4, I1, {a, b}); }
    uint32_t both(uint32_t a, uint32_t b) const { return k.bin(10, I1, a, b); }
    uint32_t choose(uint32_t c, Type t, uint32_t a, uint32_t b) const { return k.op(InstKind::Select, 0, t, {c, a, b}); }
};

// {accepted, distance} for the ball in the middle of a box, whose corners are number `index` of the buffer
static Values ball(Kernel &k, const Values &o, const Values &d, uint32_t t_min, uint32_t t_max, uint32_t corners, uint32_t index, uint32_t scale) {
    const Math m{k};
    Values middle, half;
    for (uint32_t c = 0; c < 3; ++c) {
        const auto corner = [&](uint32_t n) { return k.load(F32, k.gep(F32, corners, k.bin(0, I32, k.bin(2, I32, index, k.constant(I32, 24)), k.constant(I32, 4 * (3 * n + c))), 1), 4); };
        const uint32_t low = corner(0), high = corner(1);
        middle.push_back(m.mul(m.add(low, high), m.c(0.5f))), half.push_back(m.mul(m.sub(high, low), m.c(0.5f)));
    }
    uint32_t radius = m.choose(m.less(half[0], half[1]), F32, half[0], half[1]);
    radius = m.mul(m.choose(m.less(radius, half[2]), F32, radius, half[2]), scale);
    const Values from{m.sub(o[0], middle[0]), m.sub(o[1], middle[1]), m.sub(o[2], middle[2])};
    const uint32_t a = m.dot(d, d), b = m.dot(from, d), c = m.sub(m.dot(from, from), m.mul(radius, radius)), inside = m.sub(m.mul(b, b), m.mul(a, c));
    const uint32_t root = k.call("air.sqrt.f32", F32, {m.choose(m.less(inside, m.c(0)), F32, m.c(0), inside)}, {F32});
    const uint32_t t = k.bin(4, F32, m.sub(m.sub(m.c(0), b), root), a);
    return {m.both(m.less(m.c(0), inside), m.both(m.less(t_min, t, true), m.less(t, t_max, true))), t};
}

static std::vector<IntersectionFunctionTarget> make_functions(bool instanced) {
    using Arg = Kernel::FunctionArg;
    std::vector<IntersectionFunctionTarget> r;
    std::vector<std::string> tags{"air.triangle_data"};
    if (instanced) tags = {"air.instancing", "air.triangle_data", "air.world_space_data"};
    const auto add = [&](uint32_t number, const char *kind, std::vector<Arg> args, const Kernel::FunctionResults &results, const Kernel::Body &body) {
        std::vector<std::string> all{kind};
        all.insert(all.end(), tags.begin(), tags.end());
        r.push_back({number, Kernel::intersection_function("f" + std::to_string(number), all, args, results, body)});
    };
    const Arg payload{"air.payload", I8, 8}, primitive{"air.primitive_id", I32}, geometry{"air.geometry_id", I32};
    const Arg instance = instanced ? Arg{"air.instance_id", I32} : Arg{"air.instance_intersection_function_table_offset", I32}; // 0 without instances
    const Kernel::FunctionResults accept{{"air.accept_intersection", I1}}, and_distance{{"air.accept_intersection", I1}, {"air.distance", F32}}, and_search{{"air.continue_search", I1}, {"air.accept_intersection", I1}};
    // The payload counts how often a function was asked and has the last one that was accepted
    const auto tell = [](Kernel &k, uint32_t payload, uint32_t primitive, uint32_t geometry, uint32_t accepted) {
        const uint32_t count = k.gep(I32, payload, k.constant(I32, 0), 5), last = k.gep(I32, payload, k.constant(I32, 4), 5);
        k.store(count, k.bin(0, I32, k.load(I32, count, 4), k.constant(I32, 1)), 4);
        const uint32_t name = k.bin(11, I32, k.bin(11, I32, primitive, k.bin(7, I32, geometry, k.constant(I32, 16))), k.constant(I32, 1u << 31));
        k.store(last, k.op(InstKind::Select, 0, I32, {accepted, name, k.load(I32, last, 4)}), 4);
    };
    // Accepts an odd sum of numbers. Two of them are ushort, and nothing but a bool comes back
    add(kOdd, "air.triangle", {{"air.geometry_id", I16}, {"air.primitive_id", I16}, instance}, accept, [](Kernel &k, const Values &v) {
        const uint32_t sum = k.bin(0, I32, k.bin(0, I32, k.cast(1, I32, v[0]), k.cast(1, I32, v[1])), v[2]);
        return Values{k.op(InstKind::Cmp, 33, I1, {k.bin(10, I32, sum, k.constant(I32, 1)), k.constant(I32, 0)})};
    });
    // One part of the front of a triangle and the other one of its back
    add(kSide, "air.triangle", {{"air.barycentric_coord", F32.of(2)}, {"air.front_facing", I1}, payload, primitive, geometry}, accept, [&](Kernel &k, const Values &v) {
        const Math m{k};
        const uint32_t yes = k.bin(12, I1, m.less(m.c(0.25f), m.part(v[0], 0)), v[1]);
        tell(k, v[2], v[3], v[4], yes);
        return Values{yes};
    });
    // Not farther than the buffer says for the primitive
    add(kLimit, "air.triangle", {{"air.buffer", I8, 5}, {"air.distance", F32}, primitive, geometry, payload}, and_search, [&](Kernel &k, const Values &v) {
        const uint32_t yes = Math{k}.less(v[1], k.load(F32, k.gep(F32, v[0], k.bin(2, I32, v[2], k.constant(I32, 4)), 1), 4));
        tell(k, v[4], v[2], v[3], yes);
        return Values{k.constant(I1, 1), yes};
    });
    const auto index = [](Kernel &k, uint32_t instance, uint32_t geometry, uint32_t primitive) {
        return k.bin(0, I32, k.bin(0, I32, k.bin(2, I32, instance, k.constant(I32, 512)), k.bin(2, I32, geometry, k.constant(I32, 64))), primitive);
    };
    std::vector<Arg> of_ball{{"air.origin", F32.of(3)}, {"air.direction", F32.of(3)}, {"air.min_distance", F32}, {"air.max_distance", F32}, primitive, geometry, instance, payload, {"air.buffer", I8, 30}};
    add(kBall, "air.bounding_box", of_ball, and_distance, [&](Kernel &k, const Values &v) {
        const Math m{k};
        const Values r = ball(k, m.parts(v[0]), m.parts(v[1]), v[2], v[3], v[8], index(k, v[6], v[5], v[4]), m.c(1));
        tell(k, v[7], v[4], v[5], r[0]);
        return r;
    });
    // Smaller by what the function is told about the place in the table and opacity
    std::vector<Arg> of_small = of_ball;
    of_small.insert(of_small.end(), {{"air.geometry_intersection_function_table_offset", I32}, {"air.instance_intersection_function_table_offset", I16}, {"air.opaque_primitive", I1}});
    add(kSmallBall, "air.bounding_box", of_small, and_distance, [&](Kernel &k, const Values &v) {
        const Math m{k};
        const uint32_t offsets = k.bin(0, I32, k.bin(2, I32, v[9], k.constant(I32, 3)), k.cast(1, I32, v[10]));
        const uint32_t scale = m.mul(m.sub(m.c(1), m.mul(k.cast(5, F32, offsets), m.c(0.02f))), m.choose(v[11], F32, m.c(1), m.c(0.75f)));
        const Values r = ball(k, m.parts(v[0]), m.parts(v[1]), v[2], v[3], v[8], index(k, v[6], v[5], v[4]), scale);
        tell(k, v[7], v[4], v[5], r[0]);
        return r;
    });
    // The box counts with what the middle of its first corner and its second one says, or with a distance that no ray has; ends the search in both cases
    const Kernel::FunctionResults all_three{{"air.accept_intersection", I1}, {"air.continue_search", I1}, {"air.distance", F32}};
    add(kAt, "air.bounding_box", {{"air.min_distance", F32}}, all_three, [](Kernel &k, const Values &v) { return Values{k.constant(I1, 1), k.constant(I1, 0), k.bin(0, F32, v[0], Math{k}.c(0.75f))}; });
    add(kOutside, "air.bounding_box", {{"air.min_distance", F32}}, all_three, [](Kernel &k, const Values &v) { return Values{k.constant(I1, 1), k.constant(I1, 0), k.bin(1, F32, v[0], Math{k}.c(0.75f))}; });
    if (instanced) { // kBall with the ray in the world and the way from there into the object
        std::vector<Arg> of_world = of_ball;
        of_world[0].word = "air.world_space_origin", of_world[1].word = "air.world_space_direction";
        for (const char *x : {"air.world_to_object_transform", "air.object_to_world_transform", "air.user_instance_id"}) of_world.push_back({x, I32});
        add(kWorldBall, "air.bounding_box", of_world, and_distance, [&](Kernel &k, const Values &v) {
            const Math m{k};
            const auto times = [&](uint32_t matrix, const Values &p, bool place) {
                Values columns[4], r;
                for (uint32_t c = 0; c < 4; ++c) columns[c] = m.parts(k.load(F32.of(3), k.gep(F32.of(3), matrix, k.constant(I32, 16 * c), 0), 16));
                for (uint32_t c = 0; c < 3; ++c) r.push_back(m.dot({columns[0][c], columns[1][c], columns[2][c]}, p));
                for (uint32_t c = 0; place && c < 3; ++c) r[c] = m.add(r[c], columns[3][c]);
                return r;
            };
            const Values from = m.parts(v[0]), o = times(v[9], from, true), d = times(v[9], m.parts(v[1]), false), back = times(v[10], o, true);
            const Values r = ball(k, o, d, v[2], v[3], v[8], index(k, v[6], v[5], v[4]), m.c(1));
            uint32_t right = k.op(InstKind::Cmp, 32, I1, {v[11], k.bin(2, I32, v[6], k.constant(I32, 1000003))}); // As the scene has them
            for (uint32_t c = 0; c < 3; ++c) { // And the other matrix leads back
                const uint32_t off = m.sub(back[c], from[c]);
                right = m.both(right, m.less(m.mul(off, off), m.c(1e-2f)));
            }
            tell(k, v[7], v[4], v[5], m.both(r[0], right));
            return Values{m.both(r[0], right), r[1]};
        });
    }
    // Ends the search with the first one
    add(kFirst, "air.triangle", {payload, primitive, geometry}, and_search, [&](Kernel &k, const Values &v) { return tell(k, v[0], v[1], v[2], k.constant(I1, 1)), Values{k.constant(I1, 0), k.constant(I1, 1)}; });
    // Only counts
    add(kNever, "air.triangle", {payload, primitive, geometry}, and_search, [&](Kernel &k, const Values &v) { return tell(k, v[0], v[1], v[2], k.constant(I1, 0)), Values{k.constant(I1, 0), k.constant(I1, 0)}; });
    return r;
}

// What a function decides about a thing that a ray meets, from what the function above is meant to do
struct Decision { double t = -1; bool accepted = false, unsure = false, has_payload = false; };
struct Shape { Thing thing; bool box = false; uint32_t function = kNone, geometry_offset = 0, instance_offset = 0; };
static Decision decide(const Shape &s, const Ray &r, const Params &p, const std::vector<float> &limits) {
    Decision d;
    const Thing &x = s.thing;
    if (!s.box) {
        const Meets m = meets(x, r, p);
        if (m.t < 0) return d;
        d.t = m.t;
        if (m.opaque) return d.accepted = true, d;
        d.has_payload = s.function == kSide || s.function == kLimit;
        if (s.function == kOdd) d.accepted = odd(x);
        else if (s.function == kSide) {
            const Vec e1 = x.v[1] - x.v[0], e2 = x.v[2] - x.v[0], n = cross(e1, e2);
            const Vec at{r.origin[0] + m.t * r.direction[0] - x.v[0][0], r.origin[1] + m.t * r.direction[1] - x.v[0][1], r.origin[2] + m.t * r.direction[2] - x.v[0][2]};
            const double first = dot(cross(at, e2), n) / dot(n, n);
            d.accepted = (first > 0.25) != m.front, d.unsure = std::fabs(first - 0.25) < 1e-3;
        } else if (s.function == kLimit) d.accepted = m.t < limits[x.primitive], d.unsure = std::fabs(m.t - limits[x.primitive]) < 1e-3;
        else d.accepted = true;
        return d;
    }
    const bool instance_opaque = x.options & 4 ? true : x.options & 8 ? false : x.opaque, opaque = p.forced_opacity ? p.forced_opacity == 1 : instance_opaque;
    if (!(x.mask & p.mask) || p.geometry_cull == 2 || (p.opacity_cull == 1 && opaque) || (p.opacity_cull == 2 && !opaque)) return d;
    if (s.function != kBall && s.function != kSmallBall && s.function != kWorldBall) return d;
    d.has_payload = true;
    const auto [o, along] = into_object(x.to_world, r);
    Vec middle;
    double radius = INFINITY;
    for (size_t c = 0; c < 3; ++c) middle[c] = (x.v[0][c] + x.v[1][c]) / 2, radius = std::min(radius, (x.v[1][c] - x.v[0][c]) / 2);
    if (s.function == kSmallBall) radius *= (1 - 0.02 * (3 * s.geometry_offset + s.instance_offset)) * (opaque ? 1 : 0.75);
    // The place of the ray that is next to the middle, and from there back to the surface
    const Vec to = middle - o;
    const double length2 = dot(along, along), next = dot(to, along) / length2;
    const Vec off{o[0] + next * along[0] - middle[0], o[1] + next * along[1] - middle[1], o[2] + next * along[2] - middle[2]};
    const double left = radius * radius - dot(off, off);
    d.unsure = std::fabs(left) < 0.01 * radius * radius + 1e-6 * dot(to, to); // A ball of nearly nothing is lost in the rounding of floats
    if (left < 0) return d;
    d.t = next - std::sqrt(left / length2);
    d.unsure |= std::fabs(d.t - r.t_min) < 1e-3 || std::fabs(d.t - r.t_max) < 1e-3;
    d.accepted = d.t >= r.t_min && d.t <= r.t_max;
    return d;
}

static void judge_functions(const std::string &how, const std::vector<Shape> &world, const Input &in, const std::vector<Bytes> &out, const std::vector<float> &limits, size_t functions) {
    const std::vector<Answer> a = answers(out);
    uint32_t hits[3] = {}, skipped = 0;
    std::map<uint32_t, uint32_t> accepted; // By function
    for (const Shape &s : world) if (s.function != kNone && s.box == (s.function == kBall || s.function == kSmallBall || s.function == kWorldBall)) accepted[s.function];
    for (size_t i = 0; i < a.size(); ++i) {
        const std::string ray = how + ": ray " + std::to_string(i);
        uint32_t more[4]; // instance, its user's number, payload
        std::memcpy(more, &out[2][16 * i], 16);
        double nearest = -1;
        const Shape *named = nullptr;
        bool unsure = false;
        for (const Shape &s : world) {
            const Decision d = decide(s, in.rays[i], in.params[i], limits);
            unsure |= d.unsure;
            if (s.box == (a[i].type == 2) && s.thing.primitive == a[i].primitive && s.thing.geometry == a[i].geometry && s.thing.instance == more[0]) named = &s;
            if (d.accepted && (nearest < 0 || d.t < nearest)) nearest = d.t;
        }
        if (unsure) { ++skipped; continue; }
        if (!check(a[i].type <= 2 && (a[i].type != 0) == (nearest >= 0), ray + ": type " + std::to_string(a[i].type) + ", nearest " + std::to_string(nearest))) continue;
        ++hits[a[i].type];
        if (a[i].type == 0) { check(more[3] == 0, ray + ": nothing was accepted"); continue; }
        if (!check(named != nullptr, ray + ": names something")) continue;
        const Decision d = decide(*named, in.rays[i], in.params[i], limits);
        check(d.accepted, ray + ": what it names counts");
        if (named->function != kNone) ++accepted[named->function];
        const double error = 2e-3 * (1 + d.t);
        check(std::fabs(d.t - a[i].distance) < error && (in.params[i].accept_any || std::fabs(nearest - a[i].distance) < error),
              ray + ": distance " + std::to_string(a[i].distance) + " of something at " + std::to_string(d.t) + ", nearest " + std::to_string(nearest));
        if (d.has_payload) check(more[2] > 0 && more[3] == (named->thing.primitive | named->thing.geometry << 16 | 1u << 31), ray + ": the payload is that of the last one accepted");
    }
    check(hits[1] * 20 > a.size() && hits[2] * 20 > a.size(), how + ": enough rays that hit something: " + std::to_string(hits[1]) + " triangles, " + std::to_string(hits[2]) + " boxes");
    check(skipped * 4 < a.size(), how + ": few rays are undecided: " + std::to_string(skipped));
    check(accepted.size() == functions, how + ": every function is asked");
    for (const auto &[function, times] : accepted) check(times > 0, how + ": function " + std::to_string(function) + " has accepted something");
}

static uint32_t new_payload(Kernel &k) {
    const uint32_t p = k.local(I32.of(2));
    k.store(p, k.constant(I32.of(2), 0), 8);
    return p;
}
static Values with_payload(Kernel &k, Values rows, uint32_t payload, bool instanced) {
    const Math m{k};
    const uint32_t p = k.load(I32.of(2), payload, 8);
    uint32_t row = k.constant(I32.of(4), 0);
    for (uint32_t c = 0; c < 4; ++c) if (c > 1 || instanced) row = k.op(InstKind::InsertElement, 0, I32.of(4), {row, c > 1 ? m.part(p, c - 2, I32) : m.part(rows[2], c, I32), k.constant(I32, c)});
    return {rows[0], rows[1], row};
}
static std::vector<Shape> shapes(const Things &triangles, const Scene &s, bool instanced, const std::vector<uint32_t> &table, std::vector<float> &corners) {
    std::vector<Shape> r;
    const auto function_at = [&](uint32_t place) { return place < table.size() ? table[place] : +kNone; };
    for (const Thing &t : triangles) r.push_back({t, false, function_at(t.offset), 0, 0});
    corners.assign(6 * corners_at(static_cast<uint32_t>(s.places.size()) + 1, 0, 0), 0);
    for (uint32_t i = 0; i < s.places.size(); ++i) {
        const Place &p = s.places[i];
        if (p.of < 0 || determinant(p.to_world) == 0) continue;
        for (const NmAccelPrimitive &b : s.of[static_cast<size_t>(p.of)]) {
            if (!b.box) continue;
            Shape x{{{corner(b, 0), corner(b, 1), {}}, b.primitive, b.geometry, b.opaque, i, p.user, p.options, instanced ? p.mask & 0xff : ~0u, p.to_world, false, b.table_offset + p.offset}, true, 0, b.table_offset, p.offset};
            x.function = function_at(x.thing.offset);
            r.push_back(x);
            for (uint32_t c = 0; c < 6; ++c) corners[6 * corners_at(i, b.geometry, b.primitive) + c] = b.v[c / 3][c % 3];
        }
    }
    return r;
}

static void test_functions(std::mt19937 &random) {
    std::uniform_real_distribution<float> u(0, 1);
    std::vector<float> limits(64);
    for (float &l : limits) l = 0.3f + 1.2f * u(random);
    for (const bool instanced : {false, true}) {
        // Everything can be at every place: also a function for the other kind of primitive, none, and a place behind the end
        const std::vector<uint32_t> table{kOdd, kBall, kSide, kSmallBall, kNone, kLimit, instanced ? kWorldBall : kBall};
        Scene s = instanced ? some_scene(random, 24, 5, false) : Scene{};
        if (!instanced) {
            s.of = {soup(120, random, 5, 2)};
            for (const NmAccelPrimitive &b : boxes(120, random, 5, 3)) s.of[0].push_back(b);
            s.places = {{{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}, 0, ~0u, 0, 0}};
        }
        static constexpr uint32_t places[6] = {0, 5, 2, 7, 3, 1}; // By geometry; the last three are of boxes
        for (size_t n = 0; n < s.of.size(); ++n) for (NmAccelPrimitive &x : s.of[n]) x.table_offset = instanced ? static_cast<uint32_t>(x.geometry + n) % 5 : places[x.geometry];
        for (uint32_t i = 0; instanced && i < s.places.size(); ++i) s.places[i].offset = i * 7 % 4, s.places[i].user = i * 1000003;
        std::vector<float> corners;
        const Things triangles = instanced ? things(s) : things(s.of[0]);
        const std::vector<Shape> world = shapes(triangles, s, instanced, table, corners);
        Things goals = triangles; // Half of the rays go to the middle of a box
        for (size_t n = 0; goals.size() < 2 * triangles.size() || n % world.size(); ++n) if (const Shape &b = world[n % world.size()]; b.box) {
            Thing t = b.thing;
            Vec middle;
            for (size_t c = 0; c < 3; ++c) middle[c] = (t.v[0][c] + t.v[1][c]) / 2;
            t.v[0] = t.v[1] = t.v[2] = apply(t.to_world, middle, 1);
            goals.push_back(t);
        }
        for (const bool defaults : {true, false}) for (const bool from_memory : {false, true}) {
            const int before = g_failed;
            const std::string how = std::string("intersection functions") + (instanced ? ", instances" : "") + (defaults ? "" : ", all parameters") + (from_memory ? ", table from an argument buffer" : "");
            Kernel k;
            if (instanced) put(k, s);
            else k.structures = {kStructure}, k.memory[kStructure] = build(s.of[0]);
            k.functions = make_functions(instanced);
            k.tables = {kTable};
            k.memory[kTable] = make_table(table), k.memory[kLimits] = to_bytes(limits), k.memory[kCorners] = to_bytes(corners);
            if (from_memory) k.memory[kTable + 3] = to_bytes(std::vector<uint64_t>{0, address_of(kTable)}); // Argument 27 then is the memory that has the handle
            if (from_memory) k.tables = {kTable + 3};
            const Input in = rays(goals, defaults ? 256 : 640, instanced ? 10 : 8, random, defaults);
            const std::vector<Bytes> out = run(k, in, {I32.of(4), I32.of(4), I32.of(4)}, [&](Kernel &k, const Values &v) {
                const uint32_t payload = new_payload(k);
                const uint32_t handle = !from_memory ? k.table(0) : k.load_pointer(k.pointer(I8, 1), k.gep(I64, k.table(0), k.constant(I32, 8), 1));
                return with_payload(k, intersect(k, take_apart(k, v), k.structure(0), handle, instanced, {payload, 8}, defaults), payload, instanced);
            });
            judge_functions(how, world, in, out, limits, instanced ? 6 : 5);
            check(k.leaves_again == 0, how + ": nothing is tested twice for a ray, but " + std::to_string(k.leaves_again));
            done(how, before);
        }
    }
}

// How often functions are called, and tables that are not there
static void test_single_functions(std::mt19937 &random) {
    const int before = g_failed;
    Triangles t = soup(200, random, 5, 3);
    for (NmAccelPrimitive &x : t) x.opaque = false, x.table_offset = 1;
    const Things world = things(t);
    const Input in = rays(world, 256, 8, random, true);
    const auto ask = [&](uint32_t function, uint32_t count, const std::function<void(Kernel &)> &change = {}, uint32_t payload_bytes = 8) {
        Kernel k;
        k.structures = {kStructure}, k.tables = {kTable};
        k.memory[kStructure] = build(t);
        std::vector<uint32_t> table(count, kNone);
        if (count > 1) table[1] = function;
        k.memory[kTable] = make_table(table);
        k.functions = make_functions(false);
        if (change) change(k);
        return run(k, in, {I32.of(4), I32.of(4), I32.of(4)}, [=](Kernel &k, const Values &v) {
            const uint32_t payload = new_payload(k);
            return with_payload(k, intersect(k, take_apart(k, v), k.structure(0), k.table(0), false, {payload, payload_bytes}), payload, false);
        });
    };
    const std::vector<Bytes> never = ask(kNever, 2), first = ask(kFirst, 2);
    uint32_t several = 0;
    for (size_t i = 0; i < in.rays.size(); ++i) {
        uint32_t met = 0;
        bool named = false;
        const Answer a = answers(first)[i];
        for (const Thing &x : world) {
            const Meets m = meets(x, in.rays[i], in.params[i]);
            if (m.t < 0) continue;
            ++met;
            named |= x.primitive == a.primitive && x.geometry == a.geometry && std::fabs(m.t - a.distance) < 1e-3 * (1 + m.t);
        }
        uint32_t payload[4], payload_of_first[4];
        std::memcpy(payload, &never[2][16 * i], 16), std::memcpy(payload_of_first, &first[2][16 * i], 16);
        check(answers(never)[i].type == 0 && payload[2] == met, "a function that never accepts is called for each of the " + std::to_string(met) + " triangles, not " + std::to_string(payload[2]) + ", ray " + std::to_string(i));
        check(met ? a.type == 1 && named && payload_of_first[2] == 1 : a.type == 0 && payload_of_first[2] == 0, "a function that ends the search is called once, ray " + std::to_string(i));
        several += met > 1;
    }
    check(several > 20, "enough rays that meet several triangles");
    // No table, one without places, one without functions, functions that do not fit: every triangle counts
    const auto all_count = [&](const std::string &how, const std::vector<Bytes> &out) {
        const std::vector<Answer> a = answers(out);
        for (size_t i = 0; i < a.size(); ++i) judge(how, i, world, in.rays[i], in.params[i], a[i], all);
    };
    all_count("nothing bound as table", ask(kNever, 2, [](Kernel &k) {
        std::vector<uint64_t> addresses(32);
        for (uint32_t i = 0; i < 31; ++i) addresses[i] = i == kTable ? 0 : address_of(i);
        k.memory[31] = to_bytes(addresses);
    }));
    all_count("a table without places", ask(kNever, 0));
    all_count("a table of one place", ask(kNever, 1));
    all_count("no function at this place", ask(kNone, 2));
    all_count("a function for boxes", ask(kBall, 2));
    all_count("a pipeline without functions", ask(kNever, 2, [](Kernel &k) { k.functions.clear(); }));
    all_count("a function that wants a larger payload than there is", ask(kNever, 2, {}, 4));
    all_count("functions for instances", ask(kNever, 2, [](Kernel &k) { k.functions = make_functions(true); }));
    // A box in front of a wall, whose function accepts it and ends the search. With a distance in front of the ray that hit is none,
    // and the wall behind it is still to be found.
    for (const auto &[function, type, distance] : {std::tuple{kAt, 2u, 0.75f}, std::tuple{kOutside, 1u, 2.f}}) {
        Kernel k;
        k.structures = {kStructure}, k.tables = {kTable};
        k.memory[kStructure] = build({{{{-1, -1, 0.5f}, {1, 1, 1}}, 12, 34, false, true}, {{{-1, -1, 2}, {1, -1, 2}, {0, 2, 2}}, 6, 4, true}});
        k.memory[kTable] = make_table({function});
        k.functions = make_functions(false);
        const Answer a = answers(run(k, ahead(), {I32.of(4), I32.of(4)}, [](Kernel &k, const Values &v) { return intersect(k, take_apart(k, v), k.structure(0), k.table(0), false, {new_payload(k), 8}); }))[0];
        check(a.type == type && a.distance == distance && a.primitive == (type == 2 ? 12 : 6), "function " + std::to_string(function) + " ends the search with a box: type " + std::to_string(a.type) + ", distance " + std::to_string(a.distance));
    }
    done("functions one by one, and without them", before);
}

// Which structure and which table a ray uses, or none, is known when the shader runs. A wrong one gives another answer.
static void test_chosen_when_it_runs() {
    const int before = g_failed;
    Triangles walls = two_walls();
    walls[1].geometry = 5; // The sum of the numbers is even for the near wall, 5 + 3, and odd for the far one, 6 + 5
    const Triangles far{{{{-1, -1, 3}, {0, 2, 3}, {1, -1, 3}}, 9, 2, false}};
    static constexpr uint32_t kSecondStructure = 26, kSecondTable = 25;
    enum Way { kMemory, kUsedMemory, kSelect, kPhi }; // kUsedMemory: the place held the address of another one before, that of a buffer
    for (const Way way : {kMemory, kUsedMemory, kSelect, kPhi}) {
        Kernel k;
        k.structures = {kStructure, kSecondStructure}, k.tables = {kTable, kSecondTable};
        k.memory[kStructure] = build(walls), k.memory[kSecondStructure] = build(far, kSecondStructure);
        k.memory[kTable] = make_table({kNever}), k.memory[kSecondTable] = make_table({kOdd});
        k.functions = make_functions(false);
        const std::vector<Answer> a = answers(run(k, ahead(9), {I32.of(4), I32.of(4)}, [way](Kernel &k, const Values &v) {
            const uint32_t type = k.pointer(I8, 1);
            const bool in_memory = way <= kUsedMemory;
            uint32_t now = 0; // The block
            Values places; // In the first block, as LLVM has them
            for (uint32_t i = 0; in_memory && i < 2; ++i) places.push_back(k.local_pointers(type, 1));
            const auto is = [&](uint32_t number, uint32_t n) { return k.op(InstKind::Cmp, 32, I1, {number, k.constant(I32, n)}); };
            const auto one_of = [&](uint32_t n, uint32_t number, uint32_t none, uint32_t first, uint32_t second) {
                if (way == kSelect) return k.choose(is(number, 0), none, k.choose(is(number, 1), first, second, type), type);
                const uint32_t place = in_memory ? places[n] : 0;
                if (way == kUsedMemory) k.store(place, k.buffer(4 + n), 8);
                if (in_memory) k.store(place, none, 8);
                const uint32_t some = k.block(), one = k.block(), two = k.block(), end = k.block(), start = now;
                k.branch(is(number, 0), end, some);
                k.at(some), k.branch(is(number, 1), one, two);
                for (const auto &[block, what] : {std::pair{one, first}, std::pair{two, second}}) {
                    k.at(block);
                    if (in_memory) k.store(place, what, 8);
                    k.branch(end);
                }
                k.at(now = end);
                return in_memory ? k.load_pointer(type, place) : k.phi(type, {{none, start}, {first, one}, {second, two}});
            };
            const uint32_t three = k.constant(I32, 3), none = k.null(type), no_table = k.call_ids("air.get_null_intersection_function_table", type, {}, {});
            const uint32_t structure = one_of(0, k.bin(5, I32, k.thread(), three), none, k.structure(0), k.structure(1));
            const uint32_t table = one_of(1, k.bin(3, I32, k.thread(), three), no_table, k.table(0), k.table(1));
            return intersect(k, take_apart(k, v), structure, table, false, {new_payload(k), 8});
        }, {build(walls, 4), make_table({kNever})}));
        // By table: none, never, an odd sum. By structure: none, the walls at 1 and 2, the one at 3. 0: nothing is hit.
        static constexpr float distance[3][3] = {{0, 1, 3}, {0, 0, 0}, {0, 2, 3}};
        static constexpr uint32_t primitive[3][3] = {{0, 5, 9}, {0, 0, 0}, {0, 6, 9}};
        for (uint32_t i = 0; i < 9; ++i) {
            const float d = distance[i / 3][i % 3];
            check(a[i].type == (d != 0) && a[i].distance == d && a[i].primitive == primitive[i / 3][i % 3],
                  "way " + std::to_string(way) + ", table " + std::to_string(i / 3) + ", structure " + std::to_string(i % 3) + ": primitive " + std::to_string(a[i].primitive) + " at " + std::to_string(a[i].distance));
        }
    }
    done("structures and tables that are chosen when the shader runs", before);
}

// Functions of the shader that look into a table and change it
static void test_table_functions() {
    const int before = g_failed;
    Kernel k;
    k.structures = {kStructure}, k.tables = {kTable};
    k.memory[kStructure] = build(two_walls());
    k.memory[kTable] = make_table({1, 2, 3});
    k.memory[kLimits] = to_bytes(std::vector<uint32_t>{11, 12, 13, 14});
    k.memory[kCorners] = to_bytes(std::vector<uint32_t>{21, 22, 23, 24});
    const std::vector<Bytes> out = run(k, ahead(), {I32.of(4)}, [](Kernel &k, const Values &) {
        const uint32_t p = k.pointer(I8, 1), i = k.type(I32), t = k.table(0);
        const uint32_t size = k.call_ids("air.get_size_intersection_function_table", i, {t}, {p});
        const auto buffer = [&](uint32_t n) { return k.call_ids("air.get_buffer_intersection_function_table.p1i8", p, {t, k.constant(I32, n)}, {p, i}); };
        const uint32_t before = k.load(I32, k.gep(I32, buffer(5), k.constant(I32, 4), 1), 4);
        k.call_ids("air.set_buffer_intersection_function_table.p1i8", k.void_type(), {t, buffer(30), k.constant(I32, 5)}, {p, p, i});
        const uint32_t after = k.load(I32, k.gep(I32, buffer(5), k.constant(I32, 4), 1), 4);
        const uint32_t null = k.call_ids("air.is_null_intersection_function_table", k.type(I1), {t}, {p});
        return Values{k.op(InstKind::InsertElement, 0, I32.of(4), {k.op(InstKind::InsertElement, 0, I32.of(4), {pair(k, size, before), after, k.constant(I32, 2)}), k.cast(1, I32, null), k.constant(I32, 3)})};
    });
    const std::vector<uint32_t> got = from_bytes<uint32_t>(out[0]);
    check(got[0] == 3 && got[1] == 12 && got[2] == 22 && got[3] == 0, "size and buffers of a table: " + std::to_string(got[0]) + ", " + std::to_string(got[1]) + ", " + std::to_string(got[2]));
    NmAccelTable t;
    std::memcpy(&t, k.memory_after[kTable].data(), sizeof t);
    check(t.count == 3 && t.buffers[5] == address_of(kCorners) && t.buffers[4] == 0 && t.buffers[6] == 0, "what the shader wrote into the table");
    done("functions that look into a table", before);
}

// What an intersection_query says about itself, and about what there cannot be here
static void test_other_functions() {
    for (const bool instanced : {false, true}) {
    const int before = g_failed;
    Kernel k;
    k.structures = {kStructure};
    k.memory[kStructure] = build(two_walls());
    if (instanced) {
        Scene s;
        s.of = {two_walls()}, s.places = {{{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}, 0, 0xff, 0, 0}};
        put(k, s);
    }
    Input in = ahead(2);
    in.params[1].winding = 1, in.params[1].triangle_cull = 2, in.params[1].geometry_cull = 1, in.params[1].opacity_cull = 2, in.params[1].forced_opacity = 1, in.params[1].accept_any = 1;
    const std::vector<Bytes> out = run(k, in, {I32.of(4), I32.of(4), I32.of(4), I32.of(4)}, [instanced](Kernel &k, const Values &v) {
        Query q(k, instanced ? ".instancing.triangle_data" : ".triangle_data");
        const Lanes lanes = take_apart(k, v);
        q.assume_identity = lanes.accept_any;
        q.reset(lanes, k.structure(0));
        const uint32_t p = q.type();
        Values fields(9, k.type(I32)), values;
        fields.resize(instanced ? 11 : 10, k.type(I1)); // With instances assume_identity_transforms, and accept_any_intersection
        const uint32_t params = k.call_ids(q.name("get_intersection_params"), k.structure_type(fields), {q.handle}, {p});
        for (uint32_t i = 0; i < 9; ++i) values.push_back(k.extract(params, i, I32));
        for (uint32_t i : {9u, instanced ? 10u : 9u}) values.push_back(k.cast(1, I32, k.extract(params, i, I1)));
        q.tell("commit_curve_intersection");
        const uint32_t nothing = k.cast(9, I64, k.call_ids(q.name("get_committed_primitive_data"), k.pointer(I8, 1), {q.handle}, {p}));
        values.push_back(k.cast(0, I32, nothing));
        const uint32_t none = k.bin(0, F32, q.get("get_candidate_curve_distance", F32), k.bin(0, F32, q.get("get_candidate_curve_parameter", F32), q.get("get_committed_curve_parameter", F32)));
        values.push_back(k.cast(11, I32, none));
        const uint32_t id = k.call_ids("air.get_resource_id_primitive_acceleration_structure", k.type(I64), {k.structure(0)}, {k.pointer(I8, 1)});
        values.push_back(k.cast(0, I32, id)), values.push_back(k.cast(0, I32, k.bin(8, I64, id, k.constant(I64, 32)))), values.push_back(q.get("get_committed_intersection_type", I32));
        Values rows;
        for (uint32_t r = 0; r < 4; ++r) {
            rows.push_back(k.constant(I32.of(4), 0));
            for (uint32_t c = 0; c < 4; ++c) rows[r] = k.op(InstKind::InsertElement, 0, I32.of(4), {rows[r], values[4 * r + c], k.constant(I32, c)});
        }
        return rows;
    });
    const uint64_t id = address_of(kStructure);
    for (size_t i = 0; i < 2; ++i) {
        const Params &p = in.params[i];
        const std::vector<uint32_t> want{p.winding, p.triangle_cull, p.geometry_cull, p.opacity_cull, p.forced_opacity, 3, ~0u, ~0u, 0, p.accept_any, p.accept_any, 0, 0, static_cast<uint32_t>(id), static_cast<uint32_t>(id >> 32), 0};
        for (size_t n = 0; n < 16; ++n) {
            uint32_t got;
            std::memcpy(&got, &out[n / 4][16 * i + 4 * (n % 4)], 4);
            check(got == want[n], "parameters and handles, value " + std::to_string(n) + ": " + std::to_string(got) + ", not " + std::to_string(want[n]));
        }
    }
    done(std::string("parameters of a query, handles, curves and data that there are none of") + (instanced ? ", instances" : ""), before);
    }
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
    refused(k, [&](Kernel &k, const Values &) { return Query(k, ".triangle_data.user_data"), nothing(k); }, "only instancing with one level");
    refused(k, [&](Kernel &k, const Values &) { return Query(k, ".instancing.triangle_data.max_levels"), nothing(k); }, "only instancing with one level");
    refused(k, [&](Kernel &k, const Values &) { return Query(k, ".primitive_motion"), nothing(k); }, "only instancing with one level");
    refused(k, [&](Kernel &k, const Values &) {
        Query q(k);
        q.tags = ".instancing";
        q.tell("abort");
        return nothing(k);
    }, "an object of another type");
    refused(k, [&](Kernel &k, const Values &) { return k.call_ids("air.get_data_pointer_instance_acceleration_structure", k.pointer(I8, 1), {k.structure(0)}, {k.pointer(I8, 1)}), nothing(k); }, "not supported");
    refused(k, [&](Kernel &k, const Values &) { return Query(k).get("get_committed_curve_direction", I32), nothing(k); }, "not supported");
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
        test_other_functions();
        test_table_functions();
        test_chosen_when_it_runs();
        test_single_functions(random);
        test_functions(random);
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

// SPDX-License-Identifier: MIT
// Rays on the real GPU: builds acceleration structures of triangles, bounding boxes and instances, sends rays through them in
// kernels, fragment and vertex functions that Metal's own compiler makes from source, and compares every hit with a computation on
// the CPU that uses other formulas. A program of its own, to be run on the tablet as the user of the desktop with
// NATIVE_METAL_RAYTRACING=1; without it the device has to say that there is no ray tracing.
//
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal -framework IOKit nmv2_ray_query_test.mm -o nmv2_ray_query_test
//
// NM_TEST_DRIVER=<executable in a driver bundle> tests that driver, which need not be installed, instead of the system's.
//
// It goes from one ray to many and ends at the first command buffer that fails, so that a GPU which does not know the instruction
// gets few chances to hang. Prints PASS or FAIL for each step; the exit status is 0 if all passed, 2 without ray tracing. The rays
// per second at the end are only for reading.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static NSString *const kSource = @R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Ray { packed_float3 origin; float t_min; packed_float3 direction; float t_max; };
// type and 256 if the front, distance, primitive, geometry; coordinates in the triangle, instance, its number from the program; the
// place that is hit as the instance sees it, how many candidates and 1 << 30 if the two matrices do not fit together
struct Hit { uint4 a, b, c; };
struct Params { uint cull, opacity, winding, any, mask, width, count; };
#if INSTANCED
typedef instance_acceleration_structure Scene;
#if EXTENDED
#define TAGS instancing, extended_limits
#else
#define TAGS instancing
#endif
#else
typedef primitive_acceleration_structure Scene;
#endif
#if ARGUMENT
struct Arguments { uint something; Scene scene; };
#define SCENE constant Arguments &arguments [[buffer(3)]]
#define GET_SCENE arguments.scene
#else
#define SCENE Scene scene [[buffer(3)]]
#define GET_SCENE scene
#endif

static uint check(float4x3 to_object, float4x3 to_world, float3 at, thread float3 &object) {
    object = to_object * float4(at, 1);
    return distance(to_world * float4(object, 1), at) < 2e-2 ? 0 : 1u << 30;
}

static Hit send(device const Ray &from, constant Params &p, Scene scene, device const float4 *spheres, device const uint *starts) {
    const ray r(float3(from.origin), float3(from.direction), from.t_min, from.t_max);
    Hit h = {uint4(0), uint4(0), uint4(0)};
#if WAY == 0
#if INSTANCED
    intersector<triangle_data, world_space_data, TAGS> with;
#else
    intersector<triangle_data> with;
#endif
    with.set_triangle_cull_mode(static_cast<triangle_cull_mode>(p.cull));
    with.force_opacity(static_cast<forced_opacity>(p.opacity));
    with.set_triangle_front_facing_winding(static_cast<winding>(p.winding));
    with.accept_any_intersection(p.any != 0);
#if INSTANCED
    const auto hit = with.intersect(r, scene, p.mask);
#else
    const auto hit = with.intersect(r, scene);
#endif
    if (hit.type == intersection_type::none) return h;
    h.a = uint4(uint(hit.type) | (hit.triangle_front_facing ? 256 : 0), as_type<uint>(hit.distance), hit.primitive_id, hit.geometry_id);
    h.b.xy = as_type<uint2>(hit.triangle_barycentric_coord);
    float3 object = r.origin + hit.distance * r.direction;
#if INSTANCED
    h.b.zw = uint2(hit.instance_id, hit.user_instance_id);
    h.c.w = check(hit.world_to_object_transform, hit.object_to_world_transform, object, object);
#endif
    h.c.xyz = as_type<uint3>(object);
#else
    intersection_params with;
    with.set_triangle_cull_mode(static_cast<triangle_cull_mode>(p.cull));
    with.force_opacity(static_cast<forced_opacity>(p.opacity));
    with.set_triangle_front_facing_winding(static_cast<winding>(p.winding));
    with.accept_any_intersection(p.any != 0);
#if INSTANCED
    intersection_query<triangle_data, TAGS> q(r, scene, p.mask, with);
#else
    intersection_query<triangle_data> q(r, scene, with);
#endif
    while (q.next()) {
        ++h.c.w;
        const uint primitive = q.get_candidate_primitive_id(), geometry = q.get_candidate_geometry_id();
#if INSTANCED
        const uint instance = q.get_candidate_instance_id();
#else
        const uint instance = 0;
#endif
        if (q.get_candidate_intersection_type() == intersection_type::triangle) {
            // Of the triangles that are not opaque, those with an odd sum of numbers count.
            if ((primitive + geometry + instance) % 2 == 1) q.commit_triangle_intersection();
            continue;
        }
        const float4 sphere = spheres[starts[8 * instance + geometry] + primitive];
        const float3 to = q.get_candidate_ray_origin() - sphere.xyz, d = q.get_candidate_ray_direction();
        const float a = dot(d, d), b = dot(to, d), rest = b * b - a * (dot(to, to) - sphere.w * sphere.w);
        if (rest < 0) continue;
        float t = (-b - sqrt(rest)) / a;
        if (t < r.min_distance) t = (-b + sqrt(rest)) / a;
        const float far = q.get_committed_intersection_type() == intersection_type::none ? r.max_distance : q.get_committed_distance();
        if (t >= r.min_distance && t <= far) q.commit_bounding_box_intersection(t);
    }
    const auto type = q.get_committed_intersection_type();
    if (type == intersection_type::none) return h;
    h.a = uint4(uint(type), as_type<uint>(q.get_committed_distance()), q.get_committed_primitive_id(), q.get_committed_geometry_id());
    if (type == intersection_type::triangle) {
        h.a.x |= q.is_committed_triangle_front_facing() ? 256 : 0;
        h.b.xy = as_type<uint2>(q.get_committed_triangle_barycentric_coord());
    }
    float3 object = r.origin + q.get_committed_distance() * r.direction;
#if INSTANCED
    h.b.zw = uint2(q.get_committed_instance_id(), q.get_committed_user_instance_id());
    h.c.w |= check(q.get_committed_world_to_object_transform(), q.get_committed_object_to_world_transform(), object, object);
#endif
    h.c.xyz = as_type<uint3>(object);
#endif
    return h;
}

kernel void trace(device const Ray *rays [[buffer(0)]], device Hit *hits [[buffer(1)]], constant Params &p [[buffer(2)]], SCENE,
                  device const float4 *spheres [[buffer(4)]], device const uint *starts [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    hits[i] = send(rays[i], p, GET_SCENE, spheres, starts);
}

struct Pixel { uint4 a [[color(0)]]; uint4 b [[color(1)]]; uint4 c [[color(2)]]; };
struct All { float4 at [[position]]; };
vertex All everything(uint v [[vertex_id]]) { return {float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1)}; }
fragment Pixel pixel(All in [[stage_in]], device const Ray *rays [[buffer(0)]], constant Params &p [[buffer(2)]], SCENE,
                     device const float4 *spheres [[buffer(4)]], device const uint *starts [[buffer(5)]]) {
    const uint i = uint(in.at.y) * p.width + uint(in.at.x);
    if (i >= p.count) return {uint4(0), uint4(0), uint4(0)};
    const Hit h = send(rays[i], p, GET_SCENE, spheres, starts);
    return {h.a, h.b, h.c};
}

struct Dot { float4 at [[position]]; float size [[point_size]]; uint4 a [[flat]]; uint4 b [[flat]]; uint4 c [[flat]]; };
vertex Dot dot_of(device const Ray *rays [[buffer(0)]], constant Params &p [[buffer(2)]], SCENE, device const float4 *spheres [[buffer(4)]],
                  device const uint *starts [[buffer(5)]], uint i [[vertex_id]]) {
    const Hit h = send(rays[i], p, GET_SCENE, spheres, starts);
    const float2 at = (float2(i % p.width, i / p.width) + 0.5) * 2 / p.width - 1;
    return {float4(at.x, -at.y, 0, 1), 1, h.a, h.b, h.c};
}
fragment Pixel dot_pixel(Dot in [[stage_in]]) { return {in.a, in.b, in.c}; }

// Moves the vertices, for a structure that is built from what the GPU has just written.
kernel void push(device const packed_float3 *from [[buffer(0)]], device packed_float3 *to [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    to[i] = float3(from[i]) + float3(0, 0, 100);
}

kernel void speed(device const Ray *rays [[buffer(0)]], device uint *out [[buffer(1)]], SCENE, uint2 at [[thread_position_in_grid]]) {
    const uint i = at.y * 1024 + at.x;
#if INSTANCED
    intersector<triangle_data, TAGS> with;
#else
    intersector<triangle_data> with;
#endif
    with.assume_geometry_type(geometry_type::triangle);
    with.force_opacity(forced_opacity::opaque);
    const auto hit = with.intersect(ray(float3(rays[i].origin), float3(rays[i].direction), rays[i].t_min, rays[i].t_max), GET_SCENE);
    out[i] = hit.type == intersection_type::none ? 0 : hit.primitive_id + 1;
}
)";

struct Ray { float origin[3], t_min, direction[3], t_max; };
struct Hit { uint32_t type; float distance; uint32_t primitive, geometry; float coord[2]; uint32_t instance, user; float object[3]; uint32_t candidates; };
struct Params { uint32_t cull, opacity, winding, any, mask, width = 0, count = 0; };
static_assert(sizeof(Ray) == 32 && sizeof(Hit) == 48);
struct Vec { double x, y, z; };
static Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec operator*(Vec a, double b) { return {a.x * b, a.y * b, a.z * b}; }
static double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static double length(Vec a) { return std::sqrt(dot(a, a)); }
static Vec vec(const float *v) { return {v[0], v[1], v[2]}; }

struct Triangle { float v[3][3]; };
struct Sphere { float at[3], radius; };
struct Geometry { std::vector<Triangle> triangles; std::vector<Sphere> spheres; bool opaque; };  // one of the two is empty
using Part = std::vector<Geometry>;
struct Matrix {  // four columns, as Metal has them
    float c[4][3];
    Vec operator()(Vec p) const { return vec(c[0]) * p.x + vec(c[1]) * p.y + vec(c[2]) * p.z + vec(c[3]); }
};
struct Instance { Matrix to_world; uint32_t options, mask, user; int part; };  // part -1: none
struct World { std::vector<Part> parts; std::vector<Instance> instances; bool wide = false; };  // without instances: the first part as it is

@protocol NMDriverDevice <MTLDevice>
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLComputePipelineState> gPush;
static int gPassed = 0, gFailed = 0;

[[noreturn]] static void stop(const char *what, NSError *e) {
    printf("FAIL %s: %s\nstopped here, after %d PASS and %d FAIL\n", what, e ? e.description.UTF8String : "nil", gPassed, gFailed);
    exit(1);
}
static void result(bool ok, const char *text) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", text);
    fflush(stdout);
    ++(ok ? gPassed : gFailed);
}
static id<MTLDevice> device() {
    const char *driver = getenv("NM_TEST_DRIVER");
    if (!driver || !*driver) return MTLCreateSystemDefaultDevice();
    setenv("NATIVE_ADRENO_METAL_FORCE_PUBLISH", "1", 1);  // else a driver in another place than the installed one makes no device
    if (!dlopen(driver, RTLD_NOW | RTLD_LOCAL)) {
        printf("FAIL %s\n", dlerror());
        return nil;
    }
    io_iterator_t found = 0;
    IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &found);
    const io_service_t port = found ? IOIteratorNext(found) : 0;
    return port ? (id<MTLDevice>)[(id<NMDriverDevice>)[NSClassFromString(@"NMAdrenoMetalDevice") alloc] initWithAcceleratorPort:port] : nil;
}
static void finish(id<MTLCommandBuffer> cb, const char *what) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) stop(what, cb.error);
}
template <class T> static id<MTLBuffer> buffer(const std::vector<T> &v) {
    if (v.empty()) return [gDevice newBufferWithLength:64 options:MTLResourceStorageModeShared];
    return [gDevice newBufferWithBytes:v.data() length:v.size() * sizeof(T) options:MTLResourceStorageModeShared];
}

// ---- What a ray must hit, in doubles and in the space of the world

struct Thing {
    bool sphere = false;
    Vec v[3];                  // a triangle in the world
    Vec at; double radius;     // a sphere in its part
    const Triangle *triangle;  // in its part
    Matrix to_world;
    Vec to_part[3];            // the rows of the inverse of the matrix without its last column
    bool mirrored = false, opaque = false;
    uint32_t primitive = 0, geometry = 0, instance = 0, user = 0, options = 0, mask = ~0u;
    Vec in_part(Vec p, bool place) const {
        if (place) p = p - vec(to_world.c[3]);
        return {dot(to_part[0], p), dot(to_part[1], p), dot(to_part[2], p)};
    }
};
struct Meeting { const Thing *with; double t, slack; bool clockwise; };  // slack: how far off floats may put it

static std::vector<Thing> things(const World &w) {
    std::vector<Thing> all;
    std::vector<Instance> instances = w.instances;
    const bool plain = instances.empty();
    if (plain) instances.push_back({{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}, 0, ~0u, 0, 0});
    for (uint32_t i = 0; i < instances.size(); ++i) {
        const Instance &n = instances[i];
        if (n.part < 0) continue;
        Thing t;
        t.to_world = n.to_world;
        const Vec x = vec(n.to_world.c[0]), y = vec(n.to_world.c[1]), z = vec(n.to_world.c[2]);
        const double volume = dot(cross(x, y), z);
        t.to_part[0] = cross(y, z) * (1 / volume), t.to_part[1] = cross(z, x) * (1 / volume), t.to_part[2] = cross(x, y) * (1 / volume);
        t.mirrored = volume < 0;
        t.instance = i, t.user = n.user, t.options = n.options, t.mask = plain || w.wide ? n.mask : n.mask & 0xff;
        const Part &part = w.parts[n.part];
        for (uint32_t g = 0; g < part.size(); ++g) {
            t.geometry = g;
            t.opaque = n.options & 4 ? true : n.options & 8 ? false : part[g].opaque;
            t.sphere = false;
            for (uint32_t k = 0; k < part[g].triangles.size(); ++k) {
                t.primitive = k, t.triangle = &part[g].triangles[k];
                for (int c = 0; c < 3; ++c) t.v[c] = n.to_world(vec(t.triangle->v[c]));
                all.push_back(t);
            }
            t.sphere = true;
            for (uint32_t k = 0; k < part[g].spheres.size(); ++k) {
                t.primitive = k, t.at = vec(part[g].spheres[k].at), t.radius = part[g].spheres[k].radius;
                all.push_back(t);
            }
        }
    }
    return all;
}

// A triangle from the signs of three volumes; a sphere from the point of the ray that is nearest to its centre.
static bool meets(const Thing &t, const Ray &r, Meeting *m) {
    const Vec origin = vec(r.origin), d = vec(r.direction);
    *m = {&t, -1, 0, false};
    Vec normal, along = d;
    if (t.sphere) {
        const Vec from = t.in_part(origin, true);
        along = t.in_part(d, false);
        const double nearest = dot(t.at - from, along) / dot(along, along), off = length(from + along * nearest - t.at);
        if (off > t.radius) return false;
        const double half = std::sqrt(t.radius * t.radius - off * off) / length(along);
        m->t = nearest - half < r.t_min ? nearest + half : nearest - half;
        normal = from + along * m->t - t.at;
    } else {
        const Vec p[3] = {t.v[0] - origin, t.v[1] - origin, t.v[2] - origin};
        const double w[3] = {dot(d, cross(p[1], p[2])), dot(d, cross(p[2], p[0])), dot(d, cross(p[0], p[1]))}, sum = w[0] + w[1] + w[2];
        if (sum == 0 || ((w[0] < 0 || w[1] < 0 || w[2] < 0) && (w[0] > 0 || w[1] > 0 || w[2] > 0))) return false;
        m->t = dot(p[0] * w[0] + p[1] * w[1] + p[2] * w[2], d) / sum / dot(d, d);
        // Seen from the origin of the ray, with x to the right, y up and z ahead; the matrix of an instance does not change its sides.
        m->clockwise = (sum < 0) != t.mirrored;
        normal = cross(t.v[1] - t.v[0], t.v[2] - t.v[0]);
    }
    const double steep = std::max(1e-6, std::fabs(dot(normal, along)) / length(normal) / length(along));
    m->slack = 1e-4 * (1 + std::fabs(m->t)) + 3e-5 * (1 + length(origin) + m->t * length(d)) / steep / length(d);
    return true;
}

// ---- Building

struct Built {
    MTLAccelerationStructureDescriptor *descriptor;
    id<MTLAccelerationStructure> structure;
    std::vector<id<MTLBuffer>> data;  // of the geometries, or of the instances
};
enum class Way { kNormal, kPushed };

static id<MTLBuffer> boxes_of(const std::vector<Sphere> &spheres) {
    std::vector<MTLAxisAlignedBoundingBox> boxes;
    for (const Sphere &s : spheres) {
        MTLAxisAlignedBoundingBox b;
        const float r = s.radius * 1.001f;
        b.min = MTLPackedFloat3Make(s.at[0] - r, s.at[1] - r, s.at[2] - r);
        b.max = MTLPackedFloat3Make(s.at[0] + r, s.at[1] + r, s.at[2] + r);
        boxes.push_back(b);
    }
    return buffer(boxes);
}

static void structure_for(Built &b) {
    const MTLAccelerationStructureSizes sizes = [gDevice accelerationStructureSizesWithDescriptor:b.descriptor];
    b.structure = sizes.accelerationStructureSize ? [gDevice newAccelerationStructureWithSize:sizes.accelerationStructureSize] : nil;
    if (!b.structure) stop("acceleration structure", nil);
}
static void encode_build(id<MTLCommandBuffer> cb, Built &b) {
    id<MTLBuffer> scratch = [gDevice newBufferWithLength:[gDevice accelerationStructureSizesWithDescriptor:b.descriptor].buildScratchBufferSize options:MTLResourceStorageModePrivate];
    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
    if (!scratch || !enc) stop("encoder for acceleration structures", nil);
    [enc buildAccelerationStructure:b.structure descriptor:b.descriptor scratchBuffer:scratch scratchBufferOffset:0];
    [enc endEncoding];
}

static Built build_part(id<MTLCommandBuffer> cb, const Part &part, Way way = Way::kNormal) {
    Built b;
    MTLPrimitiveAccelerationStructureDescriptor *all = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    all.usage = MTLAccelerationStructureUsageRefit;
    NSMutableArray *geometries = [NSMutableArray array];
    for (const Geometry &g : part) {
        if (!g.spheres.empty()) {
            MTLAccelerationStructureBoundingBoxGeometryDescriptor *d = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
            b.data.push_back(d.boundingBoxBuffer = boxes_of(g.spheres));
            d.boundingBoxCount = g.spheres.size();
            d.opaque = g.opaque;
            [geometries addObject:d];
            continue;
        }
        MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        id<MTLBuffer> vertices = buffer(g.triangles);
        if (way == Way::kPushed) {
            id<MTLBuffer> moved = [gDevice newBufferWithLength:vertices.length options:MTLResourceStorageModePrivate];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:gPush];
            [enc setBuffer:vertices offset:0 atIndex:0];
            [enc setBuffer:moved offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(3 * g.triangles.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            vertices = moved;
        }
        d.vertexBuffer = vertices;
        d.vertexStride = 12;
        d.triangleCount = g.triangles.size();
        d.opaque = g.opaque;
        b.data.push_back(vertices);
        [geometries addObject:d];
    }
    all.geometryDescriptors = geometries;
    b.descriptor = all;
    structure_for(b);
    encode_build(cb, b);
    return b;
}
static void put_part(Built &b, const Part &part) {  // the same primitives in other places, for a refit
    for (size_t g = 0; g < part.size(); ++g) {
        if (part[g].spheres.empty()) memcpy(b.data[g].contents, part[g].triangles.data(), part[g].triangles.size() * sizeof(Triangle));
        else memcpy(b.data[g].contents, boxes_of(part[g].spheres).contents, b.data[g].length);
    }
}

static void put_instances(id<MTLBuffer> to, const World &w, const std::vector<Built> &parts, bool byHandle) {
    for (size_t i = 0; i < w.instances.size(); ++i) {
        const Instance &n = w.instances[i];
        MTLPackedFloat4x3 matrix;
        for (int c = 0; c < 4; ++c) matrix.columns[c] = MTLPackedFloat3Make(n.to_world.c[c][0], n.to_world.c[c][1], n.to_world.c[c][2]);
        if (byHandle) {
            MTLIndirectAccelerationStructureInstanceDescriptor d{};
            d.transformationMatrix = matrix, d.options = n.options, d.mask = n.mask, d.userID = n.user;
            if (n.part >= 0) d.accelerationStructureID = parts[n.part].structure.gpuResourceID;
            ((MTLIndirectAccelerationStructureInstanceDescriptor *)to.contents)[i] = d;
        } else {
            MTLAccelerationStructureUserIDInstanceDescriptor d{};
            d.transformationMatrix = matrix, d.options = n.options, d.mask = n.mask, d.userID = n.user;
            d.accelerationStructureIndex = n.part < 0 ? ~0u : n.part;
            ((MTLAccelerationStructureUserIDInstanceDescriptor *)to.contents)[i] = d;
        }
    }
}
// `indirect`: with handles instead of numbers of structures, and with the number of instances in a buffer
static Built build_instances(id<MTLCommandBuffer> cb, const World &w, const std::vector<Built> &parts, bool indirect = false) {
    Built b;
    const NSUInteger room = w.instances.size() + 3;
    id<MTLBuffer> data = [gDevice newBufferWithLength:room * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) options:MTLResourceStorageModeShared];
    memset(data.contents, 0xff, data.length);  // The three behind the last one must not be read
    put_instances(data, w, parts, indirect);
    b.data.push_back(data);
    const MTLAccelerationStructureUsage usage = MTLAccelerationStructureUsageRefit | (w.wide ? MTLAccelerationStructureUsageExtendedLimits : 0);
    if (indirect) {
        MTLIndirectInstanceAccelerationStructureDescriptor *d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
        d.instanceDescriptorBuffer = data;
        d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
        d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
        d.maxInstanceCount = room;
        d.instanceCountBuffer = buffer(std::vector<uint32_t>{(uint32_t)w.instances.size()});
        d.usage = usage;
        b.descriptor = d;
    } else {
        MTLInstanceAccelerationStructureDescriptor *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
        NSMutableArray *all = [NSMutableArray array];
        for (const Built &part : parts) [all addObject:part.structure];
        d.instancedAccelerationStructures = all;
        d.instanceDescriptorBuffer = data;
        d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
        d.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
        d.instanceCount = w.instances.size();
        d.usage = usage;
        b.descriptor = d;
    }
    structure_for(b);
    encode_build(cb, b);
    return b;
}

// ---- Functions, compiled when they are first needed

enum Stage { kKernel, kFragment, kVertex };
static const char *const kStages[] = {"kernel", "fragment function", "vertex function"};
struct Kind {
    int query;  // else intersector
    bool instanced = false, argument = false, extended = false;
    Stage stage = kKernel;
    int key() const { return query | instanced << 1 | argument << 2 | extended << 3 | int(stage) << 4; }
};
static id<MTLLibrary> library(const Kind &k) {
    static std::map<int, id<MTLLibrary>> made;
    Kind of = k;
    of.stage = kKernel;
    if (const auto it = made.find(of.key()); it != made.end()) return it->second;
    NSError *e = nil;
    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
    options.preprocessorMacros = @{@"WAY": @(k.query), @"INSTANCED": @(int(k.instanced)), @"ARGUMENT": @(int(k.argument)), @"EXTENDED": @(int(k.extended))};
    id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:options error:&e];
    if (!library) result(false, [NSString stringWithFormat:@"source, variant %d: %@", of.key(), e].UTF8String);
    return made[of.key()] = library;
}
static id<MTLComputePipelineState> kernel(const Kind &k, NSString *name) {
    static std::map<std::string, id<MTLComputePipelineState>> made;
    const std::string key = std::string(name.UTF8String) + std::to_string(k.key());
    if (const auto it = made.find(key); it != made.end()) return it->second;
    NSError *e = nil;
    id<MTLFunction> f = [library(k) newFunctionWithName:name];
    id<MTLComputePipelineState> p = f ? [gDevice newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) result(false, [NSString stringWithFormat:@"pipeline %@, variant %d: %@", name, k.key(), e].UTF8String);
    return made[key] = p;
}
static id<MTLRenderPipelineState> renderer(const Kind &k) {
    static std::map<int, id<MTLRenderPipelineState>> made;
    if (const auto it = made.find(k.key()); it != made.end()) return it->second;
    NSError *e = nil;
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = [library(k) newFunctionWithName:k.stage == kVertex ? @"dot_of" : @"everything"];
    d.fragmentFunction = [library(k) newFunctionWithName:k.stage == kVertex ? @"dot_pixel" : @"pixel"];
    d.inputPrimitiveTopology = k.stage == kVertex ? MTLPrimitiveTopologyClassPoint : MTLPrimitiveTopologyClassTriangle;
    for (int i = 0; i < 3; ++i) d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA32Uint;
    id<MTLRenderPipelineState> p = d.vertexFunction && d.fragmentFunction ? [gDevice newRenderPipelineStateWithDescriptor:d error:&e] : nil;
    if (!p) result(false, [NSString stringWithFormat:@"render pipeline, variant %d: %@", k.key(), e].UTF8String);
    return made[k.key()] = p;
}

// ---- Sending rays and looking at what they hit

struct Rays {
    std::vector<Ray> all;
    std::vector<std::vector<Meeting>> meetings;  // of each
    std::vector<Thing> with;
    double reach = 0;
    id<MTLBuffer> buffer, spheres, starts;
};

static Rays rays_for(const World &w, uint32_t count, std::mt19937 &random) {
    std::uniform_real_distribution<float> u(-1, 1);
    Rays r;
    r.with = things(w);
    std::vector<Sphere> spheres;
    std::vector<uint32_t> starts(8 * std::max<size_t>(1, w.instances.size()));
    for (size_t i = 0; i < std::max<size_t>(1, w.instances.size()); ++i) {
        const int part = w.instances.empty() ? 0 : w.instances[i].part;
        for (size_t g = 0; part >= 0 && g < w.parts[part].size(); ++g) {
            starts[8 * i + g] = (uint32_t)spheres.size();
            spheres.insert(spheres.end(), w.parts[part][g].spheres.begin(), w.parts[part][g].spheres.end());
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const Thing &t = r.with[random() % r.with.size()];
        const float a = std::fabs(u(random)), b = std::fabs(u(random)) * (1 - a);
        Vec to = t.v[0] * a + t.v[1] * b + t.v[2] * (1 - a - b);
        if (t.sphere) to = t.to_world(t.at + Vec{u(random), u(random), u(random)} * (0.6 * t.radius));
        const double at[3] = {to.x, to.y, to.z};
        Ray one{};
        for (int c = 0; c < 3; ++c) {
            one.origin[c] = float(at[c]) + u(random) * 12;
            one.direction[c] = float(at[c]) - one.origin[c];
        }
        one.t_min = i % 4 == 0 ? 0.3f : 0.f;
        one.t_max = i % 3 == 0 ? INFINITY : 1.5f + u(random);
        r.all.push_back(one);
        r.meetings.emplace_back();
        Meeting m;
        for (const Thing &x : r.with) if (meets(x, one, &m) && m.t >= one.t_min - m.slack && m.t <= one.t_max + m.slack) r.meetings.back().push_back(m);
    }
    r.buffer = buffer(r.all), r.spheres = buffer(spheres), r.starts = buffer(starts);
    return r;
}

// Encodes it and returns where the hits will be.
static id<MTLBuffer> encode_trace(id<MTLCommandBuffer> cb, const Kind &k, const Built &scene, const std::vector<Built> &parts, const Rays &rays, Params p) {
    const uint32_t count = (uint32_t)rays.all.size();
    p.count = count;
    p.width = 1;
    while (p.width * p.width < count) p.width *= 2;
    id<MTLBuffer> out = [gDevice newBufferWithLength:std::max(count, p.width * p.width) * sizeof(Hit) options:MTLResourceStorageModeShared];
    memset(out.contents, 0xff, out.length);
    id<MTLBuffer> arguments = nil;
    if (k.argument) {
        arguments = [gDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
        const MTLResourceID handle = scene.structure.gpuResourceID;
        memcpy((char *)arguments.contents + 8, &handle, 8);
    }
    if (k.stage == kKernel) {
        id<MTLComputePipelineState> pipeline = kernel(k, @"trace");
        if (!pipeline) return nil;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:rays.buffer offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        if (arguments) [enc setBuffer:arguments offset:0 atIndex:3], [enc useResource:scene.structure usage:MTLResourceUsageRead];
        else [enc setAccelerationStructure:scene.structure atBufferIndex:3];
        [enc setBuffer:rays.spheres offset:0 atIndex:4];
        [enc setBuffer:rays.starts offset:0 atIndex:5];
        for (const Built &part : parts) [enc useResource:part.structure usage:MTLResourceUsageRead];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(count, 64u), 1, 1)];
        [enc endEncoding];
        return out;
    }
    id<MTLRenderPipelineState> pipeline = renderer(k);
    if (!pipeline) return nil;
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint width:p.width height:p.width mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> targets[3];
    for (int i = 0; i < 3; ++i) {
        pass.colorAttachments[i].texture = targets[i] = [gDevice newTextureWithDescriptor:d];
        pass.colorAttachments[i].loadAction = MTLLoadActionClear;
        pass.colorAttachments[i].clearColor = MTLClearColorMake(77, 0, 0, 0);
        pass.colorAttachments[i].storeAction = MTLStoreActionStore;
    }
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    [enc setRenderPipelineState:pipeline];
    if (k.stage == kFragment) {
        [enc setFragmentBuffer:rays.buffer offset:0 atIndex:0];
        [enc setFragmentBytes:&p length:sizeof(p) atIndex:2];
        if (arguments) [enc setFragmentBuffer:arguments offset:0 atIndex:3], [enc useResource:scene.structure usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        else [enc setFragmentAccelerationStructure:scene.structure atBufferIndex:3];
        [enc setFragmentBuffer:rays.spheres offset:0 atIndex:4];
        [enc setFragmentBuffer:rays.starts offset:0 atIndex:5];
        for (const Built &part : parts) [enc useResource:part.structure usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    } else {
        [enc setVertexBuffer:rays.buffer offset:0 atIndex:0];
        [enc setVertexBytes:&p length:sizeof(p) atIndex:2];
        [enc setVertexAccelerationStructure:scene.structure atBufferIndex:3];
        [enc setVertexBuffer:rays.spheres offset:0 atIndex:4];
        [enc setVertexBuffer:rays.starts offset:0 atIndex:5];
        for (const Built &part : parts) [enc useResource:part.structure usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:count];
    }
    [enc endEncoding];
    // The three thirds of each hit one behind the other, put together in `gather`
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (int i = 0; i < 3; ++i)
        [blit copyFromTexture:targets[i] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(p.width, p.width, 1)
                     toBuffer:out destinationOffset:i * 16u * p.width * p.width destinationBytesPerRow:16u * p.width destinationBytesPerImage:16u * p.width * p.width];
    [blit endEncoding];
    return out;
}
static std::vector<Hit> gather(id<MTLBuffer> out, const Kind &k, size_t count) {
    std::vector<Hit> hits(count);
    if (k.stage == kKernel) {
        memcpy(hits.data(), out.contents, count * sizeof(Hit));
        return hits;
    }
    const size_t third = out.length / 3;
    for (size_t i = 0; i < count; ++i)
        for (int part = 0; part < 3; ++part) memcpy((char *)&hits[i] + 16 * part, (const char *)out.contents + part * third + 16 * i, 16);
    return hits;
}

static void compare(const char *name, const Kind &k, const World &w, const Rays &rays, const Params &p, const std::vector<Hit> &hits) {
    const uint32_t count = (uint32_t)hits.size();
    uint32_t wrong = 0, close = 0, triangles = 0, spheres = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const Hit &h = hits[i];
        const uint32_t type = h.type & 255;
        const bool front = h.type & 256;
        // The nearest one that surely counts and the nearest one that may count: they differ where t_min or t_max is
        double nearest = INFINITY, maybe = INFINITY;
        const Meeting *named = nullptr;
        for (const Meeting &m : rays.meetings[i]) {
            const Thing &x = *m.with;
            const bool isFront = m.clockwise == (p.winding == 0 && !(x.options & 2)), opaque = p.opacity ? p.opacity == 1 : x.opaque;
            if (!(x.mask & (w.instances.empty() ? ~0u : p.mask))) continue;
            if (x.sphere ? !k.query : !(x.options & 1) && p.cull && (p.cull == 1) == isFront) continue;
            if (!x.sphere && k.query && !opaque && (x.primitive + x.geometry + x.instance) % 2 == 0) continue;
            if (m.t >= rays.all[i].t_min && m.t <= rays.all[i].t_max) nearest = std::min(nearest, m.t);
            maybe = std::min(maybe, m.t);
            if (type == (x.sphere ? 2 : 1) && h.primitive == x.primitive && h.geometry == x.geometry && (w.instances.empty() || h.instance == x.instance) && (x.sphere || front == isFront)) named = &m;
        }
        bool ok = type ? named != nullptr : nearest == INFINITY && h.type == 0;
        if (named) {
            const Thing &x = *named->with;
            ok = std::fabs(named->t - h.distance) < named->slack && (p.any || h.distance < nearest + named->slack) && !(h.candidates >> 30) && (w.instances.empty() || h.user == x.user);
            const Vec hit = vec(rays.all[i].origin) + vec(rays.all[i].direction) * h.distance, there = x.in_part(hit, true);
            const double room = 1e-2 + named->slack * length(vec(rays.all[i].direction));
            const double shrink = length(x.to_part[0]) + length(x.to_part[1]) + length(x.to_part[2]);  // how much a distance may grow in the part
            ok = ok && length(there - vec(h.object)) < room * shrink;
            if (ok && !x.sphere) {
                const Vec by = vec(x.triangle->v[0]) * (1 - h.coord[0] - h.coord[1]) + vec(x.triangle->v[1]) * h.coord[0] + vec(x.triangle->v[2]) * h.coord[1];
                ok = length(by - there) < room * shrink;
            }
            ++(x.sphere ? spheres : triangles);
        }
        if (ok) continue;
        if (++wrong <= 3)
            printf("  ray %u: GPU type %u front %d distance %g instance %u (%u) geometry %u primitive %u coord %g %g candidates %x; CPU nearest %g or %g, the named one counts %d at %g\n", i, type, front,
                   h.distance, h.instance, h.user, h.geometry, h.primitive, h.coord[0], h.coord[1], h.candidates, nearest, maybe, named != nullptr, named ? named->t : -1.0);
    }
    // A ray through the edge between two triangles may be decided differently by the hardware than by doubles.
    if (wrong && wrong <= count / 1000) close = wrong, wrong = 0;
    char text[400];
    snprintf(text, sizeof(text), "%s, %s in a %s%s, cull %u, opacity %u, winding %u, any %u, mask %x: %u triangles and %u spheres hit by %u rays, %u wrong, %u at an edge", name,
             k.query ? "intersection_query" : "intersector", kStages[k.stage], k.argument ? " with an argument buffer" : "", p.cull, p.opacity, p.winding, p.any, p.mask, triangles, spheres, count, wrong, close);
    result(!wrong, text);
}

static const std::vector<Params> kAll = {{0, 0, 0, 0, 0xff}, {1, 0, 0, 0, 0xff}, {2, 0, 0, 0, 0xff}, {2, 0, 1, 0, 0xff}, {0, 1, 0, 0, 0xff}, {0, 2, 0, 0, 0xff}, {0, 0, 0, 1, 0xff}};
static const std::vector<Params> kFew = {{0, 0, 0, 0, 0xff}, {1, 0, 1, 0, 0xff}};
static const std::vector<Params> kMasks = {{0, 0, 0, 0, 0x0f}, {0, 0, 0, 0, 0xf0}, {0, 0, 0, 0, 0x01}, {0, 0, 0, 0, 0x80}, {0, 0, 0, 0, 0}};

static void trace(const char *name, Kind k, const World &w, const Built &scene, const std::vector<Built> &parts, const Rays &rays, const std::vector<Params> &params) {
    k.instanced = !w.instances.empty();
    for (const Params &p : params) {
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLBuffer> out = encode_trace(cb, k, scene, parts, rays, p);
        if (!out) return;
        finish(cb, name);
        compare(name, k, w, rays, p, gather(out, k, rays.all.size()));
    }
}
static void both(const char *name, const World &w, const Built &scene, const std::vector<Built> &parts, const Rays &rays, const std::vector<Params> &params) {
    for (int query = 0; query < 2; ++query) trace(name, {query}, w, scene, parts, rays, params);
}

// ---- Things to look at

static Part soup(uint32_t geometries, uint32_t triangles, float place, float size, std::mt19937 &random, uint32_t spheres = 0) {
    std::uniform_real_distribution<float> u(-1, 1);
    Part s;
    for (uint32_t g = 0; g < geometries; ++g) {
        s.push_back({std::vector<Triangle>(triangles), {}, g % 2 == 0});
        for (Triangle &t : s.back().triangles) {
            const float at[3] = {u(random) * place, u(random) * place, u(random) * place};
            for (auto &v : t.v) for (int c = 0; c < 3; ++c) v[c] = at[c] + u(random) * size;
        }
    }
    if (spheres) s.insert(s.begin() + s.size() / 2, {{}, std::vector<Sphere>(spheres), false});
    if (spheres) for (Sphere &x : s[(s.size() - 1) / 2].spheres) x = {{u(random) * place, u(random) * place, u(random) * place}, size * (0.6f + 0.4f * u(random))};
    return s;
}
static std::vector<Instance> places(uint32_t count, int parts, float reach, std::mt19937 &random, bool plain = false) {
    std::uniform_real_distribution<float> u(-1, 1);
    std::vector<Instance> all;
    while (all.size() < count) {
        Instance n{};
        for (int c = 0; c < 4; ++c) for (int i = 0; i < 3; ++i) n.to_world.c[c][i] = u(random) * (c == 3 ? reach : 1.5f);
        const Vec x = vec(n.to_world.c[0]), y = vec(n.to_world.c[1]), z = vec(n.to_world.c[2]);
        if (std::fabs(dot(cross(x, y), z)) < 0.25 * length(x) * length(y) * length(z) || std::min({length(x), length(y), length(z)}) < 0.5) continue;  // too flat
        n.options = plain || random() % 3 ? 0 : random() % 4;
        if (!plain && random() % 3 == 0) n.options |= random() % 2 ? 4 : 8;
        n.mask = plain ? 0xff : random() % 255 + 1;
        n.user = (uint32_t)random();
        n.part = !plain && random() % 12 == 0 ? -1 : int(random() % parts);
        all.push_back(n);
    }
    return all;
}

static std::vector<Built> build_parts(id<MTLCommandBuffer> cb, const World &w) {
    std::vector<Built> parts;
    for (const Part &p : w.parts) parts.push_back(build_part(cb, p));
    return parts;
}

static void test_plain(const char *name, const Part &part, uint32_t count, Way way, std::mt19937 &random, const std::vector<Params> &params) {
    World w{{part}, {}};
    if (way == Way::kPushed) for (Geometry &g : w.parts[0]) for (Triangle &t : g.triangles) for (auto &v : t.v) v[2] += 100;
    const Rays rays = rays_for(w, count, random);
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    const Built scene = build_part(cb, part, way);
    finish(cb, "build");
    both(name, w, scene, {}, rays, params);
}
static void test_instances(const char *name, const World &w, uint32_t count, std::mt19937 &random, const std::vector<Params> &params) {
    const Rays rays = rays_for(w, count, random);
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    const std::vector<Built> parts = build_parts(cb, w);
    finish(cb, "build");
    cb = [gQueue commandBuffer];
    const Built scene = build_instances(cb, w, parts);
    finish(cb, "build of instances");
    both(name, w, scene, parts, rays, params);
}

static void encode_refit(id<MTLCommandBuffer> cb, const Built &from, id<MTLAccelerationStructure> to) {
    id<MTLBuffer> scratch = [gDevice newBufferWithLength:std::max<NSUInteger>(16, [gDevice accelerationStructureSizesWithDescriptor:from.descriptor].refitScratchBufferSize) options:MTLResourceStorageModePrivate];
    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
    [enc refitAccelerationStructure:from.structure descriptor:from.descriptor destination:to scratchBuffer:scratch scratchBufferOffset:0];
    [enc endEncoding];
}
static void test_refit(std::mt19937 &random) {
    // The same numbers of everything, but each time in other places
    const auto world = [&] { return World{{soup(2, 60, 3, 1.2f, random, 20), soup(1, 100, 3, 1, random)}, places(25, 2, 9, random)}; };
    World w = world();
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    std::vector<Built> parts = build_parts(cb, w);
    Built scene = build_instances(cb, w, parts);
    finish(cb, "build");
    w = world();
    for (size_t i = 0; i < parts.size(); ++i) put_part(parts[i], w.parts[i]);
    put_instances(scene.data[0], w, parts, false);
    cb = [gQueue commandBuffer];
    for (const Built &b : parts) encode_refit(cb, b, nil);
    encode_refit(cb, scene, scene.structure);
    finish(cb, "refit");
    const Rays rays = rays_for(w, 2048, random);
    both("refitted in place", w, scene, parts, rays, kFew);

    // To another one: the first one stays as it is
    World after = w;
    after.instances = places(25, 2, 9, random);
    put_instances(scene.data[0], after, parts, false);
    Built moved = scene;
    structure_for(moved);
    cb = [gQueue commandBuffer];
    encode_refit(cb, scene, moved.structure);
    finish(cb, "refit to another structure");
    both("refitted to another structure", after, moved, parts, rays_for(after, 2048, random), kFew);
    both("the one it was refitted from", w, scene, parts, rays, kFew);
}

static void compact(Built &b, const char *name) {
    id<MTLBuffer> sizes = [gDevice newBufferWithLength:32 options:MTLResourceStorageModeShared];
    memset(sizes.contents, 0xee, 32);
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
    [enc writeCompactedAccelerationStructureSize:b.structure toBuffer:sizes offset:4];
    [enc writeCompactedAccelerationStructureSize:b.structure toBuffer:sizes offset:16 sizeDataType:MTLDataTypeULong];
    [enc endEncoding];
    finish(cb, "compacted size");
    uint32_t words[8];
    memcpy(words, sizes.contents, 32);
    const NSUInteger before = b.structure.size, after = words[1];
    const bool rest = words[0] == 0xeeeeeeee && words[2] == 0xeeeeeeee && words[3] == 0xeeeeeeee && words[6] == 0xeeeeeeee;
    result(after && after <= before && words[4] == after && words[5] == 0 && rest,
           [NSString stringWithFormat:@"compacted size of %s: %lu of %lu bytes, as ulong %u", name, (unsigned long)after, (unsigned long)before, words[4]].UTF8String);
    if (!after || after > before) return;
    id<MTLAccelerationStructure> smaller = [gDevice newAccelerationStructureWithSize:after];
    cb = [gQueue commandBuffer];
    enc = [cb accelerationStructureCommandEncoder];
    [enc copyAndCompactAccelerationStructure:b.structure toAccelerationStructure:smaller];
    [enc endEncoding];
    finish(cb, "copy and compact");
    b.structure = smaller;  // and the larger one goes
}
static void test_compaction(std::mt19937 &random) {
    const World w{{soup(3, 400, 4, 0.8f, random), soup(1, 50, 3, 1, random, 40)}, places(30, 2, 10, random)};
    const Rays rays = rays_for(w, 2048, random);
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    std::vector<Built> parts = build_parts(cb, w);
    finish(cb, "build");
    for (Built &b : parts) compact(b, "triangles and boxes");
    cb = [gQueue commandBuffer];
    Built scene = build_instances(cb, w, parts);
    finish(cb, "build of instances");
    compact(scene, "instances");
    both("compacted", w, scene, parts, rays, kFew);
}

// Everything in one command buffer and, without waiting, more of it in the next one
static void test_together(std::mt19937 &random) {
    const World w{{soup(2, 200, 3, 0.8f, random)}, places(20, 1, 9, random)};
    const Rays rays = rays_for(w, 2048, random);
    const Kind k{0, true};
    id<MTLCommandBuffer> first = [gQueue commandBuffer], second = [gQueue commandBuffer], third = [gQueue commandBuffer];
    const std::vector<Built> parts = build_parts(first, w);
    const Built scene = build_instances(first, w, parts);
    id<MTLBuffer> one = encode_trace(first, k, scene, parts, rays, kAll[0]);
    [first commit];
    const Built again = build_instances(second, w, parts);
    [second commit];
    id<MTLBuffer> two = encode_trace(third, k, again, parts, rays, kAll[0]);
    if (!one || !two) return;
    finish(third, "in the next command buffer");
    if (first.error || second.error) stop("in one command buffer", first.error ?: second.error);
    compare("built and used in one command buffer", k, w, rays, kAll[0], gather(one, k, rays.all.size()));
    compare("used in the command buffer behind the build", k, w, rays, kAll[0], gather(two, k, rays.all.size()));
}

// ---- Rays per second

static double seconds(id<MTLCommandBuffer> cb, CFAbsoluteTime from, bool *gpu) {
    *gpu = cb.GPUEndTime > cb.GPUStartTime;
    return *gpu ? cb.GPUEndTime - cb.GPUStartTime : CFAbsoluteTimeGetCurrent() - from;
}
static void measure(const char *name, const World &w) {
    @autoreleasepool {
        const Kind k{0, !w.instances.empty()};
        id<MTLComputePipelineState> pipeline = kernel(k, @"speed");
        if (!pipeline) return;
        CFAbsoluteTime from = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        const std::vector<Built> parts = build_parts(cb, w);
        Built scene;
        if (k.instanced) scene = build_instances(cb, w, parts);
        else scene = parts[0];
        finish(cb, "build");
        printf("speed, %s: built in %.1f ms\n", name, (CFAbsoluteTimeGetCurrent() - from) * 1e3);
        from = CFAbsoluteTimeGetCurrent();
        cb = [gQueue commandBuffer];
        encode_refit(cb, scene, nil);
        finish(cb, "refit");
        printf("speed, %s: refitted%s in %.1f ms\n", name, k.instanced ? " (only the instances)" : "", (CFAbsoluteTimeGetCurrent() - from) * 1e3);
        const uint32_t side = 1024;
        std::mt19937 random(5);
        std::uniform_real_distribution<float> u(-1, 1);
        for (int mixed = 0; mixed < 2; ++mixed) {
            std::vector<Ray> rays(side * side);
            for (uint32_t i = 0; i < rays.size(); ++i) {
                Ray &r = rays[i];
                r.t_max = INFINITY;
                if (mixed) {  // from anywhere above the ground to anywhere
                    r.origin[0] = 5 * u(random), r.origin[1] = 1 + 0.5f * u(random), r.origin[2] = 5 * u(random);
                    do for (float &d : r.direction) d = u(random);
                    while (length(vec(r.direction)) > 1 || length(vec(r.direction)) < 0.1);
                } else {  // of a camera that looks down on it
                    r.origin[1] = 4, r.origin[2] = -7;
                    r.direction[0] = (float(i % side) / side - 0.5f) * 1.1f;
                    r.direction[1] = (0.5f - float(i / side) / side) * 1.1f - 0.55f;
                    r.direction[2] = 1;
                }
            }
            id<MTLBuffer> in = buffer(rays), out = [gDevice newBufferWithLength:rays.size() * 4 options:MTLResourceStorageModeShared];
            std::vector<double> took;
            bool gpu = false;
            for (int run = 0; run < 6; ++run) {
                from = CFAbsoluteTimeGetCurrent();
                cb = [gQueue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:in offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                [enc setAccelerationStructure:scene.structure atBufferIndex:3];
                for (const Built &part : parts) [enc useResource:part.structure usage:MTLResourceUsageRead];
                [enc dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [enc endEncoding];
                finish(cb, "speed");
                if (run) took.push_back(seconds(cb, from, &gpu));
            }
            std::sort(took.begin(), took.end());
            size_t hit = 0;
            for (size_t i = 0; i < rays.size(); ++i) hit += ((const uint32_t *)out.contents)[i] != 0;
            printf("speed, %s, %s rays: %.1f million rays per second (%zu rays in %.2f ms of %s, the middle of 5 runs, %.0f %% hit)\n", name, mixed ? "random" : "coherent", rays.size() / took[2] / 1e6,
                   rays.size(), took[2] * 1e3, gpu ? "the GPU" : "the clock", 100.0 * hit / rays.size());
            fflush(stdout);
        }
    }
}
static Part ground(uint32_t across, uint32_t deep, float size) {
    Part p{{{}, {}, true}};
    const auto at = [&](uint32_t x, uint32_t z, float *v) {
        v[0] = (float(x) / across - 0.5f) * size, v[2] = (float(z) / deep - 0.5f) * size;
        v[1] = 0.3f * std::sin(3 * v[0]) * std::cos(2.5f * v[2]) + 0.05f * std::sin(17 * v[0] + 11 * v[2]);
    };
    for (uint32_t z = 0; z < deep; ++z) {
        for (uint32_t x = 0; x < across; ++x) {
            Triangle a, b;
            at(x, z, a.v[0]), at(x, z + 1, a.v[1]), at(x + 1, z, a.v[2]);
            at(x + 1, z, b.v[0]), at(x, z + 1, b.v[1]), at(x + 1, z + 1, b.v[2]);
            p[0].triangles.push_back(a), p[0].triangles.push_back(b);
        }
    }
    return p;
}

int main() {
    @autoreleasepool {
        gDevice = device();
        if (!gDevice) stop("no Metal device (is this the user of the desktop?)", nil);
        printf("%s (%s), supportsRaytracing %d, supportsRaytracingFromRender %d\n", gDevice.name.UTF8String, object_getClassName(gDevice), gDevice.supportsRaytracing, gDevice.supportsRaytracingFromRender);
        const char *wanted = getenv("NATIVE_METAL_RAYTRACING");
        if (!gDevice.supportsRaytracing) {
            const bool expected = !wanted || wanted[0] != '1';
            printf("%s\n", expected ? "PASS: no ray tracing without NATIVE_METAL_RAYTRACING=1" : "FAIL: no ray tracing");
            return expected ? 2 : 1;
        }
        gQueue = [gDevice newCommandQueue];
        if (!(gPush = kernel({0}, @"push")) && !(gPush = kernel({1}, @"push"))) return 1;
        std::mt19937 random(829);
        const Triangle one = {{{-1, -1, 1}, {0, 2, 1}, {1, -1, 1}}};
        test_plain("one ray, one triangle", {{{one}, {}, true}}, 1, Way::kNormal, random, kAll);
        test_plain("one triangle", {{{one}, {}, false}}, 64, Way::kNormal, random, kAll);
        test_plain("2 x 5 triangles", soup(2, 5, 3, 3, random), 1024, Way::kNormal, random, kAll);
        test_plain("2 x 5000 triangles", soup(2, 5000, 10, 0.6f, random), 4096, Way::kNormal, random, kAll);
        test_plain("3 x 200 triangles from the GPU", soup(3, 200, 6, 1.5f, random), 4096, Way::kPushed, random, kFew);

        World w{{{{{one}, {}, true}}}, places(1, 1, 1, random, true)};
        test_instances("one ray, one instance", w, 1, random, kFew);
        test_instances("one instance", w, 64, random, kAll);
        w = {{soup(2, 60, 3, 1.2f, random)}, places(12, 1, 8, random, true)};
        test_instances("12 instances", w, 2048, random, kAll);
        w = {{soup(2, 60, 3, 1.2f, random), soup(1, 1, 1, 2, random), soup(3, 300, 4, 0.8f, random)}, places(60, 3, 14, random)};
        for (Geometry &g : w.parts[1]) g.opaque = false;
        test_instances("60 instances of 3 structures with masks and options", w, 4096, random, kAll);
        test_instances("masks", w, 4096, random, kMasks);
        w = {{soup(1, 12, 2, 1, random), soup(2, 40, 2, 1, random)}, places(900, 2, 40, random)};
        test_instances("900 instances", w, 2048, random, kFew);

        test_plain("40 boxes with spheres", soup(0, 0, 4, 1.2f, random, 40), 1024, Way::kNormal, random, {kAll[0], kAll[6]});
        test_plain("triangles and 100 spheres", soup(2, 100, 5, 1.2f, random, 100), 4096, Way::kNormal, random, kAll);
        w = {{soup(2, 60, 3, 1.2f, random, 30), soup(0, 0, 3, 1, random, 25), soup(1, 80, 3, 1, random)}, places(40, 3, 12, random)};
        test_instances("instances of triangles and spheres", w, 4096, random, kAll);
        test_refit(random);
        test_compaction(random);
        test_together(random);

        // Other ways to the same structure
        const Rays rays = rays_for(w, 4096, random);
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        const std::vector<Built> parts = build_parts(cb, w);
        const Built scene = build_instances(cb, w, parts);
        finish(cb, "build");
        cb = [gQueue commandBuffer];
        const Built indirect = build_instances(cb, w, parts, true);
        finish(cb, "indirect build");
        both("built from handles, with the number of instances in a buffer", w, indirect, parts, rays, kFew);
        for (int query = 0; query < 2; ++query) trace("instances", {query, true, true}, w, scene, parts, rays, kFew);
        for (const Stage stage : {kFragment, kVertex}) {
            for (int query = 0; query < 2; ++query) {
                const World plain{{w.parts[0]}, {}};
                trace("triangles and spheres", {query, false, false, false, stage}, plain, parts[0], {}, rays_for(plain, 1024, random), kFew);
                trace("instances", {query, true, false, false, stage}, w, scene, parts, rays, kFew);
            }
        }
        trace("instances", {0, true, true, false, kFragment}, w, scene, parts, rays, kFew);
        w.wide = true;
        for (Instance &n : w.instances) n.mask = 1u << random() % 32 | 1u << random() % 32;
        cb = [gQueue commandBuffer];
        const Built wide = build_instances(cb, w, parts);
        finish(cb, "build with 32 bits in each mask");
        // Only for an intersector: the tag extended_limits is none of those for a query
        trace("masks of 32 bits", {0, true, false, true}, w, wide, parts, rays, {{0, 0, 0, 0, 0xffffffff}, {0, 0, 0, 0, 0xff00}, {0, 0, 0, 0, 0x80000000}, {0, 0, 0, 0, 0x12340000}, {0, 0, 0, 0, 0xff}});

        printf("%s: %d PASS, %d FAIL\n", gFailed ? "FAIL" : "all PASS", gPassed, gFailed);
        fflush(stdout);
        measure("100352 triangles", {{ground(224, 224, 10)}, {}});
        World many{{ground(32, 16, 1)}, {}};
        for (int i = 0; i < 100; ++i) many.instances.push_back({{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {float(i % 10) - 4.5f, 0.1f * (i * 7 % 10), float(i / 10) - 4.5f}}}, 0, 0xff, 0, 0});
        measure("100 instances of 1024 triangles", many);
        return gFailed != 0;
    }
}

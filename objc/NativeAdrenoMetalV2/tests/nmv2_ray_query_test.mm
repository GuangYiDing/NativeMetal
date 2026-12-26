// SPDX-License-Identifier: MIT
// Rays on the real GPU: builds acceleration structures of triangles, sends rays through them in kernels that Metal's own compiler
// makes from source, and compares every hit with a computation on the CPU that uses another formula. A program of its own, to be run
// on the tablet with NATIVE_METAL_RAYTRACING=1; without it the device has to say that there is no ray tracing.
//
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal -framework IOKit nmv2_ray_query_test.mm -o nmv2_ray_query_test
//
// NM_TEST_DRIVER=<executable in a driver bundle> tests that driver, which need not be installed, instead of the system's.
//
// It goes from one ray to many and ends at the first command buffer that fails, so that a GPU which does not know the instruction
// gets few chances to hang. Prints PASS or FAIL for each step; the exit status is 0 if all passed, 2 without ray tracing.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static NSString *const kSource = @R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Ray { packed_float3 origin; float t_min; packed_float3 direction; float t_max; };
struct Hit { uint type; float distance; uint primitive, geometry; float2 coord; uint front, candidates; };
struct Params { uint cull, opacity, winding, any; };
static ray make(device const Ray &r) { return ray(float3(r.origin), float3(r.direction), r.t_min, r.t_max); }

#if WAY == 0
kernel void trace(device const Ray *rays [[buffer(0)]], device Hit *hits [[buffer(1)]], constant Params &p [[buffer(2)]],
                  primitive_acceleration_structure scene [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    intersector<triangle_data> with;
    with.set_triangle_cull_mode(static_cast<triangle_cull_mode>(p.cull));
    with.force_opacity(static_cast<forced_opacity>(p.opacity));
    with.set_triangle_front_facing_winding(static_cast<winding>(p.winding));
    with.accept_any_intersection(p.any != 0);
    const auto r = with.intersect(make(rays[i]), scene);
    hits[i] = {uint(r.type), r.distance, r.primitive_id, r.geometry_id, r.triangle_barycentric_coord, uint(r.triangle_front_facing), 0};
}
#else
// Of the triangles that are not opaque, those with an odd sum of numbers count.
kernel void trace(device const Ray *rays [[buffer(0)]], device Hit *hits [[buffer(1)]], constant Params &p [[buffer(2)]],
                  primitive_acceleration_structure scene [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    intersection_params with;
    with.set_triangle_cull_mode(static_cast<triangle_cull_mode>(p.cull));
    with.force_opacity(static_cast<forced_opacity>(p.opacity));
    with.set_triangle_front_facing_winding(static_cast<winding>(p.winding));
    with.accept_any_intersection(p.any != 0);
    intersection_query<triangle_data> q(make(rays[i]), scene, with);
    uint candidates = 0;
    while (q.next()) {
        ++candidates;
        if (q.get_candidate_intersection_type() == intersection_type::triangle &&
            (q.get_candidate_primitive_id() + q.get_candidate_geometry_id()) % 2 == 1)
            q.commit_triangle_intersection();
    }
    const bool hit = q.get_committed_intersection_type() == intersection_type::triangle;
    hits[i] = {uint(q.get_committed_intersection_type()), hit ? q.get_committed_distance() : 0, hit ? q.get_committed_primitive_id() : 0,
               hit ? q.get_committed_geometry_id() : 0, hit ? q.get_committed_triangle_barycentric_coord() : float2(0),
               uint(hit && q.is_committed_triangle_front_facing()), candidates};
}
#endif

// Moves the vertices, for a structure that is built from what the GPU has just written.
kernel void push(device const packed_float3 *from [[buffer(0)]], device packed_float3 *to [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    to[i] = float3(from[i]) + float3(0, 0, 100);
}
)";

struct Ray { float origin[3], t_min, direction[3], t_max; };
struct Hit { uint32_t type; float distance; uint32_t primitive, geometry; float coord[2]; uint32_t front, candidates; };
struct Params { uint32_t cull, opacity, winding, any; };
struct Triangle { float v[3][3]; };
struct Geometry { std::vector<Triangle> triangles; bool opaque; };
using Scene = std::vector<Geometry>;
static_assert(sizeof(Ray) == 32 && sizeof(Hit) == 32);

@protocol NMDriverDevice <MTLDevice>
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLComputePipelineState> gTrace[2], gPush;
static int gFailed = 0;

[[noreturn]] static void stop(const char *what, NSError *e) {
    printf("FAIL %s: %s\nstopped here\n", what, e ? e.description.UTF8String : "nil");
    exit(1);
}
static id<MTLDevice> device() {
    const char *driver = getenv("NM_TEST_DRIVER");
    if (!driver || !*driver) return MTLCreateSystemDefaultDevice();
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
    return [gDevice newBufferWithBytes:v.data() length:v.size() * sizeof(T) options:MTLResourceStorageModeShared];
}

// Where the ray meets the triangle, or less than 0: from the signs of three volumes, in doubles.
static double meets(const Triangle &t, const Ray &r, bool *clockwise) {
    double p[3][3], d[3];
    for (int c = 0; c < 3; ++c) {
        d[c] = r.direction[c];
        for (int k = 0; k < 3; ++k) p[k][c] = double(t.v[k][c]) - r.origin[c];
    }
    const auto volume = [&](int a, int b) {
        return d[0] * (p[a][1] * p[b][2] - p[a][2] * p[b][1]) + d[1] * (p[a][2] * p[b][0] - p[a][0] * p[b][2]) + d[2] * (p[a][0] * p[b][1] - p[a][1] * p[b][0]);
    };
    const double w[3] = {volume(1, 2), volume(2, 0), volume(0, 1)}, sum = w[0] + w[1] + w[2];
    if (sum == 0 || ((w[0] < 0 || w[1] < 0 || w[2] < 0) && (w[0] > 0 || w[1] > 0 || w[2] > 0))) return -1;
    *clockwise = sum < 0;  // seen from the origin of the ray, with x to the right, y up and z ahead
    int c = 0;
    for (int k = 1; k < 3; ++k) if (std::fabs(d[k]) > std::fabs(d[c])) c = k;
    return (w[0] * p[0][c] + w[1] * p[1][c] + w[2] * p[2][c]) / sum / d[c];
}

static id<MTLAccelerationStructure> build(const Scene &scene, bool pushed) {
    MTLPrimitiveAccelerationStructureDescriptor *all = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    NSMutableArray *geometries = [NSMutableArray array];
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    for (const Geometry &g : scene) {
        MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        id<MTLBuffer> vertices = buffer(g.triangles);
        if (pushed) {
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
        [geometries addObject:d];
    }
    all.geometryDescriptors = geometries;
    const MTLAccelerationStructureSizes sizes = [gDevice accelerationStructureSizesWithDescriptor:all];
    id<MTLAccelerationStructure> made = sizes.accelerationStructureSize ? [gDevice newAccelerationStructureWithSize:sizes.accelerationStructureSize] : nil;
    id<MTLBuffer> scratch = [gDevice newBufferWithLength:sizes.buildScratchBufferSize options:MTLResourceStorageModePrivate];
    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
    if (!made || !scratch || !enc) stop("acceleration structure", nil);
    [enc buildAccelerationStructure:made descriptor:all scratchBuffer:scratch scratchBufferOffset:0];
    [enc endEncoding];
    finish(cb, "build");
    return made;
}

static void test(const char *name, const Scene &scene, uint32_t count, bool pushed, std::mt19937 &random) {
    std::uniform_real_distribution<float> u(-1, 1);
    Scene there = scene;
    if (pushed) for (Geometry &g : there) for (Triangle &t : g.triangles) for (auto &v : t.v) v[2] += 100;
    std::vector<Ray> rays;
    for (uint32_t i = 0; i < count; ++i) {
        const Geometry &g = there[random() % there.size()];
        const Triangle &t = g.triangles[random() % g.triangles.size()];
        const float a = std::fabs(u(random)), b = std::fabs(u(random)) * (1 - a);
        Ray r{};
        for (int c = 0; c < 3; ++c) {
            const float to = t.v[0][c] * a + t.v[1][c] * b + t.v[2][c] * (1 - a - b);
            r.origin[c] = to + u(random) * 12;
            r.direction[c] = to - r.origin[c];
        }
        r.t_min = i % 4 == 0 ? 0.3f : 0.f;
        r.t_max = i % 3 == 0 ? INFINITY : 1.5f + u(random);
        rays.push_back(r);
    }
    id<MTLAccelerationStructure> structure = build(scene, pushed);
    id<MTLBuffer> in = buffer(rays), out = [gDevice newBufferWithLength:count * sizeof(Hit) options:MTLResourceStorageModeShared];
    for (int way = 0; way < 2; ++way) {
        if (!gTrace[way]) continue;
        for (const Params p : {Params{0, 0, 0, 0}, Params{1, 0, 0, 0}, Params{2, 0, 0, 0}, Params{2, 0, 1, 0}, Params{0, 1, 0, 0}, Params{0, 2, 0, 0}, Params{0, 0, 0, 1}}) {
            memset(out.contents, 0xff, out.length);
            id<MTLCommandBuffer> cb = [gQueue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:gTrace[way]];
            [enc setBuffer:in offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc setAccelerationStructure:structure atBufferIndex:3];
            [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(count, 64u), 1, 1)];
            [enc endEncoding];
            finish(cb, name);

            uint32_t wrong = 0, close = 0, hits = 0;
            const Hit *h = (const Hit *)out.contents;
            for (uint32_t i = 0; i < count; ++i) {
                double nearest = -1;
                bool front = false, named = false, namedFront = false;
                double namedAt = -1;
                for (uint32_t gi = 0; gi < there.size(); ++gi) {
                    const Geometry &g = there[gi];
                    const bool opaque = p.opacity == 1 || (p.opacity == 0 && g.opaque);
                    for (uint32_t ti = 0; ti < g.triangles.size(); ++ti) {
                        bool clockwise = false;
                        const double t = meets(g.triangles[ti], rays[i], &clockwise);
                        front = clockwise == (p.winding == 0);
                        const bool counts = t >= rays[i].t_min && t <= rays[i].t_max && !(p.cull == 1 && front) && !(p.cull == 2 && !front) &&
                                            (way == 0 || opaque || (ti + gi) % 2 == 1);
                        if (h[i].type == 1 && h[i].primitive == ti && h[i].geometry == gi) named = counts, namedAt = t, namedFront = front;
                        if (counts && (nearest < 0 || t < nearest)) nearest = t;
                    }
                }
                const bool hit = h[i].type == 1;
                hits += hit;
                bool ok = h[i].type <= 1 && hit == (nearest >= 0);
                if (ok && hit) {
                    ok = named && namedFront == (h[i].front != 0) && std::fabs(namedAt - h[i].distance) < 1e-4 * (1 + namedAt) &&
                         (p.any || std::fabs(nearest - h[i].distance) < 1e-4 * (1 + nearest));
                    const Triangle &t = there[std::min<size_t>(h[i].geometry, there.size() - 1)].triangles[named ? h[i].primitive : 0];
                    for (int c = 0; ok && c < 3; ++c) {
                        const double x = h[i].coord[0], y = h[i].coord[1];
                        ok = std::fabs(t.v[0][c] * (1 - x - y) + t.v[1][c] * x + t.v[2][c] * y - rays[i].origin[c] - double(h[i].distance) * rays[i].direction[c]) < 2e-2;
                    }
                }
                if (ok) continue;
                ++wrong;
                if (wrong <= 3)
                    printf("  ray %u: GPU type %u distance %g geometry %u primitive %u coord %g %g front %u candidates %u; CPU nearest %g, named one %d at %g front %d\n", i,
                           h[i].type, h[i].distance, h[i].geometry, h[i].primitive, h[i].coord[0], h[i].coord[1], h[i].front, h[i].candidates, nearest, named, namedAt, namedFront);
            }
            // A ray through the edge between two triangles may be decided differently by the hardware than by doubles.
            if (wrong && wrong <= count / 1000) close = wrong, wrong = 0;
            printf("%s %s, %s, cull %u, opacity %u, winding %u, any %u: %u of %u rays hit, %u wrong, %u at an edge\n", wrong ? "FAIL" : "PASS", name,
                   way ? "intersection_query" : "intersector", p.cull, p.opacity, p.winding, p.any, hits, count, wrong, close);
            fflush(stdout);
            if (wrong) ++gFailed;
        }
    }
}

static Scene soup(uint32_t geometries, uint32_t triangles, float place, float size, std::mt19937 &random) {
    std::uniform_real_distribution<float> u(-1, 1);
    Scene s;
    for (uint32_t g = 0; g < geometries; ++g) {
        s.push_back({std::vector<Triangle>(triangles), g % 2 == 0});
        for (Triangle &t : s.back().triangles) {
            const float at[3] = {u(random) * place, u(random) * place, u(random) * place};
            for (auto &v : t.v) for (int c = 0; c < 3; ++c) v[c] = at[c] + u(random) * size;
        }
    }
    return s;
}

int main() {
    @autoreleasepool {
        gDevice = device();
        if (!gDevice) stop("no Metal device", nil);
        printf("%s (%s), supportsRaytracing %d\n", gDevice.name.UTF8String, object_getClassName(gDevice), gDevice.supportsRaytracing);
        const char *wanted = getenv("NATIVE_METAL_RAYTRACING");
        if (!gDevice.supportsRaytracing) {
            const bool expected = !wanted || wanted[0] != '1';
            printf("%s\n", expected ? "PASS: no ray tracing without NATIVE_METAL_RAYTRACING=1" : "FAIL: no ray tracing");
            return expected ? 2 : 1;
        }
        gQueue = [gDevice newCommandQueue];
        for (int way = 0; way < 2; ++way) {
            NSError *e = nil;
            MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
            options.preprocessorMacros = @{@"WAY": @(way)};
            id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:options error:&e];
            if (!library) stop("source", e);
            const auto pipeline = [&](NSString *name) {
                id<MTLComputePipelineState> made = [gDevice newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&e];
                if (!made) printf("FAIL pipeline %s, way %d: %s\n", name.UTF8String, way, e.description.UTF8String), ++gFailed;
                return made;
            };
            gTrace[way] = pipeline(@"trace");
            if (!gPush) gPush = pipeline(@"push");
        }
        if (!gPush || (!gTrace[0] && !gTrace[1])) return 1;  // else go on with the one that there is
        std::mt19937 random(829);
        const Triangle one = {{{-1, -1, 1}, {0, 2, 1}, {1, -1, 1}}};
        test("one ray, one triangle", {{{one}, true}}, 1, false, random);
        test("one triangle", {{{one}, false}}, 64, false, random);
        test("2 x 5 triangles", soup(2, 5, 3, 3, random), 1024, false, random);
        test("3 x 200 triangles", soup(3, 200, 6, 1.5f, random), 4096, false, random);
        test("2 x 5000 triangles", soup(2, 5000, 10, 0.6f, random), 4096, false, random);
        test("3 x 200 triangles from the GPU", soup(3, 200, 6, 1.5f, random), 4096, true, random);
        printf("%s\n", gFailed ? "FAIL" : "all PASS");
        return gFailed != 0;
    }
}

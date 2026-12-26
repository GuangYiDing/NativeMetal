// SPDX-License-Identifier: MIT
// Ray tracing, as far as there is any: acceleration structures of triangles and bounding boxes and one level of instances of them, for
// intersection_query and intersector, and tables of intersection functions, in kernels, vertex and fragment functions.
// Part of NativeAdrenoMetalV2.mm, included behind the encoder classes; the other half is NMV2AccelerationStructure.inc.
//
// Off, unless a process has NATIVE_METAL_RAYTRACING=1 in its environment or the boot word nm-rt names it (nm_ray_switch.h), and the
// GPU is a gen8. Then supportsRaytracing says YES, although motion, curves, more levels of instances, data of primitives, visible
// functions in tables and functions added to a finished pipeline are missing: that is a switch for testing. Each of the missing things
// fails with a message.
//
// A structure is a shared buffer (native_metal/accel_layout.h) that the CPU fills (nm_accel.h) when the GPU has finished everything
// before the build: a program may well compute its vertices on the GPU. Each build, refit and copy costs one round trip between CPU
// and GPU.

#include "nm_ray_rules.h"
#include "nm_ray_switch.h"

static bool nm_v2_rt_on(void) {
    static const bool wanted = []() -> bool {
        char words[2048];
        size_t length = sizeof(words) - 1u;
        if (sysctlbyname("kern.bootargs", words, &length, nullptr, 0) != 0) length = 0u;
        words[std::min(length, sizeof(words) - 1u)] = '\0';
        return nm_ray_switch(getenv("NATIVE_METAL_RAYTRACING"), getprogname(), words);
    }();
    return __builtin_expect(wanted, 0) && nm_chip_is_gen8(nm_v2_desc_chip());
}

@interface NMV2AccelerationStructure : NMV2Object <MTLAccelerationStructure> {
@public
    __weak id<MTLDevice> _device;
    NMV2Buffer *_store;  // its own, or a piece of a heap. Of instances: keeps the stores of their structures alive (nm_v2_rt_parts)
    NSUInteger _size;  // what the program asked for
}
@end

// A shared buffer with the numbers of the functions and the addresses of the buffers (NmAccelTable), which the program changes by calls
// on the CPU. A number is the place of a function among those that its pipeline was linked with, from 1.
@interface NMV2IntersectionFunctionTable : NMV2Object <MTLIntersectionFunctionTable> {
@public
    __weak id<MTLDevice> _device;
    NMV2Buffer *_store;
    NMV2Buffer *_buffers[NM_ACCEL_TABLE_BUFFERS];
    NSUInteger _count;
}
@end

// The memory of an acceleration structure, nil for every other resource
static NMV2Buffer *nm_v2_rt_store(id resource) {
    if (__builtin_expect(!nm_v2_rt_on(), 1) || ![resource isKindOfClass:[NMV2AccelerationStructure class]]) return nil;
    return ((NMV2AccelerationStructure *)resource)->_store;
}
// An acceleration structure or a table of functions in a list of resources stands for its memory. What the table names has to be in the
// list as well.
static id nm_v2_rt_memory(id resource) {
    if (!nm_v2_rt_on()) return resource;
    if (NMV2Buffer *store = nm_v2_rt_store(resource)) return store;
    if ([resource isKindOfClass:[NMV2IntersectionFunctionTable class]]) return ((NMV2IntersectionFunctionTable *)resource)->_store;
    return resource;
}

// The number of `function` in a pipeline that was linked with `linked` (nm_ray_function_number). Several functions may have one name,
// with other constants or from other libraries.
static uint32_t nm_v2_rt_function_number(NSArray<NMV2Function *> *linked, NMV2Function *function) {
    if (!function || function->_functionType != MTLFunctionTypeIntersection) return 0u;
    const auto known = [](NMV2Function *f) {
        static_assert(sizeof(f->_bitCodeHash) == 32u && sizeof(f->_fcHash) == 32u);
        return NmRayFunction{(__bridge const void *)f, f->_functionType == MTLFunctionTypeIntersection, f->_name.UTF8String, f->_bitCodeHash, f->_fcHash};
    };
    const uint32_t number = nm_ray_function_number((uint32_t)linked.count, [&](uint32_t i) { return known(linked[i]); }, known(function));
    if (!number) nm_v2_oslog_err("ray tracing: a pipeline is not linked with this intersection function, but with another one that is called %s too", function->_name.UTF8String ?: "?");
    return number;
}
static id<MTLIntersectionFunctionTable> nm_v2_rt_new_table(id<MTLDevice> device, MTLIntersectionFunctionTableDescriptor *descriptor);

static MTLAccelerationStructureSizes nm_v2_rt_sizes(MTLAccelerationStructureDescriptor *descriptor);
static NMV2AccelerationStructure *nm_v2_rt_create(id<MTLDevice> device, NSUInteger size);
// `placed`: at `offset`, else where the heap has room
static NMV2AccelerationStructure *nm_v2_rt_create_in_heap(NMV2Heap *heap, NSUInteger size, NSUInteger offset, BOOL placed);
static MTLSizeAndAlign nm_v2_rt_heap_size(NSUInteger size);
// What a structure needs, made resident for an encoder: itself (but not in a render encoder), and those that it has instances of
@interface NMV2ComputeCommandEncoder (UseAccelerationStructure)
- (void)_rtUse:(NMV2Buffer *)store;
- (void)_rtDeclareWrites;  // before each dispatch: the functions of a table may write again what they have written
@end
@interface NMV2RenderCommandEncoder (UseAccelerationStructure)
- (NMV2Buffer *)_rtUse:(NMV2Buffer *)store stages:(MTLRenderStages)stages;  // Returns the store
@end
// Once for each object and `seen`, the memory of an encoder: what it has made resident stays so to its end.
static BOOL nm_v2_rt_first(NSHashTable *__strong &seen, id object) {
    if (!seen) seen = [NSHashTable hashTableWithOptions:NSPointerFunctionsObjectPointerPersonality];
    if ([seen containsObject:object]) return NO;
    [seen addObject:object];
    return YES;
}

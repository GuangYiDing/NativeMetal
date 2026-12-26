// SPDX-License-Identifier: MIT
// Ray tracing, as far as there is any: acceleration structures of triangles and bounding boxes and one level of instances of them, for
// intersection_query and intersector, and tables of intersection functions, in kernels, vertex and fragment functions.
// Part of NativeAdrenoMetalV2.mm, included behind the encoder classes; the other half is NMV2AccelerationStructure.inc.
//
// Off, unless a process has NATIVE_METAL_RAYTRACING=1 in its environment or the boot word nm-rt names it (nm_ray_switch.h), and the
// GPU is a gen8. Then supportsRaytracing says YES, although motion, curves, more levels of instances, data of primitives, structures
// in heaps, visible functions in tables and functions added to a finished pipeline are missing: that is a switch for testing. Each of
// the missing things fails with a message.
//
// A structure is a shared buffer (native_metal/accel_layout.h) that the CPU fills (nm_accel.h) when the GPU has finished everything
// before the build: a program may well compute its vertices on the GPU. Each build, refit and copy costs one round trip between CPU
// and GPU.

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
    NMV2Buffer *_store;  // of instances: keeps the stores of their structures alive (nm_v2_rt_keep)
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

// An acceleration structure or a table of functions in a list of resources stands for its memory. What the table names has to be in the
// list as well.
static id nm_v2_rt_memory(id resource) {
    if (!nm_v2_rt_on()) return resource;
    if ([resource isKindOfClass:[NMV2AccelerationStructure class]]) return ((NMV2AccelerationStructure *)resource)->_store;
    if ([resource isKindOfClass:[NMV2IntersectionFunctionTable class]]) return ((NMV2IntersectionFunctionTable *)resource)->_store;
    return resource;
}

// The number of `function` in a pipeline that was linked with `linked`, 0 for one that is no intersection function. Several functions
// may have one name, with other constants or from other libraries.
static uint32_t nm_v2_rt_function_number(NSArray<NMV2Function *> *linked, NMV2Function *function) {
    if (!function || function->_functionType != MTLFunctionTypeIntersection) return 0u;
    const NSUInteger same = [linked indexOfObjectIdenticalTo:function];
    if (same != NSNotFound) return (uint32_t)same + 1u;
    uint32_t named = 0u, number = 0u;
    for (NMV2Function *one in linked) {
        ++number;
        if (one->_functionType != MTLFunctionTypeIntersection || ![one->_name isEqualToString:function->_name]) continue;
        if (!memcmp(one->_bitCodeHash, function->_bitCodeHash, sizeof(one->_bitCodeHash)) && !memcmp(one->_fcHash, function->_fcHash, sizeof(one->_fcHash))) return number;
        if (!named) named = number;
    }
    return named;
}
static id<MTLIntersectionFunctionTable> nm_v2_rt_new_table(id<MTLDevice> device, MTLIntersectionFunctionTableDescriptor *descriptor);

static MTLAccelerationStructureSizes nm_v2_rt_sizes(MTLAccelerationStructureDescriptor *descriptor);
static NMV2AccelerationStructure *nm_v2_rt_create(id<MTLDevice> device, NSUInteger size);

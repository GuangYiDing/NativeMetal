// SPDX-License-Identifier: MIT
// Ray tracing, as far as there is any: acceleration structures of triangles and bounding boxes and one level of instances of them,
// for intersection_query and for intersector without a table of intersection functions, in kernels, vertex and fragment functions.
// Part of NativeAdrenoMetalV2.mm, included behind the encoder classes; the other half is NMV2AccelerationStructure.inc.
//
// Off, unless a process has NATIVE_METAL_RAYTRACING=1 in its environment and the GPU is a gen8. Then supportsRaytracing says YES,
// although tables of intersection functions, motion, curves, more levels of instances, data of primitives and structures in heaps
// are missing: that is a switch for testing. Each of the missing things fails with a message.
//
// A structure is a shared buffer (native_metal/accel_layout.h) that the CPU fills (nm_accel.h) when the GPU has finished everything
// before the build: a program may well compute its vertices on the GPU. Each build, refit and copy costs one round trip between CPU
// and GPU.

static bool nm_v2_rt_on(void) {
    static const bool wanted = []() -> bool {
        const char *e = getenv("NATIVE_METAL_RAYTRACING");
        return e && e[0] == '1';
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

// An acceleration structure in a list of resources stands for its memory.
static id nm_v2_rt_memory(id resource) {
    if (!nm_v2_rt_on() || ![resource isKindOfClass:[NMV2AccelerationStructure class]]) return resource;
    return ((NMV2AccelerationStructure *)resource)->_store;
}

static MTLAccelerationStructureSizes nm_v2_rt_sizes(MTLAccelerationStructureDescriptor *descriptor);
static NMV2AccelerationStructure *nm_v2_rt_create(id<MTLDevice> device, NSUInteger size);

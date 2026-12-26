// SPDX-License-Identifier: MIT
// Ray tracing, as far as there is any: primitive acceleration structures of triangles, for intersector and intersection_query in
// kernels. Part of NativeAdrenoMetalV2.mm, included behind the encoder classes; the other half is NMV2AccelerationStructure.inc.
//
// Off, unless a process has NATIVE_METAL_RAYTRACING=1 in its environment and the GPU is a gen8. Then supportsRaytracing says YES,
// although instances, refitting, compaction, tables of intersection functions, bounding boxes, motion, curves, argument buffers and
// render stages are missing: that is a switch for testing. Each of the missing things fails with a message.
//
// A structure is a shared buffer (native_metal/accel_layout.h) that the CPU fills (nm_accel.h) when the GPU has finished everything
// before the build: a program may well compute its vertices on the GPU. Each build costs one round trip between CPU and GPU.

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
    NMV2Buffer *_store;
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

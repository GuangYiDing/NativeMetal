// SPDX-License-Identifier: BSD-2-Clause-Patent
// Tessellation. Part of NativeAdrenoMetalV2.mm, included behind the encoder classes; the other half is NMV2Tessellation.inc.
//
// The hardware's hull and domain stages are not used. Metal has no hull shader: factors come from a buffer, and everything else
// is an ordinary vertex function that is told where in which patch it is. So the CPU divides the patches (nm_tess.h) and the GPU
// draws instanced triangles with that vertex function, compiled to read its patch from a record (native_metal/patch_layout.h).
//
// Factors and indices are often written by a kernel just before the pass. Therefore a pass with patches is recorded and encoded
// when the GPU has finished what comes before it, as passes with indirect commands are (NMV2IndirectCommands.h). That costs one
// round trip between CPU and GPU, and the CPU reads the vertex data of every patch.
//
// On in every process but WindowServer. Off with NATIVE_METAL_ENABLE_TESSELLATION=0 for one process or with the boot word nm-tess=0
// for all: then supportsTessellation says NO and a pipeline with a post-tessellation vertex function is refused.

static bool nm_v2_tess_on(void) {
    static const bool on = []() -> bool {
        const char *e = getenv("NATIVE_METAL_ENABLE_TESSELLATION");
        if (e && e[0] != '\0') return e[0] == '1';
        return !nm_v2_is_window_server_proc() && !nm_v2_boot_word_present("nm-tess=0");
    }();
    return on;
}

// Domain, control points and attributes of a post-tessellation vertex function. NO for any other function, or when switched off.
struct NMV2PatchFunction {
    uint32_t domain = 0;          // MTLPatchType
    uint32_t control_points = 0;  // 0: the function does not say
    NmPatchAttributes attributes{}, floats{};
};
static BOOL nm_v2_patch_function(NMV2Function *function, NMV2PatchFunction *out);

struct NMV2PatchAttribute {
    uint32_t location, format, slot, step, step_rate;
    uint64_t offset;
    uint64_t stride;  // kNMV2BufferLayoutStrideDynamic: the encoder says it
};

// What a render pipeline knows about its patches.
@interface NMV2PatchPipeline : NSObject {
@public
    nm_tess::State _state;
    std::vector<NMV2PatchAttribute> _attributes;  // where the application has the data of patches and control points
    MTLVertexDescriptor *_fetch;                  // what the vertex function really reads
    uint32_t _pointSlot, _instanceSlot;           // two buffer slots the function does not use, for _fetch
    std::vector<uint32_t> _key;                   // everything above, for the pipeline cache
}
@end
// nil with *refused NO: an ordinary pipeline.
static NMV2PatchPipeline *nm_v2_patch_pipeline(MTLRenderPipelineDescriptor *desc, NMV2Function *vertex, BOOL *refused,
                                               NSError **error);

struct NMV2PatchDraw {
    NSUInteger control_points;
    __unsafe_unretained id<MTLBuffer> patch_indices;
    NSUInteger patch_indices_offset;
    BOOL indexed;  // drawIndexedPatches
    __unsafe_unretained id<MTLBuffer> control_point_indices;
    NSUInteger control_point_indices_offset;
    MTLDrawPatchIndirectArguments arguments;
    __unsafe_unretained id<MTLBuffer> indirect;  // instead of `arguments`
    NSUInteger indirect_offset;
};
static void nm_v2_draw_patches(NMV2RenderCommandEncoder *enc, const NMV2PatchFactors &factors, const NMV2PatchDraw &draw);

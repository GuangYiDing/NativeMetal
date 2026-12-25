// SPDX-License-Identifier: BSD-2-Clause-Patent
// Part of NativeAdrenoMetalV2.mm: see NMV2Tessellation.h.

// ---- Pipelines

static BOOL nm_v2_patch_function(NMV2Function *function, NMV2PatchFunction *out) {
    if (__builtin_expect(!nm_v2_tess_on(), 1) || !function || function->_functionType != MTLFunctionTypeVertex) return NO;
#if NM_V2_HAS_AIR_COMPILER
    NSData *library = nil;
    NSString *name = nil;
    NMV2_LOCK(function) {
        library = function->_metallibData;
        name = function->_name;
    }
    NmAirPatchInfo info{};
    if (library.length == 0u || !name.UTF8String ||
        nm_air_metallib_inspect_patch((const uint8_t *)library.bytes, library.length, name.UTF8String, &info) != NM_AIR_OK ||
        info.domain == 0u) return NO;
    *out = {info.domain, info.control_points, {info.patch_attributes, info.control_point_attributes},
            {info.patch_attributes_float, info.control_point_attributes_float}};
    return YES;
#else
    (void)out;
    return NO;
#endif
}

@implementation NMV2PatchPipeline
- (void)dealloc { g_nmv2RecordPasses.fetch_sub(1u, std::memory_order_relaxed); }
@end

static NMV2PatchPipeline *nm_v2_patch_pipeline(MTLRenderPipelineDescriptor *desc, NMV2Function *vertex, BOOL *refused,
                                               NSError **error) {
    *refused = NO;
    NMV2PatchFunction f;
    if (!nm_v2_patch_function(vertex, &f)) return nil;
    auto refuse = [&](NSString *why) -> NMV2PatchPipeline * {
        *refused = YES;
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, why);
        return nil;
    };

    // The slots of the application's vertex layouts are free, too: the function reads none of them itself.
    const uint32_t free = ~vertex->_usedBufSlotMask & ((1u << kNMV2MaxComputeBufferSlots) - 1u);
    if (__builtin_popcount(free) < 2) return refuse(@"a post-tessellation vertex function with more than 29 buffers");
    NMV2PatchPipeline *p = [[NMV2PatchPipeline alloc] init];
    g_nmv2RecordPasses.fetch_add(1u, std::memory_order_relaxed);
    p->_pointSlot = 31u - (uint32_t)__builtin_clz(free);
    p->_instanceSlot = 31u - (uint32_t)__builtin_clz(free & ~(1u << p->_pointSlot));

    nm_tess::State &s = p->_state;
    s.domain = f.domain;
    s.partition = (uint32_t)desc.tessellationPartitionMode;
    s.max_factor = (uint32_t)std::clamp<NSUInteger>(desc.maxTessellationFactor, 1u, 64u);
    s.factor_step = (uint32_t)desc.tessellationFactorStepFunction;
    s.control_points = f.control_points;
    s.control_point_index_bytes = desc.tessellationControlPointIndexType == MTLTessellationControlPointIndexTypeUInt16   ? 2u
                                  : desc.tessellationControlPointIndexType == MTLTessellationControlPointIndexTypeUInt32 ? 4u
                                                                                                                         : 0u;
    s.scaled = desc.isTessellationFactorScaleEnabled;
    s.counter_clockwise = desc.tessellationOutputWindingOrder == MTLWindingCounterClockwise;
    s.attributes = f.attributes;
    s.floats = f.floats;

    MTLVertexDescriptor *given = desc.vertexDescriptor;
    for (uint32_t a = 0; given && a < 31u; ++a) {
        MTLVertexAttributeDescriptor *ad = given.attributes[a];
        if (ad.format == MTLVertexFormatInvalid || !((f.attributes.patch | f.attributes.control_point) >> a & 1u)) continue;
        MTLVertexBufferLayoutDescriptor *ld = ad.bufferIndex < kNMV2MaxComputeBufferSlots ? given.layouts[ad.bufferIndex] : nil;
        if (!ld) return refuse(@"vertex attribute bufferIndex out of range");
        if (nm_tess::vertex_format((uint32_t)ad.format).kind == nm_tess::kNoFormat) return refuse(@"unsupported MTLVertexFormat");
        p->_attributes.push_back({a, (uint32_t)ad.format, (uint32_t)ad.bufferIndex, (uint32_t)ld.stepFunction, (uint32_t)ld.stepRate,
                                  ad.offset, ld.stride});
    }

    MTLVertexDescriptor *fetch = [MTLVertexDescriptor vertexDescriptor];
    auto attribute = [&](NmPatchInput input, MTLVertexFormat format, size_t offset, uint32_t slot) {
        fetch.attributes[input].format = format;
        fetch.attributes[input].offset = offset;
        fetch.attributes[input].bufferIndex = slot;
    };
    attribute(NM_PATCH_IN_POSITION, MTLVertexFormatFloat3, 0u, p->_pointSlot);
    attribute(NM_PATCH_IN_RECORD, MTLVertexFormatUInt2, offsetof(NmPatchInstance, record), p->_instanceSlot);
    attribute(NM_PATCH_IN_PATCH_ID, MTLVertexFormatUInt, offsetof(NmPatchInstance, patch_id), p->_instanceSlot);
    attribute(NM_PATCH_IN_INSTANCE_ID, MTLVertexFormatUInt, offsetof(NmPatchInstance, instance_id), p->_instanceSlot);
    attribute(NM_PATCH_IN_BASE_INSTANCE, MTLVertexFormatUInt, offsetof(NmPatchInstance, base_instance), p->_instanceSlot);
    fetch.layouts[p->_pointSlot].stride = 3u * sizeof(float);
    fetch.layouts[p->_pointSlot].stepFunction = MTLVertexStepFunctionPerVertex;
    fetch.layouts[p->_instanceSlot].stride = sizeof(NmPatchInstance);
    fetch.layouts[p->_instanceSlot].stepFunction = MTLVertexStepFunctionPerInstance;
    fetch.layouts[p->_instanceSlot].stepRate = 1u;
    p->_fetch = fetch;

    p->_key = {s.domain, s.partition, s.max_factor, s.factor_step, s.control_points, s.control_point_index_bytes, s.scaled,
               s.counter_clockwise, p->_pointSlot, p->_instanceSlot};
    for (const NMV2PatchAttribute &a : p->_attributes) {
        p->_key.insert(p->_key.end(), {a.location, a.format, a.slot, a.step, a.step_rate, (uint32_t)a.offset, (uint32_t)a.stride,
                                       (uint32_t)(a.stride >> 32)});
    }
    return p;
}

// ---- Drawing

static nm_tess::Bytes nm_v2_cpu_bytes(NMV2DeviceState *st, const NmV2ResourceInfo &res, uint64_t offset, uint64_t end) {
    if (!res.cpu_ptr || offset >= end) return {};
    if (nm_v2_resource_is_gpu_dirty(st->_dev, res.token_id, res.token_generation, res.token_kind, res.token_flags))
        (void)nm_v2_resource_prepare_cpu_read(st->_dev, res.token_id, res.token_generation, res.token_kind, res.token_flags);
    return {(const uint8_t *)res.cpu_ptr + offset, end - offset};
}

static void nm_v2_draw_patches(NMV2RenderCommandEncoder *enc, const NMV2PatchFactors &factors, const NMV2PatchDraw &draw) {
    if (enc->_ended || !enc->_slots || !enc->_cmdBuf) return;
    auto fail = [&](NSString *why) { [enc _recordError:NM_V2_ERR_UNSUPPORTED message:why]; };
    if (!nm_v2_tess_on()) return fail(@"tessellation (drawPatches) is unsupported");
    NMV2CommandBuffer *cb = enc->_cmdBuf;
    NMV2DeviceState *st = cb->_deviceState;
    NMV2PatchPipeline *const p = enc->_pipeline ? enc->_pipeline->_patches : nil;
    if (!st) return;
    if (!p) return fail(@"drawPatches with a pipeline that has no post-tessellation vertex function");
    // Only an encoder made before the first pipeline for tessellation of the process gets here.
    if (!cb->_encodesLate) return fail(@"drawPatches in a render pass begun before its pipeline was made");

    auto view = [&](id<MTLBuffer> buffer, uint64_t offset) -> nm_tess::Bytes {
        NMV2Buffer *b = nm_v2_as_buffer(buffer);
        return b ? nm_v2_cpu_bytes(st, b->_res, offset, b->_length) : nm_tess::Bytes{};
    };
    MTLDrawPatchIndirectArguments arguments = draw.arguments;
    if (draw.indirect) (void)view(draw.indirect, draw.indirect_offset).read(0u, &arguments, sizeof(arguments));

    nm_tess::Draw d;
    d.control_points = (uint32_t)draw.control_points;
    d.first = arguments.patchStart;
    d.count = arguments.patchCount;
    d.instances = arguments.instanceCount;
    d.base_instance = arguments.baseInstance;
    d.indexed_patches = draw.patch_indices != nil;
    if (d.indexed_patches) d.patch_indices = view(draw.patch_indices, draw.patch_indices_offset);
    if (draw.indexed) d.control_point_indices = view(draw.control_point_indices, draw.control_point_indices_offset);
    if (factors.buffer) d.factors = view(factors.buffer, factors.offset);
    d.factor_instance_stride = factors.instance_stride;
    d.scale = factors.scale;
    NMV2RenderSlotTable *const t = enc->_slots;
    for (const NMV2PatchAttribute &a : p->_attributes) {
        nm_tess::Attribute to;
        to.location = a.location;
        to.format = a.format;
        to.step = a.step;
        to.step_rate = a.step_rate;
        to.stride = a.stride == kNMV2BufferLayoutStrideDynamic ? t->vertexAttributeStrides[a.slot] : a.stride;
        const uint64_t begin = t->vertexOffsets[a.slot], end = begin + t->vertexSizes[a.slot];
        if (NMV2TransientBO *bytes = t->vertexTransientBuffers[a.slot]) to.memory = nm_v2_cpu_bytes(st, bytes->_res, begin + a.offset, end);
        else if (NMV2Buffer *b = t->vertexBuffers[a.slot]) to.memory = nm_v2_cpu_bytes(st, b->_res, begin + a.offset, end);
        d.attributes.push_back(to);
    }

    nm_tess::State state = p->_state;
    if (!draw.indexed) state.control_point_index_bytes = 0u;
    nm_tess::Plan plan;
    if (!nm_tess::make_plan(state, d, &plan)) return fail(@"a patch draw that needs too much memory");
    if (plan.runs.empty()) return;  // every patch is discarded

    // One buffer for all: points, instances, records, indices.
    size_t points = 0u, indices = 0u;
    std::vector<std::pair<size_t, size_t>> first;  // of each mesh: point, index
    for (const nm_tess::Mesh &m : plan.meshes) {
        first.push_back({points, indices});
        points += m.points.size() / 3u;
        indices += m.indices.size();
    }
    const size_t instancesAt = points * 3u * sizeof(float);
    const size_t recordsAt = (instancesAt + plan.instances.size() * sizeof(NmPatchInstance) + 15u) & ~(size_t)15u;
    const size_t indicesAt = recordsAt + plan.records.size() * sizeof(uint32_t);
    const size_t length = indicesAt + indices * sizeof(uint16_t);
    NMV2Buffer *made = nm_v2_as_buffer([cb->_device newBufferWithLength:length options:MTLResourceStorageModeShared]);
    uint8_t *const to = made ? (uint8_t *)made->_res.cpu_ptr : nullptr;
    if (!to) return fail(@"no memory for a patch draw");
    plan.bind(made.gpuAddress + recordsAt);
    for (size_t i = 0; i < plan.meshes.size(); ++i) {
        const nm_tess::Mesh &m = plan.meshes[i];
        memcpy(to + first[i].first * 3u * sizeof(float), m.points.data(), m.points.size() * sizeof(float));
        memcpy(to + indicesAt + first[i].second * sizeof(uint16_t), m.indices.data(), m.indices.size() * sizeof(uint16_t));
    }
    memcpy(to + instancesAt, plan.instances.data(), plan.instances.size() * sizeof(NmPatchInstance));
    if (!plan.records.empty()) memcpy(to + recordsAt, plan.records.data(), plan.records.size() * sizeof(uint32_t));
    nm_v2_resource_mark_cpu_written(st->_dev, made->_res.token_id, made->_res.token_generation, made->_res.token_kind,
                                    made->_res.token_flags);

    const NMV2SavedSlot pointSlot = nm_v2_vertex_slot(enc, p->_pointSlot), instanceSlot = nm_v2_vertex_slot(enc, p->_instanceSlot);
    [enc setVertexBuffer:made offset:0u atIndex:p->_pointSlot];
    [enc setVertexBuffer:made offset:instancesAt atIndex:p->_instanceSlot];
    for (const nm_tess::Run &run : plan.runs) {
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:plan.meshes[run.mesh].indices.size()
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:made
                 indexBufferOffset:indicesAt + first[run.mesh].second * sizeof(uint16_t)
                     instanceCount:run.instances
                        baseVertex:(NSInteger)first[run.mesh].first
                      baseInstance:run.first_instance];
    }
    if (enc->_pendingIndexedDrawCount > 0u) (void)[enc _flushPendingIndexedDraws];
    nm_v2_set_vertex_slot(enc, p->_pointSlot, pointSlot);
    nm_v2_set_vertex_slot(enc, p->_instanceSlot, instanceSlot);
}

// ---- Encoders

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@interface NMV2RenderCommandEncoder (Tessellation)
@end
@implementation NMV2RenderCommandEncoder (Tessellation)
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride {
    NMV2Buffer *b = nm_v2_as_buffer(buffer);
    if (b && _cmdBuf) nm_v2_cb_retain_fast(_cmdBuf, b);
    _patchFactors.buffer = b;
    _patchFactors.offset = offset;
    _patchFactors.instance_stride = instanceStride;
}
- (void)setTessellationFactorScale:(float)scale { _patchFactors.scale = scale; }
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
            patchStart:(NSUInteger)patchStart
            patchCount:(NSUInteger)patchCount
      patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    NMV2PatchDraw d{};
    d.control_points = numberOfPatchControlPoints;
    d.patch_indices = patchIndexBuffer;
    d.patch_indices_offset = patchIndexBufferOffset;
    d.arguments = {(uint32_t)patchCount, (uint32_t)instanceCount, (uint32_t)patchStart, (uint32_t)baseInstance};
    nm_v2_draw_patches(self, _patchFactors, d);
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
      patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!indirectBuffer) return;
    NMV2PatchDraw d{};
    d.control_points = numberOfPatchControlPoints;
    d.patch_indices = patchIndexBuffer;
    d.patch_indices_offset = patchIndexBufferOffset;
    d.indirect = indirectBuffer;
    d.indirect_offset = indirectBufferOffset;
    nm_v2_draw_patches(self, _patchFactors, d);
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                   patchStart:(NSUInteger)patchStart
                   patchCount:(NSUInteger)patchCount
             patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
       patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                 baseInstance:(NSUInteger)baseInstance {
    NMV2PatchDraw d{};
    d.control_points = numberOfPatchControlPoints;
    d.patch_indices = patchIndexBuffer;
    d.patch_indices_offset = patchIndexBufferOffset;
    d.indexed = YES;
    d.control_point_indices = controlPointIndexBuffer;
    d.control_point_indices_offset = controlPointIndexBufferOffset;
    d.arguments = {(uint32_t)patchCount, (uint32_t)instanceCount, (uint32_t)patchStart, (uint32_t)baseInstance};
    nm_v2_draw_patches(self, _patchFactors, d);
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
             patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
       patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!indirectBuffer) return;
    NMV2PatchDraw d{};
    d.control_points = numberOfPatchControlPoints;
    d.patch_indices = patchIndexBuffer;
    d.patch_indices_offset = patchIndexBufferOffset;
    d.indexed = YES;
    d.control_point_indices = controlPointIndexBuffer;
    d.control_point_indices_offset = controlPointIndexBufferOffset;
    d.indirect = indirectBuffer;
    d.indirect_offset = indirectBufferOffset;
    nm_v2_draw_patches(self, _patchFactors, d);
}
@end

// The recorded form: the blocks keep the buffers.
@interface NMV2DeferredRenderCommandEncoder (Tessellation)
@end
@implementation NMV2DeferredRenderCommandEncoder (Tessellation)
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setTessellationFactorBuffer:buffer offset:offset instanceStride:instanceStride]; }];
}
- (void)setTessellationFactorScale:(float)scale {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setTessellationFactorScale:scale]; }];
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
            patchStart:(NSUInteger)patchStart
            patchCount:(NSUInteger)patchCount
      patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (!_ended && nm_v2_tess_on()) _waitsForGpu = YES;
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawPatches:numberOfPatchControlPoints
                        patchStart:patchStart
                        patchCount:patchCount
                  patchIndexBuffer:patchIndexBuffer
            patchIndexBufferOffset:patchIndexBufferOffset
                     instanceCount:instanceCount
                      baseInstance:baseInstance];
    }];
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
      patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_ended && nm_v2_tess_on()) _waitsForGpu = YES;
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawPatches:numberOfPatchControlPoints
                  patchIndexBuffer:patchIndexBuffer
            patchIndexBufferOffset:patchIndexBufferOffset
                    indirectBuffer:indirectBuffer
              indirectBufferOffset:indirectBufferOffset];
    }];
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                   patchStart:(NSUInteger)patchStart
                   patchCount:(NSUInteger)patchCount
             patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
       patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                 baseInstance:(NSUInteger)baseInstance {
    if (!_ended && nm_v2_tess_on()) _waitsForGpu = YES;
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawIndexedPatches:numberOfPatchControlPoints
                               patchStart:patchStart
                               patchCount:patchCount
                         patchIndexBuffer:patchIndexBuffer
                   patchIndexBufferOffset:patchIndexBufferOffset
                  controlPointIndexBuffer:controlPointIndexBuffer
            controlPointIndexBufferOffset:controlPointIndexBufferOffset
                            instanceCount:instanceCount
                             baseInstance:baseInstance];
    }];
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
             patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
       patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_ended && nm_v2_tess_on()) _waitsForGpu = YES;
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawIndexedPatches:numberOfPatchControlPoints
                         patchIndexBuffer:patchIndexBuffer
                   patchIndexBufferOffset:patchIndexBufferOffset
                  controlPointIndexBuffer:controlPointIndexBuffer
            controlPointIndexBufferOffset:controlPointIndexBufferOffset
                           indirectBuffer:indirectBuffer
                     indirectBufferOffset:indirectBufferOffset];
    }];
}
@end
#pragma clang diagnostic pop

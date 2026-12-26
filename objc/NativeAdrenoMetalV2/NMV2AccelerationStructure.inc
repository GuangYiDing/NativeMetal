// SPDX-License-Identifier: MIT
// Part of NativeAdrenoMetalV2.mm: see NMV2AccelerationStructure.h.

@implementation NMV2AccelerationStructure
@synthesize label = _label;
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalAccelerationStructure"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _size; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_store.gpuAddress}; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModePrivate; }
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (NSUInteger)allocatedSize { return _store.allocatedSize; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    (void)state;
    return MTLPurgeableStateNonVolatile;
}
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token { return [_store setOwnerWithIdentity:task_id_token]; }
@end

static NMV2AccelerationStructure *nm_v2_as_accel(id obj) {
    return [obj isKindOfClass:[NMV2AccelerationStructure class]] ? (NMV2AccelerationStructure *)obj : nil;
}

static void nm_v2_rt_error(NMV2CommandBuffer *cb, NSString *text) {
    nm_v2_oslog_err("ray tracing: %s", text.UTF8String);
    if (!cb) return;
    NMV2_LOCK(cb) {
        if (!cb->_error) cb->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, [@"ray tracing: " stringByAppendingString:text]);
    }
}

// What a descriptor says at the time of the call; the program may change it afterwards. Only the contents of the buffers are read
// when the structure is built.
struct NMV2RayGeometry {
    NmAccelGeometry geometry;  // without the pointers
    NMV2Buffer *vertices = nil, *indices = nil, *matrix = nil;
    uint64_t verticesAt = 0, indicesAt = 0, matrixAt = 0;
};

// nil, or why this cannot be built.
static NSString *nm_v2_rt_read_descriptor(MTLAccelerationStructureDescriptor *descriptor, std::vector<NMV2RayGeometry> *out,
                                          uint64_t *triangles) {
    *triangles = 0u;
    if (![descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) return @"only primitive acceleration structures";
    MTLPrimitiveAccelerationStructureDescriptor *all = (MTLPrimitiveAccelerationStructureDescriptor *)descriptor;
    if (all.motionKeyframeCount > 1u) return @"no motion";
    for (MTLAccelerationStructureGeometryDescriptor *one in all.geometryDescriptors) {
        if (![one isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]]) return @"only geometries of triangles";
        MTLAccelerationStructureTriangleGeometryDescriptor *d = (MTLAccelerationStructureTriangleGeometryDescriptor *)one;
        NMV2RayGeometry g;
        g.geometry.triangles = d.triangleCount;
        g.geometry.opaque = d.opaque;
        g.geometry.format = (uint32_t)d.vertexFormat;
        g.geometry.stride = d.vertexStride;
        g.geometry.index32 = d.indexType == MTLIndexTypeUInt32;
        g.geometry.row_major = d.transformationMatrixLayout == MTLMatrixLayoutRowMajor;
        g.vertices = nm_v2_as_buffer(d.vertexBuffer);
        g.indices = nm_v2_as_buffer(d.indexBuffer);
        g.matrix = nm_v2_as_buffer(d.transformationMatrixBuffer);
        g.verticesAt = d.vertexBufferOffset;
        g.indicesAt = d.indexBufferOffset;
        g.matrixAt = d.transformationMatrixBufferOffset;
        if (d.triangleCount > kNmAccelMaxTriangles - *triangles) return @"too many triangles";
        *triangles += d.triangleCount;
        out->push_back(g);
    }
    return nil;
}

static MTLAccelerationStructureSizes nm_v2_rt_sizes(MTLAccelerationStructureDescriptor *descriptor) {
    MTLAccelerationStructureSizes sizes{};
    if (!nm_v2_rt_on() || !descriptor) return sizes;
    std::vector<NMV2RayGeometry> geometries;
    uint64_t triangles = 0;
    if (NSString *why = nm_v2_rt_read_descriptor(descriptor, &geometries, &triangles)) {
        nm_v2_rt_error(nil, why);
        return sizes;
    }
    sizes.accelerationStructureSize = nm_accel_max_bytes(triangles);
    sizes.buildScratchBufferSize = sizes.refitScratchBufferSize = 256u;  // unused; no buffer can have the length 0
    return sizes;
}

static NMV2AccelerationStructure *nm_v2_rt_create(id<MTLDevice> device, NSUInteger size) {
    if (!nm_v2_rt_on() || size == 0u) return nil;
    const NSUInteger length = std::max<NSUInteger>(size, sizeof(NmAccelHeader));
    NMV2Buffer *store = nm_v2_as_buffer([device newBufferWithLength:length options:MTLResourceStorageModeShared]);
    NMV2DeviceState *st = store ? nm_v2_state(device) : nil;
    if (!st || !store->_res.cpu_ptr || store.gpuAddress % NM_ACCEL_NODE_BYTES) return nil;
    memset(store->_res.cpu_ptr, 0, sizeof(NmAccelHeader));  // no ray hits it before it is built
    nm_v2_resource_mark_cpu_written(st->_dev, store->_res.token_id, store->_res.token_generation, store->_res.token_kind,
                                    store->_res.token_flags);
    NMV2AccelerationStructure *made = [[NMV2AccelerationStructure alloc] init];
    made->_device = device;
    made->_store = store;
    made->_size = size;
    return made;
}

// When the GPU has finished what comes before the build.
static NSString *nm_v2_rt_build(NMV2DeviceState *st, NMV2Buffer *store, const std::vector<NMV2RayGeometry> &geometries) {
    std::vector<NmAccelTriangle> triangles;
    for (size_t i = 0; i < geometries.size(); ++i) {
        const NMV2RayGeometry &from = geometries[i];
        const auto view = [&](NMV2Buffer *b, uint64_t offset, const uint8_t *&bytes, uint64_t &count) {
            if (!b) return;
            const nm_tess::Bytes there = nm_v2_cpu_bytes(st, b->_res, offset, b->_length);
            bytes = there.data;
            count = there.size;
        };
        NmAccelGeometry g = from.geometry;
        view(from.vertices, from.verticesAt, g.vertices, g.vertex_bytes);
        view(from.indices, from.indicesAt, g.indices, g.index_bytes);
        view(from.matrix, from.matrixAt, g.matrix, g.matrix_bytes);
        if (g.triangles && !g.vertices) return @"no vertices at this place of the vertex buffer";
        if (from.indices && !g.indices) return @"no indices at this place of the index buffer";
        if (from.matrix && !g.matrix) return @"no matrix at this place of its buffer";
        if (!nm_accel_read(g, (uint32_t)i, &triangles)) return @"a vertex format without positions, or no matrix at this place";
    }
    if (!nm_accel_build(triangles, store->_res.cpu_ptr, store->_length, store.gpuAddress)) return @"the acceleration structure is too small";
    nm_v2_resource_mark_cpu_written(st->_dev, store->_res.token_id, store->_res.token_generation, store->_res.token_kind,
                                    store->_res.token_flags);
    return nil;
}

@interface NMV2AccelerationStructureCommandEncoder : NMV2Object <MTLAccelerationStructureCommandEncoder> {
@public
    NMV2CommandBuffer *_cmdBuf;
    BOOL _countedOpen;  // T1 R3a: until -endEncoding
}
@end
@implementation NMV2AccelerationStructureCommandEncoder
@synthesize label = _label;
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalAccelerationStructureCommandEncoder"; }
- (id<MTLDevice>)device { return _cmdBuf ? _cmdBuf->_device : nil; }
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)endEncoding {
    if (!_countedOpen) return;
    _countedOpen = NO;
    [_cmdBuf _t1EncoderEnded:NO];
}
- (void)dealloc {
    [self endEncoding];
}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    (void)scratchBuffer; (void)scratchBufferOffset;
    NMV2AccelerationStructure *to = nm_v2_as_accel(accelerationStructure);
    if (!_cmdBuf) return;
    if (!to) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure to build");
    std::vector<NMV2RayGeometry> geometries;
    uint64_t triangles = 0;
    if (NSString *why = nm_v2_rt_read_descriptor(descriptor, &geometries, &triangles)) return nm_v2_rt_error(_cmdBuf, why);
    NMV2Buffer *store = to->_store;
    nm_v2_cb_retain_fast(_cmdBuf, store);
    [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_buffer_root_token(store)
                                   iosurfaceId:0u
                                         block:^BOOL(NMV2DeviceState *st, uint64_t selfLeaseId, NSError **outErr) {
        (void)selfLeaseId;
        NSString *why = st && st->_dev ? nm_v2_rt_build(st, store, geometries) : @"no device";
        if (!why) return YES;
        nm_v2_oslog_err("ray tracing: %s", why.UTF8String);
        if (outErr) *outErr = nm_make_error(NM_V2_ERR_INVALID_ARG, [@"ray tracing: " stringByAppendingString:why]);
        return NO;
    }];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; (void)scratchBufferOffset;
    nm_v2_rt_error(_cmdBuf, @"no refitting");
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; (void)scratchBufferOffset;
    (void)options;
    nm_v2_rt_error(_cmdBuf, @"no refitting");
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
    nm_v2_rt_error(_cmdBuf, @"no copies of acceleration structures");
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset {
    (void)accelerationStructure; (void)buffer; (void)offset;
    nm_v2_rt_error(_cmdBuf, @"no compaction");
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset
                                   sizeDataType:(MTLDataType)sizeDataType {
    (void)accelerationStructure; (void)buffer; (void)offset; (void)sizeDataType;
    nm_v2_rt_error(_cmdBuf, @"no compaction");
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
    nm_v2_rt_error(_cmdBuf, @"no compaction");
}
// A build waits for everything before it and everything behind it waits for the build: there is nothing left to declare.
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages {
    (void)afterQueueStages; (void)beforeStages;
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResources:(const id<MTLResource> [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    (void)resources; (void)count; (void)usage;
}
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeaps:(const id<MTLHeap> [])heaps count:(NSUInteger)count { (void)heaps; (void)count; }
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier {
    (void)sampleBuffer; (void)sampleIndex; (void)barrier;
    NM_V2_NOTE_UNSUPPORTED("");
}
@end

// The classes themselves have none of these: without the switch no program can have a structure to call them with.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@interface NMV2CommandBuffer (AccelerationStructure)
@end
@implementation NMV2CommandBuffer (AccelerationStructure)
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder {
    if (!nm_v2_rt_on()) {
        NM_V2_NOTE_UNSUPPORTED("");
        return nil;
    }
    NMV2AccelerationStructureCommandEncoder *enc = [[NMV2AccelerationStructureCommandEncoder alloc] init];
    enc->_cmdBuf = self;
    if (nm_v2_commit_wait_on()) {
        enc->_countedOpen = YES;
        [self _t1EncoderBegan:NO];
    }
    return enc;
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:(MTLAccelerationStructurePassDescriptor *)descriptor {
    (void)descriptor;  // only counters
    return [self accelerationStructureCommandEncoder];
}
@end

@interface NMV2ComputeCommandEncoder (AccelerationStructure)
@end
@implementation NMV2ComputeCommandEncoder (AccelerationStructure)
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    NMV2AccelerationStructure *from = nm_v2_as_accel(accelerationStructure);
    if (accelerationStructure && !from) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure of this device");
    [self setBuffer:from ? from->_store : nil offset:0u atIndex:bufferIndex];
}
@end
#pragma clang diagnostic pop

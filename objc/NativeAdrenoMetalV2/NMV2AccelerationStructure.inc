// SPDX-License-Identifier: MIT
// Part of NativeAdrenoMetalV2.mm: see NMV2AccelerationStructure.h.

// The structures that there are by their gpuResourceID, for descriptors of instances that name them so
struct NMV2RayHandles {
    std::mutex mutex;
    std::unordered_map<uint64_t, __unsafe_unretained NMV2Buffer *> stores;  // Each leaves in the dealloc of its owner
};
static NMV2RayHandles &nm_v2_rt_handles() {
    static NMV2RayHandles *const all = new NMV2RayHandles;
    return *all;
}
static NMV2Buffer *nm_v2_rt_store_of_handle(uint64_t handle) {
    std::lock_guard<std::mutex> lock(nm_v2_rt_handles().mutex);
    const auto it = nm_v2_rt_handles().stores.find(handle);
    return it == nm_v2_rt_handles().stores.end() ? nil : it->second;
}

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
- (void)dealloc {
    if (!_store) return;
    std::lock_guard<std::mutex> lock(nm_v2_rt_handles().mutex);
    nm_v2_rt_handles().stores.erase(_store.gpuAddress);
}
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

// A structure of instances keeps the memory of those that it has instances of: whoever holds its own memory, such as a command buffer
// that uses it, holds theirs too. `keeper` holds what it had so far, which the GPU may still be reading.
static const char nm_v2_rt_kept_key = 0;
static NSArray *nm_v2_rt_kept(NMV2Buffer *store) { return objc_getAssociatedObject(store, &nm_v2_rt_kept_key); }
static void nm_v2_rt_keep(NMV2Buffer *store, NSArray *parts, NMV2CommandBuffer *keeper) {
    NSArray *before = nm_v2_rt_kept(store);
    if (before) nm_v2_cb_retain_fast(keeper, before);
    if (before != parts) objc_setAssociatedObject(store, &nm_v2_rt_kept_key, parts, OBJC_ASSOCIATION_RETAIN);
}

// What a descriptor says at the time of the call; the program may change it afterwards. Only the contents of the buffers are read
// when the structure is built.
struct NMV2RayGeometry {
    NmAccelGeometry geometry;  // without the pointers
    NMV2Buffer *vertices = nil, *indices = nil, *matrix = nil;
    uint64_t verticesAt = 0, indicesAt = 0, matrixAt = 0;
};
struct NMV2RayInput {
    std::vector<NMV2RayGeometry> geometries;
    uint64_t count = 0;  // of primitives, or at most of instances
    // Of instances
    bool instances = false, byHandle = false, hasUserId = false, rowMajor = false, wideMasks = false;
    NMV2Buffer *descriptors = nil, *countBuffer = nil;
    uint64_t descriptorsAt = 0, stride = 0, countAt = 0;
    NSArray *parts = nil;  // The memory of the structures that the descriptors give a number of; NSNull for none
};

// nil, or why this cannot be built.
static NSString *nm_v2_rt_read_descriptor(MTLAccelerationStructureDescriptor *descriptor, NMV2RayInput &out) {
    // The same for both kinds of descriptors of instances
    const auto instances = [&](auto *d, uint64_t count) -> NSString * {
        out.instances = true;
        out.count = count;
        if (count > kNmAccelMaxPrimitives) return @"too many instances";
        switch (d.instanceDescriptorType) {
            case MTLAccelerationStructureInstanceDescriptorTypeDefault: out.stride = sizeof(MTLAccelerationStructureInstanceDescriptor); break;
            case MTLAccelerationStructureInstanceDescriptorTypeUserID:
                out.stride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
                out.hasUserId = true;
                break;
            case MTLAccelerationStructureInstanceDescriptorTypeIndirect:
                out.stride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
                out.byHandle = true;
                break;
            default: return @"no motion";
        }
        if (d.instanceDescriptorStride) out.stride = d.instanceDescriptorStride;
        out.descriptors = nm_v2_as_buffer(d.instanceDescriptorBuffer);
        out.descriptorsAt = d.instanceDescriptorBufferOffset;
        out.rowMajor = d.instanceTransformationMatrixLayout == MTLMatrixLayoutRowMajor;
        out.wideMasks = (d.usage & MTLAccelerationStructureUsageExtendedLimits) != 0u;
        return nil;
    };
    if ([descriptor isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        MTLInstanceAccelerationStructureDescriptor *d = (MTLInstanceAccelerationStructureDescriptor *)descriptor;
        NSMutableArray *parts = [NSMutableArray array];
        for (id one in d.instancedAccelerationStructures) {
            NMV2AccelerationStructure *part = nm_v2_as_accel(one);
            [parts addObject:part ? (id)part->_store : (id)[NSNull null]];
        }
        out.parts = parts;
        return instances(d, d.instanceCount);
    }
    if ([descriptor isKindOfClass:[MTLIndirectInstanceAccelerationStructureDescriptor class]]) {
        MTLIndirectInstanceAccelerationStructureDescriptor *d = (MTLIndirectInstanceAccelerationStructureDescriptor *)descriptor;
        out.countBuffer = nm_v2_as_buffer(d.instanceCountBuffer);
        out.countAt = d.instanceCountBufferOffset;
        NSString *why = instances(d, d.maxInstanceCount);
        return why || out.byHandle ? why : @"a descriptor type without handles";
    }
    if (![descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) return @"no such kind of acceleration structure";
    MTLPrimitiveAccelerationStructureDescriptor *all = (MTLPrimitiveAccelerationStructureDescriptor *)descriptor;
    if (all.motionKeyframeCount > 1u) return @"no motion";
    for (MTLAccelerationStructureGeometryDescriptor *one in all.geometryDescriptors) {
        NMV2RayGeometry g;
        g.geometry.opaque = one.opaque;
        g.geometry.table_offset = (uint32_t)one.intersectionFunctionTableOffset;
        if ([one isKindOfClass:[MTLAccelerationStructureBoundingBoxGeometryDescriptor class]]) {
            MTLAccelerationStructureBoundingBoxGeometryDescriptor *d = (MTLAccelerationStructureBoundingBoxGeometryDescriptor *)one;
            g.geometry.boxes = true;
            g.geometry.count = d.boundingBoxCount;
            g.geometry.stride = d.boundingBoxStride;
            g.vertices = nm_v2_as_buffer(d.boundingBoxBuffer);
            g.verticesAt = d.boundingBoxBufferOffset;
        } else if ([one isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]]) {
            MTLAccelerationStructureTriangleGeometryDescriptor *d = (MTLAccelerationStructureTriangleGeometryDescriptor *)one;
            g.geometry.count = d.triangleCount;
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
        } else {
            return @"only geometries of triangles and bounding boxes, without motion";
        }
        if (g.geometry.count > kNmAccelMaxPrimitives - out.count) return @"too many primitives";
        out.count += g.geometry.count;
        out.geometries.push_back(g);
    }
    return nil;
}

static MTLAccelerationStructureSizes nm_v2_rt_sizes(MTLAccelerationStructureDescriptor *descriptor) {
    MTLAccelerationStructureSizes sizes{};
    if (!nm_v2_rt_on() || !descriptor) return sizes;
    NMV2RayInput input;
    if (NSString *why = nm_v2_rt_read_descriptor(descriptor, input)) {
        nm_v2_rt_error(nil, why);
        return sizes;
    }
    sizes.accelerationStructureSize = input.instances ? nm_accel_max_bytes_of_instances(input.count) : nm_accel_max_bytes(input.count);
    sizes.buildScratchBufferSize = sizes.refitScratchBufferSize = 256u;  // unused; no buffer can have the length 0
    return sizes;
}

static void nm_v2_rt_mark_written(NMV2DeviceState *st, NMV2Buffer *b) {
    nm_v2_resource_mark_cpu_written(st->_dev, b->_res.token_id, b->_res.token_generation, b->_res.token_kind, b->_res.token_flags);
}

static NMV2AccelerationStructure *nm_v2_rt_create(id<MTLDevice> device, NSUInteger size) {
    if (!nm_v2_rt_on() || size == 0u) return nil;
    const NSUInteger length = std::max<NSUInteger>(size, sizeof(NmAccelHeader));
    NMV2Buffer *store = nm_v2_as_buffer([device newBufferWithLength:length options:MTLResourceStorageModeShared]);
    NMV2DeviceState *st = store ? nm_v2_state(device) : nil;
    if (!st || !store->_res.cpu_ptr || store.gpuAddress % NM_ACCEL_NODE_BYTES) return nil;
    memset(store->_res.cpu_ptr, 0, sizeof(NmAccelHeader));  // no ray hits it before it is built
    nm_v2_rt_mark_written(st, store);
    NMV2AccelerationStructure *made = [[NMV2AccelerationStructure alloc] init];
    made->_device = device;
    made->_store = store;
    made->_size = size;
    std::lock_guard<std::mutex> lock(nm_v2_rt_handles().mutex);
    nm_v2_rt_handles().stores[store.gpuAddress] = store;
    return made;
}

// What follows runs when the GPU has finished what comes before the build. Each returns nil, or why it failed.

static NSString *nm_v2_rt_read_instances(NMV2DeviceState *st, const NMV2RayInput &input, std::vector<NmAccelInstanceOf> *out) {
    uint64_t count = input.count;
    if (input.countBuffer) {
        const nm_tess::Bytes there = nm_v2_cpu_bytes(st, input.countBuffer->_res, input.countAt, input.countBuffer->_length);
        uint32_t wanted = 0;
        if (there.size < 4u) return @"no number of instances at this place of its buffer";
        memcpy(&wanted, there.data, 4u);
        count = std::min<uint64_t>(count, wanted);
    }
    if (!count) return nil;
    const nm_tess::Bytes there = input.descriptors ? nm_v2_cpu_bytes(st, input.descriptors->_res, input.descriptorsAt, input.descriptors->_length) : nm_tess::Bytes{};
    const uint64_t size = input.byHandle ? sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) : input.hasUserId ? sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)
                                                                                                                       : sizeof(MTLAccelerationStructureInstanceDescriptor);
    if (there.size < size || (count - 1u) > (there.size - size) / input.stride) return @"fewer descriptors of instances than there should be";
    out->reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
        // All three begin like the simplest one, up to the place where the structure is
        MTLAccelerationStructureUserIDInstanceDescriptor d{};
        const uint8_t *const at = there.data + i * input.stride;
        memcpy(&d, at, input.hasUserId ? sizeof(d) : sizeof(MTLAccelerationStructureInstanceDescriptor));
        NmAccelInstanceOf one{};
        nm_accel_read_matrix(at, input.rowMajor, one.object_to_world);
        one.options = d.options;
        one.mask = d.mask;
        one.table_offset = d.intersectionFunctionTableOffset;
        one.user_id = d.userID;
        NMV2Buffer *part = nil;
        if (input.byHandle) {
            MTLIndirectAccelerationStructureInstanceDescriptor by{};
            memcpy(&by, at, sizeof(by));
            one.user_id = by.userID;
            part = nm_v2_rt_store_of_handle(by.accelerationStructureID._impl);
            if (!part && by.accelerationStructureID._impl) return @"a descriptor of an instance has a handle of no acceleration structure";
        } else if (d.accelerationStructureIndex < input.parts.count) {
            part = nm_v2_as_buffer(input.parts[d.accelerationStructureIndex]);
        }
        one.structure = part ? part->_res.cpu_ptr : nullptr;  // The CPU has written it, so it sees it as it is; it lives as long as its owner
        if (one.structure && nm_accel::read_header(one.structure).flags & NM_ACCEL_OF_INSTANCES) return @"no instances of instances";
        out->push_back(one);
    }
    return nil;
}

static NSString *nm_v2_rt_read_primitives(NMV2DeviceState *st, const NMV2RayInput &input, std::vector<NmAccelPrimitive> *out) {
    for (size_t i = 0; i < input.geometries.size(); ++i) {
        const NMV2RayGeometry &from = input.geometries[i];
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
        if (g.count && !g.vertices) return @"nothing at this place of the buffer of vertices or bounding boxes";
        if (from.indices && !g.indices) return @"no indices at this place of the index buffer";
        if (from.matrix && !g.matrix) return @"no matrix at this place of its buffer";
        if (!nm_accel_read(g, (uint32_t)i, out)) return @"a vertex format without positions, or no matrix at this place";
    }
    return nil;
}

static NSString *nm_v2_rt_build(NMV2DeviceState *st, NMV2Buffer *store, const NMV2RayInput &input, bool refit) {
    void *const memory = store->_res.cpu_ptr;
    std::vector<NmAccelInstanceOf> instances;
    std::vector<NmAccelPrimitive> primitives;
    if (NSString *why = input.instances ? nm_v2_rt_read_instances(st, input, &instances) : nm_v2_rt_read_primitives(st, input, &primitives)) return why;
    if (refit) {
        if (input.instances ? !nm_accel_refit_instances(instances, memory) : !nm_accel_refit(primitives, memory)) return @"refitting with something else than the structure was built from";
    } else if (!(input.instances ? nm_accel_build_instances(instances, input.wideMasks, memory, store->_length, store.gpuAddress)
                                 : nm_accel_build(primitives, memory, store->_length, store.gpuAddress))) {
        return @"the acceleration structure is too small";
    }
    nm_v2_rt_mark_written(st, store);
    return nil;
}

static NSString *nm_v2_rt_copy(NMV2DeviceState *st, NMV2Buffer *from, NMV2Buffer *to) {
    if (!nm_accel_copy(from->_res.cpu_ptr, to->_res.cpu_ptr, to->_length, to.gpuAddress)) return @"the acceleration structure is too small for a copy";
    nm_v2_rt_mark_written(st, to);
    return nil;
}

static NSString *nm_v2_rt_write_size(NMV2DeviceState *st, NMV2Buffer *of, NMV2Buffer *to, uint64_t offset, uint32_t bytes) {
    const uint64_t size = std::max<uint64_t>(nm_accel::read_header(of->_res.cpu_ptr).compacted_size, sizeof(NmAccelHeader));
    if (nm_v2_cpu_bytes(st, to->_res, offset, to->_length).size < bytes) return @"no memory for the compacted size at this place";
    memcpy((uint8_t *)to->_res.cpu_ptr + offset, &size, bytes);
    nm_v2_resource_mark_cpu_written_range(st->_dev, to->_res.token_id, to->_res.token_generation, to->_res.token_kind, to->_res.token_flags, offset, bytes);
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
// Does `work` when the GPU has finished what the command buffer has so far; it writes to `to`.
- (void)_later:(NSString * (^)(NMV2DeviceState *st))work writes:(NMV2Buffer *)to {
    nm_v2_cb_retain_fast(_cmdBuf, to);
    [_cmdBuf _appendDeferredCpuBlitToRootToken:nm_v2_buffer_root_token(to)
                                   iosurfaceId:0u
                                         block:^BOOL(NMV2DeviceState *st, uint64_t selfLeaseId, NSError **outErr) {
        (void)selfLeaseId;
        NSString *why = st && st->_dev ? work(st) : @"no device";
        if (!why) return YES;
        nm_v2_oslog_err("ray tracing: %s", why.UTF8String);
        if (outErr) *outErr = nm_make_error(NM_V2_ERR_INVALID_ARG, [@"ray tracing: " stringByAppendingString:why]);
        return NO;
    }];
}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    (void)scratchBuffer; (void)scratchBufferOffset;
    NMV2AccelerationStructure *to = nm_v2_as_accel(accelerationStructure);
    if (!_cmdBuf) return;
    if (!to) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure to build");
    NMV2RayInput input;
    if (NSString *why = nm_v2_rt_read_descriptor(descriptor, input)) return nm_v2_rt_error(_cmdBuf, why);
    NMV2Buffer *store = to->_store;
    nm_v2_rt_keep(store, input.parts, _cmdBuf);
    [self _later:^(NMV2DeviceState *st) { return nm_v2_rt_build(st, store, input, false); } writes:store];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    [self refitAccelerationStructure:sourceAccelerationStructure
                          descriptor:descriptor
                         destination:destinationAccelerationStructure
                       scratchBuffer:scratchBuffer
                 scratchBufferOffset:scratchBufferOffset
                             options:MTLAccelerationStructureRefitOptionVertexData];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)scratchBuffer; (void)scratchBufferOffset;
    NMV2AccelerationStructure *from = nm_v2_as_accel(sourceAccelerationStructure);
    NMV2AccelerationStructure *to = destinationAccelerationStructure ? nm_v2_as_accel(destinationAccelerationStructure) : from;
    if (!_cmdBuf) return;
    if (!from || !to) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure to refit");
    NMV2RayInput input;
    if (NSString *why = nm_v2_rt_read_descriptor(descriptor, input)) return nm_v2_rt_error(_cmdBuf, why);
    // Without this option only the data of the primitives change, of which there are none
    const bool moves = (options & MTLAccelerationStructureRefitOptionVertexData) != 0u;
    NMV2Buffer *source = from->_store, *store = to->_store;
    nm_v2_rt_keep(store, input.parts, _cmdBuf);
    [self _later:^NSString *(NMV2DeviceState *st) {
        NSString *why = source == store ? nil : nm_v2_rt_copy(st, source, store);
        return why || !moves ? why : nm_v2_rt_build(st, store, input, true);
    } writes:store];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    NMV2AccelerationStructure *from = nm_v2_as_accel(sourceAccelerationStructure), *to = nm_v2_as_accel(destinationAccelerationStructure);
    if (!_cmdBuf || from == to) return;
    if (!from || !to) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure to copy");
    NMV2Buffer *source = from->_store, *store = to->_store;
    nm_v2_rt_keep(store, nm_v2_rt_kept(source), _cmdBuf);
    [self _later:^(NMV2DeviceState *st) { return nm_v2_rt_copy(st, source, store); } writes:store];
}
// A structure has nothing in it that could be left out, but its size was asked for before anyone knew how many nodes it needs.
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    [self copyAccelerationStructure:sourceAccelerationStructure toAccelerationStructure:destinationAccelerationStructure];
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset {
    [self writeCompactedAccelerationStructureSize:accelerationStructure toBuffer:buffer offset:offset sizeDataType:MTLDataTypeUInt];
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset
                                   sizeDataType:(MTLDataType)sizeDataType {
    NMV2AccelerationStructure *from = nm_v2_as_accel(accelerationStructure);
    NMV2Buffer *to = nm_v2_as_buffer(buffer);
    if (!_cmdBuf) return;
    if (!from || !to) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure or no buffer for its size");
    if (sizeDataType != MTLDataTypeUInt && sizeDataType != MTLDataTypeULong) return nm_v2_rt_error(_cmdBuf, @"a size is a uint or a ulong");
    const uint32_t bytes = sizeDataType == MTLDataTypeULong ? 8u : 4u;
    NMV2Buffer *source = from->_store;
    [self _later:^(NMV2DeviceState *st) { return nm_v2_rt_write_size(st, source, to, offset, bytes); } writes:to];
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

// What to bind in the place of a structure: its memory
static NMV2Buffer *nm_v2_rt_argument(NMV2CommandBuffer *cb, id<MTLAccelerationStructure> structure) {
    NMV2AccelerationStructure *from = nm_v2_as_accel(structure);
    if (structure && !from) nm_v2_rt_error(cb, @"no acceleration structure of this device");
    return from ? from->_store : nil;
}

// ---- Tables of intersection functions

@implementation NMV2IntersectionFunctionTable
@synthesize label = _label;
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalIntersectionFunctionTable"; }
- (id<MTLDevice>)device { return _device; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_store.gpuAddress}; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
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
- (void)_write:(const void *)bytes size:(uint32_t)size at:(uint64_t)offset {
    NMV2DeviceState *st = nm_v2_state(_device);
    if (!st) return;
    memcpy((uint8_t *)_store->_res.cpu_ptr + offset, bytes, size);
    nm_v2_resource_mark_cpu_written_range(st->_dev, _store->_res.token_id, _store->_res.token_generation, _store->_res.token_kind, _store->_res.token_flags, offset, size);
}
- (void)_setNumber:(uint32_t)number atIndex:(NSUInteger)index {
    if (index >= _count) return nm_v2_rt_error(nil, @"no such place in a table of intersection functions");
    [self _write:&number size:4u at:sizeof(NmAccelTable) + index * 4u];
}
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    NMV2FunctionHandle *handle = [(id)function isKindOfClass:[NMV2FunctionHandle class]] ? (NMV2FunctionHandle *)function : nil;
    if (function && !(handle && handle->_intersectionNumber)) nm_v2_rt_error(nil, @"no handle of an intersection function");
    [self _setNumber:handle ? handle->_intersectionNumber : 0u atIndex:index];
}
- (void)setFunctions:(const id<MTLFunctionHandle> [])functions withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setFunction:functions ? functions[i] : nil atIndex:range.location + i];
}
// A triangle without a function counts as hit, which is all that this function does.
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    (void)signature;
    [self _setNumber:0u atIndex:index];
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setOpaqueTriangleIntersectionFunctionWithSignature:signature atIndex:range.location + i];
}
// There are no curves that this one could meet.
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    (void)signature;
    [self _setNumber:0u atIndex:index];
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setOpaqueCurveIntersectionFunctionWithSignature:signature atIndex:range.location + i];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NM_ACCEL_TABLE_BUFFERS) return nm_v2_rt_error(nil, @"no such buffer in a table of intersection functions");
    NMV2Buffer *b = nm_v2_as_buffer(buffer);
    const uint64_t address = b ? b.gpuAddress + offset : 0u;
    _buffers[index] = b;
    [self _write:&address size:8u at:offsetof(NmAccelTable, buffers) + index * 8u];
}
- (void)setBuffers:(const id<MTLBuffer> [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setBuffer:buffers ? buffers[i] : nil offset:offsets ? offsets[i] : 0u atIndex:range.location + i];
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex {
    if (functionTable) nm_v2_rt_error(nil, @"no tables of visible functions");
    [self setBuffer:nil offset:0u atIndex:bufferIndex];
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> [])functionTables withBufferRange:(NSRange)bufferRange {
    for (NSUInteger i = 0; i < bufferRange.length; ++i) [self setVisibleFunctionTable:functionTables ? functionTables[i] : nil atBufferIndex:bufferRange.location + i];
}
@end

static id<MTLIntersectionFunctionTable> nm_v2_rt_new_table(id<MTLDevice> device, MTLIntersectionFunctionTableDescriptor *descriptor) {
    if (!nm_v2_rt_on() || !descriptor || descriptor.functionCount > UINT32_MAX / 8u) return nil;
    const NSUInteger count = descriptor.functionCount, length = sizeof(NmAccelTable) + std::max<NSUInteger>(count, 1u) * 4u;
    NMV2Buffer *store = nm_v2_as_buffer([device newBufferWithLength:length options:MTLResourceStorageModeShared]);
    NMV2DeviceState *st = store ? nm_v2_state(device) : nil;
    if (!st || !store->_res.cpu_ptr) return nil;
    memset(store->_res.cpu_ptr, 0, length);
    const uint32_t places = (uint32_t)count;
    memcpy((uint8_t *)store->_res.cpu_ptr + offsetof(NmAccelTable, count), &places, 4u);
    nm_v2_rt_mark_written(st, store);
    NMV2IntersectionFunctionTable *made = [[NMV2IntersectionFunctionTable alloc] init];
    made->_device = device;
    made->_store = store;
    made->_count = count;
    return made;
}

// What to bind in the place of a table: its memory. The command buffer keeps the table and so the buffers in it.
static NMV2IntersectionFunctionTable *nm_v2_rt_table(NMV2CommandBuffer *cb, id<MTLIntersectionFunctionTable> table) {
    NMV2IntersectionFunctionTable *from = [(id)table isKindOfClass:[NMV2IntersectionFunctionTable class]] ? (NMV2IntersectionFunctionTable *)table : nil;
    if (table && !from) nm_v2_rt_error(cb, @"no table of intersection functions of this device");
    if (from && cb) nm_v2_cb_retain_fast(cb, from);
    return from;
}

// ---- Encoders

// The classes themselves have none of these: without the switch no program can have a structure or a table to call them with. Those that
// bind a structure of instances or a table make the memory of its structures and its buffers resident as well. A program has to do that
// itself with useResource, but one that forgot it would read memory that the GPU does not have.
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
    NMV2Buffer *store = nm_v2_rt_argument(_cmdBuf, accelerationStructure);
    [self setBuffer:store offset:0u atIndex:bufferIndex];
    NSArray *parts = store ? nm_v2_rt_kept(store) : nil;
    if (!parts.count || !_cmdBuf || !_cmdBuf->_batch || ![self _rtSeesFirst:parts]) return;
    // Not -useResource:, which looks for conflicts with each resource named before: there are none, the GPU never writes to these.
    if (!_declaredResources) _declaredResources = [[NSMutableArray alloc] init];
    for (id one in parts) {
        NMV2Buffer *part = nm_v2_as_buffer(one);
        if (!part) continue;
        NMV2DeclaredResourceEntry *entry = [[NMV2DeclaredResourceEntry alloc] init];
        entry->_resource = part;
        entry->_usage = MTLResourceUsageRead;
        [_declaredResources addObject:entry];
        nm_v2_batch_use_resource(_cmdBuf->_batch, part->_res.token_id, part->_res.token_generation, part->_res.token_kind, part->_res.token_flags, nm_v2_compute_use_res_flag());
    }
}
// Once for each object and encoder: what is resident stays it to the end.
- (BOOL)_rtSeesFirst:(id)object {
    static const char key = 0;
    NSHashTable *done = objc_getAssociatedObject(self, &key);
    if (!done) {
        done = [NSHashTable hashTableWithOptions:NSPointerFunctionsObjectPointerPersonality];
        objc_setAssociatedObject(self, &key, done, OBJC_ASSOCIATION_RETAIN);
    }
    if ([done containsObject:object]) return NO;
    [done addObject:object];
    return YES;
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    NMV2IntersectionFunctionTable *table = nm_v2_rt_table(_cmdBuf, intersectionFunctionTable);
    [self setBuffer:table ? table->_store : nil offset:0u atIndex:bufferIndex];
    if (!table || !_cmdBuf || !_cmdBuf->_batch) return;
    for (NMV2Buffer *buffer : table->_buffers) if (buffer && [self _rtSeesFirst:buffer]) [self useResource:buffer usage:MTLResourceUsageRead];
}
- (void)setIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
@end

@interface NMV2RenderCommandEncoder (AccelerationStructure)
@end
@implementation NMV2RenderCommandEncoder (AccelerationStructure)
- (void)setVertexAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    NMV2Buffer *store = nm_v2_rt_argument(_cmdBuf, accelerationStructure);
    [self setVertexBuffer:store offset:0u atIndex:bufferIndex];
    if (store) for (id part in nm_v2_rt_kept(store)) if (nm_v2_as_buffer(part)) [self useResource:part usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
}
- (void)setFragmentAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    NMV2Buffer *store = nm_v2_rt_argument(_cmdBuf, accelerationStructure);
    [self setFragmentBuffer:store offset:0u atIndex:bufferIndex];
    if (store) for (id part in nm_v2_rt_kept(store)) if (nm_v2_as_buffer(part)) [self useResource:part usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
}
- (void)setTileAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self setTileBuffer:nm_v2_rt_argument(_cmdBuf, accelerationStructure) offset:0u atIndex:bufferIndex];
}
- (void)setVertexIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    NMV2IntersectionFunctionTable *table = nm_v2_rt_table(_cmdBuf, intersectionFunctionTable);
    [self setVertexBuffer:table ? table->_store : nil offset:0u atIndex:bufferIndex];
    if (table) for (NMV2Buffer *buffer : table->_buffers) if (buffer) [self useResource:buffer usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
}
- (void)setVertexIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setVertexIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
- (void)setFragmentIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    NMV2IntersectionFunctionTable *table = nm_v2_rt_table(_cmdBuf, intersectionFunctionTable);
    [self setFragmentBuffer:table ? table->_store : nil offset:0u atIndex:bufferIndex];
    if (table) for (NMV2Buffer *buffer : table->_buffers) if (buffer) [self useResource:buffer usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
}
- (void)setFragmentIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setFragmentIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
- (void)setTileIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    NMV2IntersectionFunctionTable *table = nm_v2_rt_table(_cmdBuf, intersectionFunctionTable);
    [self setTileBuffer:table ? table->_store : nil offset:0u atIndex:bufferIndex];
}
- (void)setTileIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setTileIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
@end

@interface NMV2DeferredRenderCommandEncoder (AccelerationStructure)
@end
@implementation NMV2DeferredRenderCommandEncoder (AccelerationStructure)
- (void)setVertexAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setVertexAccelerationStructure:accelerationStructure atBufferIndex:bufferIndex]; }];
}
- (void)setFragmentAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setFragmentAccelerationStructure:accelerationStructure atBufferIndex:bufferIndex]; }];
}
- (void)setTileAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setTileAccelerationStructure:accelerationStructure atBufferIndex:bufferIndex]; }];
}
- (void)setVertexIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setVertexIntersectionFunctionTable:intersectionFunctionTable atBufferIndex:bufferIndex]; }];
}
- (void)setVertexIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setVertexIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
- (void)setFragmentIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setFragmentIntersectionFunctionTable:intersectionFunctionTable atBufferIndex:bufferIndex]; }];
}
- (void)setFragmentIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setFragmentIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
- (void)setTileIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setTileIntersectionFunctionTable:intersectionFunctionTable atBufferIndex:bufferIndex]; }];
}
- (void)setTileIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setTileIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
@end
#pragma clang diagnostic pop

// SPDX-License-Identifier: MIT
// Part of NativeAdrenoMetalV2.mm: see NMV2AccelerationStructure.h.

// The structures that there are by their gpuResourceID, for descriptors of instances that name them so
struct NMV2RayHandles {
    std::mutex mutex;
    // Each leaves in the dealloc of its owner. Two that have the same place of a heap, one after the other, have the same address.
    std::unordered_multimap<uint64_t, __unsafe_unretained NMV2Buffer *> stores;
};
static NMV2RayHandles &nm_v2_rt_handles() {
    static NMV2RayHandles *const all = new NMV2RayHandles;
    return *all;
}
static NMV2Buffer *nm_v2_rt_store_of_handle(uint64_t handle) {
    std::lock_guard<std::mutex> lock(nm_v2_rt_handles().mutex);
    const auto same = nm_v2_rt_handles().stores.equal_range(handle);
    NMV2Buffer *found = nil;  // The largest of those at one place: what was built there fits into it
    for (auto it = same.first; it != same.second; ++it) if (!found || found->_length < it->second->_length) found = it->second;
    return found;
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
- (id<MTLHeap>)heap { return _store.heap; }
- (NSUInteger)heapOffset { return _store.heapOffset; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    (void)state;
    return MTLPurgeableStateNonVolatile;
}
- (void)makeAliasable { [_store makeAliasable]; }
- (BOOL)isAliasable { return _store.isAliasable; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token { return [_store setOwnerWithIdentity:task_id_token]; }
- (void)dealloc {
    if (!_store) return;
    std::lock_guard<std::mutex> lock(nm_v2_rt_handles().mutex);
    const auto same = nm_v2_rt_handles().stores.equal_range(_store.gpuAddress);
    for (auto it = same.first; it != same.second; ++it) {
        if (it->second != _store) continue;
        nm_v2_rt_handles().stores.erase(it);
        return;
    }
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

// A structure of instances keeps the memory of those that it has instances of, as lists: whoever holds its own memory holds theirs too.
// The lists change when a build runs (NmRayParts); a command buffer that uses the structure keeps those that there are at that time.
using NMV2RayParts = NmRayParts<NSArray *>;
@interface NMV2RayPartsOfStore : NSObject {
@public
    std::shared_ptr<NMV2RayParts> _parts;
}
@end
@implementation NMV2RayPartsOfStore
@end
static const char nm_v2_rt_parts_key = 0;
static std::shared_ptr<NMV2RayParts> nm_v2_rt_parts(NMV2Buffer *store) {  // Every store of a structure has them from the beginning
    return ((NMV2RayPartsOfStore *)objc_getAssociatedObject(store, &nm_v2_rt_parts_key))->_parts;
}
static bool nm_v2_rt_is_built(NMV2Buffer *store) { return nm_accel::is_built(store->_res.cpu_ptr, store->_length, store.gpuAddress); }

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

static NMV2AccelerationStructure *nm_v2_rt_create_with(id<MTLDevice> device, NMV2Buffer *store, NSUInteger size) {
    if (!store->_res.cpu_ptr || store.gpuAddress % NM_ACCEL_NODE_BYTES) return nil;
    NMV2RayPartsOfStore *parts = [[NMV2RayPartsOfStore alloc] init];
    parts->_parts = std::make_shared<NMV2RayParts>();
    objc_setAssociatedObject(store, &nm_v2_rt_parts_key, parts, OBJC_ASSOCIATION_RETAIN);
    NMV2AccelerationStructure *made = [[NMV2AccelerationStructure alloc] init];
    made->_device = device;
    made->_store = store;
    made->_size = size;
    std::lock_guard<std::mutex> lock(nm_v2_rt_handles().mutex);
    nm_v2_rt_handles().stores.emplace(store.gpuAddress, store);
    return made;
}
static NSUInteger nm_v2_rt_length(NSUInteger size) { return std::max<NSUInteger>(size, sizeof(NmAccelHeader)); }
static NMV2AccelerationStructure *nm_v2_rt_create(id<MTLDevice> device, NSUInteger size) {
    if (!nm_v2_rt_on() || size == 0u) return nil;
    NMV2Buffer *store = nm_v2_as_buffer([device newBufferWithLength:nm_v2_rt_length(size) options:MTLResourceStorageModeShared]);
    NMV2DeviceState *st = store ? nm_v2_state(device) : nil;
    if (!st || !store->_res.cpu_ptr) return nil;
    memset(store->_res.cpu_ptr, 0, sizeof(NmAccelHeader));  // no ray hits it before it is built
    nm_v2_rt_mark_written(st, store);
    return nm_v2_rt_create_with(device, store, size);
}
// The memory stays as it is: what had this place of the heap before may still be in use, and only the GPU knows for how long. So a ray
// through a structure in a heap that was never built is as undefined as Metal says. The CPU looks before it reads one.
static NMV2AccelerationStructure *nm_v2_rt_create_in_heap(NMV2Heap *heap, NSUInteger size, NSUInteger offset, BOOL placed) {
    if (!nm_v2_rt_on()) {
        NM_V2_NOTE_UNSUPPORTED("");
        return nil;
    }
    if (size == 0u) return nil;
    NMV2Buffer *store = nm_v2_as_buffer([heap _newHeapBufferWithLength:nm_v2_rt_length(size) options:heap.resourceOptions explicitOffset:offset hasExplicitOffset:placed]);
    id<MTLDevice> device = heap.device;
    NMV2AccelerationStructure *made = store && device ? nm_v2_rt_create_with(device, store, size) : nil;
    if (!made) nm_v2_oslog_err("ray tracing: no acceleration structure of %lu bytes in a heap%s, there is no room for it", (unsigned long)size, placed ? " at this offset" : "");
    return made;
}
static MTLSizeAndAlign nm_v2_rt_heap_size(NSUInteger size) {
    if (!nm_v2_rt_on() || size == 0u) return MTLSizeAndAlign{0u, 256u};
    return MTLSizeAndAlign{(nm_v2_rt_length(size) + 63u) & ~(NSUInteger)63u, 256u};
}

// What follows runs when the GPU has finished what comes before the build. Each returns nil, or why it failed.

// Also says which structures they are instances of.
static NSString *nm_v2_rt_read_instances(NMV2DeviceState *st, const NMV2RayInput &input, uint64_t address, NmAccelArray<NmAccelInstanceOf> *out, NSArray **parts) {
    *parts = nil;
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
    if (!out->reserve(count)) return @(kNmAccelNoMemory);
    NSHashTable *used = [NSHashTable hashTableWithOptions:NSPointerFunctionsObjectPointerPersonality];
    NMV2Buffer *last = nil;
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
        if (part && part.gpuAddress == address) return @"an instance of the structure itself";
        if (part && nm_v2_rt_is_built(part)) {
            one.structure = part->_res.cpu_ptr;  // The CPU has written it, so it sees it as it is
            if (nm_accel::read_header(one.structure).flags & NM_ACCEL_OF_INSTANCES) return @"no instances of instances";
            if (part != last) [used addObject:part];
            last = part;
        }
        out->push_back(one);
    }
    *parts = used.allObjects;
    return nil;
}

static NSString *nm_v2_rt_read_primitives(NMV2DeviceState *st, const NMV2RayInput &input, NmAccelArray<NmAccelPrimitive> *out) {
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
        const size_t before = out->size();
        const char *why = nullptr;
        if (!nm_accel_read(g, (uint32_t)i, out, &why)) return @(why);
        static std::atomic<uint32_t> said{0u};
        if (out->size() - before < g.count && said.fetch_add(1u, std::memory_order_relaxed) < 8u)
            nm_v2_oslog_err("ray tracing: geometry %zu should have %llu primitives, but its buffers end behind %zu: the others are left out", i, (unsigned long long)g.count, out->size() - before);
    }
    return nil;
}

static NSString *nm_v2_rt_build(NMV2DeviceState *st, NMV2Buffer *store, const NMV2RayInput &input, bool refit, const NMV2RayParts::Build &build) {
    void *const memory = store->_res.cpu_ptr;
    const uint64_t address = store.gpuAddress;
    if (refit && !nm_v2_rt_is_built(store)) return @"refitting a structure that was never built";
    NSArray *parts = nil;
    const char *why = nullptr;
    bool good = false;
    if (input.instances) {
        NmAccelArray<NmAccelInstanceOf> instances;
        if (NSString *no = nm_v2_rt_read_instances(st, input, address, &instances, &parts)) return no;
        good = refit ? nm_accel_refit_instances(instances, memory, &why) : nm_accel_build_instances(instances, input.wideMasks, memory, store->_length, address, &why) != 0u;
    } else {
        NmAccelArray<NmAccelPrimitive> primitives;
        if (NSString *no = nm_v2_rt_read_primitives(st, input, &primitives)) return no;
        good = refit ? nm_accel_refit(primitives, memory, &why) : nm_accel_build(primitives, memory, store->_length, address, &why) != 0u;
    }
    nm_v2_rt_mark_written(st, store);  // A refit that failed may have changed something too
    if (!good) return @(why);
    build.done(parts);
    return nil;
}

static NSString *nm_v2_rt_copy(NMV2DeviceState *st, NMV2Buffer *from, NMV2Buffer *to, const NMV2RayParts::Build &build) {
    if (!nm_v2_rt_is_built(from)) memset(to->_res.cpu_ptr, 0, sizeof(NmAccelHeader));  // Then the copy was not built either
    else if (!nm_accel_copy(from->_res.cpu_ptr, to->_res.cpu_ptr, to->_length, to.gpuAddress)) return @"the acceleration structure is too small for a copy";
    nm_v2_rt_mark_written(st, to);
    build.done(nm_v2_rt_parts(from)->now());
    return nil;
}

static NSString *nm_v2_rt_write_size(NMV2DeviceState *st, NMV2Buffer *of, NMV2Buffer *to, uint64_t offset, uint32_t bytes) {
    const uint64_t size = nm_v2_rt_is_built(of) ? nm_accel::read_header(of->_res.cpu_ptr).compacted_size : sizeof(NmAccelHeader);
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
    const auto build = NMV2RayParts::encode(nm_v2_rt_parts(store), {input.parts});
    [self _later:^(NMV2DeviceState *st) { return nm_v2_rt_build(st, store, input, false, *build); } writes:store];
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
    std::vector<NSArray *> parts = nm_v2_rt_parts(source)->all();
    parts.push_back(input.parts);
    const auto build = NMV2RayParts::encode(nm_v2_rt_parts(store), parts);
    [self _later:^NSString *(NMV2DeviceState *st) {
        NSString *why = source == store ? nil : nm_v2_rt_copy(st, source, store, *build);
        return why || !moves ? why : nm_v2_rt_build(st, store, input, true, *build);
    } writes:store];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    NMV2AccelerationStructure *from = nm_v2_as_accel(sourceAccelerationStructure), *to = nm_v2_as_accel(destinationAccelerationStructure);
    if (!_cmdBuf || from == to) return;
    if (!from || !to) return nm_v2_rt_error(_cmdBuf, @"no acceleration structure to copy");
    NMV2Buffer *source = from->_store, *store = to->_store;
    const auto build = NMV2RayParts::encode(nm_v2_rt_parts(store), nm_v2_rt_parts(source)->all());
    [self _later:^(NMV2DeviceState *st) { return nm_v2_rt_copy(st, source, store, *build); } writes:store];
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
// bind a structure of instances or a table make the memory of its structures and its buffers resident as well, and so does useResource
// with a structure. A program has to do that itself, but one that forgot it would read memory that the GPU does not have.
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
    [self _rtUse:store];
}
// Each structure once for the encoder. Not what -useResource: does with other resources, which looks for conflicts with every one named
// before: there are none, for the GPU never writes to these, and a scene can have thousands.
- (void)_rtUse:(NMV2Buffer *)store {
    if (!store || !_cmdBuf || !_cmdBuf->_batch) return;
    [self _rtUseStore:store];
    for (NSArray *parts : nm_v2_rt_parts(store)->all()) {
        if (!parts.count || !nm_v2_rt_first(_rtSeen, parts)) continue;
        nm_v2_cb_retain_fast(_cmdBuf, parts);
        for (id part in parts) [self _rtUseStore:nm_v2_as_buffer(part)];
    }
}
- (void)_rtUseStore:(NMV2Buffer *)store {
    if (!store || store->_res.token_id == 0 || !nm_v2_rt_first(_rtSeen, store)) return;
    if (!_rtStores) _rtStores = [[NSMutableArray alloc] init];
    [_rtStores addObject:store];
    nm_v2_cb_retain_fast(_cmdBuf, store);
    nm_v2_batch_use_resource(_cmdBuf->_batch, store->_res.token_id, store->_res.token_generation, store->_res.token_kind, store->_res.token_flags, nm_v2_compute_use_res_flag());
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    NMV2IntersectionFunctionTable *table = nm_v2_rt_table(_cmdBuf, intersectionFunctionTable);
    [self setBuffer:table ? table->_store : nil offset:0u atIndex:bufferIndex];
    if (!table || !_cmdBuf || !_cmdBuf->_batch) return;
    for (NMV2Buffer *buffer : table->_buffers) {
        if (!buffer || !nm_v2_rt_first(_rtSeen, buffer)) continue;
        [self useResource:buffer usage:nm_ray_table_buffer_usage(buffer->_isGpuRo)];
        if (buffer->_isGpuRo) continue;
        if (!_rtWrites) _rtWrites = [[NSMutableArray alloc] init];
        [_rtWrites addObject:buffer];
    }
}
// -useResource: has declared them at one place among the commands. The next dispatch may use what this one has written, and has to wait
// for it, unless the encoder is a concurrent one: then nothing waits but at the barriers of the program.
- (void)_rtDeclareWrites {
    if (!_cmdBuf || !_cmdBuf->_batch) return;
    if (_rtHasRun) for (NMV2Buffer *b in _rtWrites)
        nm_v2_batch_use_resource(_cmdBuf->_batch, b->_res.token_id, b->_res.token_generation, b->_res.token_kind, b->_res.token_flags, 1u | nm_v2_compute_use_res_flag());
    _rtHasRun = YES;
}
- (void)setIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
@end

@interface NMV2RenderCommandEncoder (AccelerationStructure)
@end
@implementation NMV2RenderCommandEncoder (AccelerationStructure)
// The memory of a structure or a table, of which what it needs has been made resident for these stages
- (NMV2Buffer *)_rtUse:(NMV2Buffer *)store stages:(MTLRenderStages)stages {
    if (!store || !_cmdBuf) return store;
    NSHashTable *__strong &seen = _rtSeen[stages == MTLRenderStageFragment ? 1u : 0u];
    for (NSArray *parts : nm_v2_rt_parts(store)->all()) {
        if (!parts.count || !nm_v2_rt_first(seen, parts)) continue;
        nm_v2_cb_retain_fast(_cmdBuf, parts);
        for (id part in parts) if (NMV2Buffer *b = nm_v2_as_buffer(part)) [self useResource:b usage:MTLResourceUsageRead stages:stages];
    }
    return store;
}
- (NMV2Buffer *)_rtUseTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable stages:(MTLRenderStages)stages {
    NMV2IntersectionFunctionTable *table = nm_v2_rt_table(_cmdBuf, intersectionFunctionTable);
    if (!table) return nil;
    for (NMV2Buffer *buffer : table->_buffers) if (buffer) [self useResource:buffer usage:nm_ray_table_buffer_usage(buffer->_isGpuRo) stages:stages];
    return table->_store;
}
- (void)setVertexAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self setVertexBuffer:[self _rtUse:nm_v2_rt_argument(_cmdBuf, accelerationStructure) stages:MTLRenderStageVertex] offset:0u atIndex:bufferIndex];
}
- (void)setFragmentAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self setFragmentBuffer:[self _rtUse:nm_v2_rt_argument(_cmdBuf, accelerationStructure) stages:MTLRenderStageFragment] offset:0u atIndex:bufferIndex];
}
// There are no tile functions yet (-dispatchThreadsPerTile: fails), but these need nothing more for them.
- (void)setTileAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self setTileBuffer:[self _rtUse:nm_v2_rt_argument(_cmdBuf, accelerationStructure) stages:MTLRenderStageTile] offset:0u atIndex:bufferIndex];
}
- (void)setVertexIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self setVertexBuffer:[self _rtUseTable:intersectionFunctionTable stages:MTLRenderStageVertex] offset:0u atIndex:bufferIndex];
}
- (void)setVertexIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setVertexIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
- (void)setFragmentIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self setFragmentBuffer:[self _rtUseTable:intersectionFunctionTable stages:MTLRenderStageFragment] offset:0u atIndex:bufferIndex];
}
- (void)setFragmentIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> [])intersectionFunctionTables withBufferRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) [self setFragmentIntersectionFunctionTable:intersectionFunctionTables ? intersectionFunctionTables[i] : nil atBufferIndex:range.location + i];
}
- (void)setTileIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self setTileBuffer:[self _rtUseTable:intersectionFunctionTable stages:MTLRenderStageTile] offset:0u atIndex:bufferIndex];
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

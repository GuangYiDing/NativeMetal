// SPDX-License-Identifier: BSD-2-Clause-Patent
// Part of NativeAdrenoMetalV2.mm: see NMV2IOCommandQueue.h.

@implementation NMV2IOFileHandle
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLIOHandleRaw"; }
- (void)dealloc {
    if (_fd >= 0) close(_fd);
}
@end

static id<MTLIOFileHandle> nm_v2_new_io_file(NSURL *url, NSError **error) {
    const char *path = nm_v2_file_path(url).UTF8String;
    const int fd = path ? open(path, O_RDONLY | O_CLOEXEC) : -1;
    const int reason = path && fd < 0 ? errno : 0;
    struct stat info {};
    if (fd < 0 || fstat(fd, &info) != 0 || S_ISDIR(info.st_mode)) {
        if (fd >= 0) close(fd);
        if (error) *error = nm_v2_io_error(MTLIOErrorURLInvalid, [NSString stringWithFormat:@"cannot read the file %@", url], reason);
        return nil;
    }
    NMV2IOFileHandle *file = [[NMV2IOFileHandle alloc] init];
    file->_fd = fd;
    return file;
}

static id<MTLIOFileHandle> nm_v2_new_compressed_io_file(NSError **error) {
    if (error) *error = nm_v2_io_error(MTLIOErrorInternal, @"compressed files are unsupported");
    return nil;
}

@implementation NMV2IOCommandQueue
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLIOCommandQueue"; }
- (id<MTLDevice>)device { return _device; }

- (id<MTLIOCommandBuffer>)commandBuffer {
    NMV2IOCommandBuffer *b = [[NMV2IOCommandBuffer alloc] init];
    b->_queue = self;
    b->_done = dispatch_semaphore_create(0);
    return b;
}
- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences { return [self commandBuffer]; }

- (void)enqueueBarrier {
    NMV2_LOCK(self) { _order->barrier(); }
}

- (void)_place:(NMV2IOCommandBuffer *)buffer commit:(BOOL)commit {
    NMV2_LOCK(self) {
        if (!buffer->_place) {
            buffer->_place = _order->add();
            _buffers[buffer->_place] = buffer;
        }
        if (commit) _order->commit(buffer->_place);
    }
    if (commit) [self _start];
}
- (void)_finish:(NMV2IOCommandBuffer *)buffer {
    NMV2_LOCK(self) {
        _order->finish(buffer->_place);
        _buffers.erase(buffer->_place);
    }
    [self _start];
}
- (void)_start {
    std::vector<NMV2IOCommandBuffer *> ready;
    NMV2_LOCK(self) {
        for (const uint64_t place : _order->start()) ready.push_back(_buffers[place]);
    }
    for (NMV2IOCommandBuffer *b : ready) {
        dispatch_async(_threads, ^{ [b _run]; });
    }
}

// Runs a copy on the GPU and waits for it.
- (NSError *)_copy:(void (^)(id<MTLBlitCommandEncoder>))encode {
    id<MTLCommandQueue> copies = nil;
    NMV2_LOCK(self) { copies = _copies; }
    if (!copies) {
        copies = [_device newCommandQueue];
        NMV2_LOCK(self) {
            if (_copies) copies = _copies;
            else _copies = copies;
        }
    }
    id<MTLCommandBuffer> c = [copies commandBuffer];
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    if (!e) return nm_v2_io_error(MTLIOErrorInternal, @"no command buffer for the copy");
    encode(e);
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    return c.error;
}
@end

@implementation NMV2IOCommandBuffer
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLIOCommandBuffer"; }

- (void)_add:(const NMV2IOCommand &)command {
    NMV2_LOCK(self) {
        if (!_committed) _commands.push_back(command);
    }
}
- (void)loadBytes:(void *)pointer
              size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    [self _add:{.kind = NMV2IOCommand::Bytes, .file = sourceHandle, .pointer = pointer, .fileOffset = sourceHandleOffset, .size = size}];
}
- (void)loadBuffer:(id<MTLBuffer>)buffer
            offset:(NSUInteger)offset
              size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    [self _add:{.kind = NMV2IOCommand::Buffer, .target = buffer, .file = sourceHandle, .fileOffset = sourceHandleOffset,
                .offset = offset, .size = size}];
}
- (void)loadTexture:(id<MTLTexture>)texture
              slice:(NSUInteger)slice
              level:(NSUInteger)level
               size:(MTLSize)size
  sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
  destinationOrigin:(MTLOrigin)destinationOrigin
       sourceHandle:(id<MTLIOFileHandle>)sourceHandle
 sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    [self _add:{.kind = NMV2IOCommand::Texture, .target = texture, .file = sourceHandle, .fileOffset = sourceHandleOffset,
                .slice = slice, .level = level, .extent = size, .origin = destinationOrigin, .rowBytes = sourceBytesPerRow,
                .imageBytes = sourceBytesPerImage}];
}
- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    [self _add:{.kind = NMV2IOCommand::Status, .target = buffer, .offset = offset, .size = sizeof(MTLIOStatus)}];
}
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [self _add:{.kind = NMV2IOCommand::Wait, .target = event, .size = value}];
}
- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [self _add:{.kind = NMV2IOCommand::Signal, .target = event, .size = value}];
}
- (void)addBarrier {}
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
    if (!block) return;
    NMV2_LOCK(self) {
        if (_state.load() == MTLIOStatusPending) {
            if (!_handlers) _handlers = [[NSMutableArray alloc] init];
            [_handlers addObject:[block copy]];
            return;
        }
    }
    block(self);
}
- (void)enqueue { [_queue _place:self commit:NO]; }
- (void)commit {
    NMV2_LOCK(self) {
        if (_committed) return;
        _committed = true;
    }
    [_queue _place:self commit:YES];
}
- (void)tryCancel { _cancel.store(true); }
- (void)waitUntilCompleted {
    dispatch_semaphore_wait(_done, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_signal(_done);  // for the next one who waits
}
- (MTLIOStatus)status { return (MTLIOStatus)_state.load(); }
- (NSError *)error {
    NMV2_LOCK(self) { return _failure; }
    return nil;
}

// A buffer of at least `size` bytes that the CPU can write and the GPU can read, or nil. What the application's allocator gives
// is used if the CPU can write it; when it gives nothing, the command buffer is cancelled, as Metal's header has it.
- (id<MTLBuffer>)_stagingOfSize:(uint64_t)size {
    if (_staging.length >= size) return _staging;
    _staging = nil;
    _scratch = nil;
    if (_queue->_allocator) {
        id<MTLIOScratchBuffer> scratch = [_queue->_allocator newScratchBufferWithMinimumSize:(NSUInteger)size];
        if (!scratch) {
            _cancel.store(true);
            return nil;
        }
        id<MTLBuffer> own = scratch.buffer;
        if (own.storageMode == MTLStorageModeShared && own.length >= size) {
            _scratch = scratch;
            return _staging = own;
        }
    }
    return _staging = [_queue->_device newBufferWithLength:(NSUInteger)size options:MTLResourceStorageModeShared];
}

- (NSError *)_read:(const NMV2IOCommand &)command at:(uint64_t)offset size:(uint64_t)size to:(void *)to {
    if (![(id)command.file isKindOfClass:[NMV2IOFileHandle class]]) return nm_v2_io_error(MTLIOErrorInternal, @"the file handle is not from this device");
    if (offset > UINT64_MAX - command.fileOffset) return nm_v2_io_error(MTLIOErrorInternal, @"the load begins behind the end of the file");
    const int r = nm_io::read_file(((NMV2IOFileHandle *)command.file)->_fd, to, size, command.fileOffset + offset,
                                   [self] { return self->_cancel.load(); });
    if (r == 0 || r == nm_io::kCancelled) return nil;
    return nm_v2_io_error(MTLIOErrorInternal, r == nm_io::kEndOfFile ? @"the load goes past the end of the file" : @"cannot read the file", r);
}

// Puts `size` bytes that `fill` writes into the buffer.
- (NSError *)_write:(id<MTLBuffer>)buffer at:(uint64_t)offset size:(uint64_t)size fill:(NSError * (^)(void *to))fill {
    if (buffer.storageMode != MTLStorageModePrivate) {
        NSError *e = fill((uint8_t *)buffer.contents + offset);
        if (!e && buffer.storageMode == MTLStorageModeManaged) [buffer didModifyRange:NSMakeRange((NSUInteger)offset, (NSUInteger)size)];
        return e;
    }
    id<MTLBuffer> staging = [self _stagingOfSize:size];
    if (!staging) return _cancel.load() ? nil : nm_v2_io_error(MTLIOErrorInternal, @"no memory for a staging buffer");
    NSError *e = fill(staging.contents);
    if (e || _cancel.load()) return e;
    return [_queue _copy:^(id<MTLBlitCommandEncoder> blit) {
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:buffer destinationOffset:(NSUInteger)offset size:(NSUInteger)size];
    }];
}

- (NSError *)_loadBuffer:(const NMV2IOCommand &)command {
    id<MTLBuffer> buffer = command.target;
    if (!buffer || command.offset > buffer.length || command.size > buffer.length - command.offset) {
        return nm_v2_io_error(MTLIOErrorInternal, @"the load does not fit into the buffer");
    }
    const uint64_t most = buffer.storageMode == MTLStorageModePrivate ? nm_io::kPieceBytes : command.size;
    NSError *e = nil;
    for (uint64_t done = 0; done < command.size && !e && !_cancel.load(); done += most) {
        const uint64_t size = std::min(command.size - done, most);
        const NMV2IOCommand *c = &command;
        e = [self _write:buffer at:command.offset + done size:size fill:^(void *to) { return [self _read:*c at:done size:size to:to]; }];
    }
    return e;
}

- (NSError *)_loadTexture:(const NMV2IOCommand &)command {
    id<MTLTexture> texture = command.target;
    NMV2FormatBlockInfo f{};
    const MTLSize size = command.extent;
    if (!texture || std::max({size.width, size.height, size.depth}) > UINT32_MAX ||
        !nm_v2_get_format_block_info(nm_v2_map_mtl_pixel_format((uint64_t)texture.pixelFormat), &f)) {
        return nm_v2_io_error(MTLIOErrorInternal, @"no such texture or size");
    }
    const auto pieces = nm_io::texture_pieces({(uint32_t)size.width, (uint32_t)size.height, (uint32_t)size.depth, f.blockW, f.blockH,
                                               f.bytesPerBlock, command.rowBytes, command.imageBytes}, nm_io::kPieceBytes);
    if (pieces.empty()) return nm_v2_io_error(MTLIOErrorInternal, @"the bytes per row or per image are too few for the texture");
    for (const nm_io::TexturePiece &p : pieces) {
        if (_cancel.load()) return nil;
        id<MTLBuffer> staging = [self _stagingOfSize:p.row_bytes * p.rows];
        if (!staging) return _cancel.load() ? nil : nm_v2_io_error(MTLIOErrorInternal, @"no memory for a staging buffer");
        NSError *e = [self _read:command at:p.offset size:p.bytes to:staging.contents];
        if (e || _cancel.load()) return e;
        const MTLOrigin at = MTLOriginMake(command.origin.x, command.origin.y + p.y, command.origin.z + p.z);
        const NSUInteger slice = command.slice, level = command.level;
        const nm_io::TexturePiece piece = p;
        e = [_queue _copy:^(id<MTLBlitCommandEncoder> blit) {
            [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:(NSUInteger)piece.row_bytes
             sourceBytesPerImage:(NSUInteger)(piece.row_bytes * piece.rows) sourceSize:MTLSizeMake(size.width, piece.height, 1)
                       toTexture:texture destinationSlice:slice destinationLevel:level destinationOrigin:at];
        }];
        if (e) return e;
    }
    return nil;
}

- (NSError *)_write:(MTLIOStatus)status to:(const NMV2IOCommand &)command {
    id<MTLBuffer> buffer = command.target;
    if (!buffer || command.offset > buffer.length || command.size > buffer.length - command.offset) {
        return nm_v2_io_error(MTLIOErrorInternal, @"the status does not fit into the buffer");
    }
    return [self _write:buffer at:command.offset size:command.size fill:^NSError *(void *to) {
        memcpy(to, &status, sizeof(status));
        return nil;
    }];
}

- (void)_run {
    @autoreleasepool {
        NSError *failure = nil;
        const auto stop = [&] { return failure != nil || self->_cancel.load(); };
        const auto status = [&] { return failure ? MTLIOStatusError : self->_cancel.load() ? MTLIOStatusCancelled : MTLIOStatusComplete; };
        for (const NMV2IOCommand &c : _commands) {
            @autoreleasepool {
                NSError *e = nil;
                switch (c.kind) {
                    case NMV2IOCommand::Bytes:
                        if (!stop()) e = [self _read:c at:0 size:c.size to:c.pointer];
                        break;
                    case NMV2IOCommand::Buffer:
                        if (!stop()) e = [self _loadBuffer:c];
                        break;
                    case NMV2IOCommand::Texture:
                        if (!stop()) e = [self _loadTexture:c];
                        break;
                    case NMV2IOCommand::Wait:
                        while (c.target && !stop() && ![(id<MTLSharedEvent>)c.target waitUntilSignaledValue:c.size timeoutMS:100]) {}
                        break;
                    case NMV2IOCommand::Signal: ((id<MTLSharedEvent>)c.target).signaledValue = c.size; break;
                    case NMV2IOCommand::Status: e = [self _write:status() to:c]; break;
                }
                if (!failure) failure = e;
            }
        }
        const MTLIOStatus end = status();
        NSArray<MTLIOCommandBufferHandler> *handlers = nil;
        NMV2_LOCK(self) {
            _failure = failure;
            _state.store(end);
            handlers = _handlers;
            _handlers = nil;
        }
        for (MTLIOCommandBufferHandler h in handlers) h(self);
        _commands.clear();
        _staging = nil;
        _scratch = nil;
        [_queue _finish:self];
        dispatch_semaphore_signal(_done);
    }
}
@end

static id<MTLIOCommandQueue> nm_v2_new_io_queue(id<MTLDevice> device, MTLIOCommandQueueDescriptor *d, NSError **error) {
    if (!d) {
        if (error) *error = nm_v2_io_error(MTLIOErrorInternal, @"no descriptor");
        return nil;
    }
    const qos_class_t qos = d.priority == MTLIOPriorityHigh ? QOS_CLASS_USER_INITIATED
                          : d.priority == MTLIOPriorityLow  ? QOS_CLASS_UTILITY : QOS_CLASS_DEFAULT;
    // More threads than libdispatch gives to one queue are of no use.
    const uint32_t most = d.maxCommandBufferCount ? (uint32_t)std::min<NSUInteger>(d.maxCommandBufferCount, 64) : 64;
    NMV2IOCommandQueue *q = [[NMV2IOCommandQueue alloc] init];
    q->_device = device;
    q->_allocator = d.scratchBufferAllocator;
    q->_threads = dispatch_queue_create("org.blu-sharky.NativeAdrenoMetalV2.io",
                                        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, qos, 0));
    q->_order = std::make_unique<nm_io::Order>(d.type == MTLIOCommandQueueTypeSerial, most);
    return q;
}

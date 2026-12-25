// SPDX-License-Identifier: BSD-2-Clause-Patent
// MTLIOCommandQueue, "fast resource loading": reads of files into memory, buffers and textures that run on their own. Part of
// NativeAdrenoMetalV2.mm, included behind the resource classes; the other half is NMV2IOCommandQueue.inc, the parts without
// Metal are in nm_io.h.
//
// Metal's own device class makes such queues, but on this driver a command buffer of theirs never finishes. Here
// the commands of a command buffer run one after the other on a thread, which makes addBarrier true by itself. Bytes and
// buffers that the CPU sees are read into directly; the rest goes through a staging buffer and a copy on the GPU, in pieces, so
// that a large texture does not need its size twice.
//
// After an error or tryCancel the loads and waits that are left are skipped. Signals are still given and the status is still
// copied: whoever waits for the event would hang otherwise, and copyStatusToBuffer is there to tell them. The status is
// written as an MTLIOStatus, 8 bytes; Metal's documentation does not say how many.
//
// Files made by MTLIOCompressionContext are refused with an error: their format is not public.
//
// Off with NATIVE_METAL_DISABLE_IO_QUEUE=1 or the boot word nm-io-queue=0: then Metal's own classes are used as before.

static bool nm_v2_io_queue_on(void) {
    static const bool on = nm_v2_nmx_switch_on("NATIVE_METAL_DISABLE_IO_QUEUE", "nm-io-queue=0");
    return on;
}

@interface NMV2IOFileHandle : NMV2Object <MTLIOFileHandle> {
@public
    int _fd;
}
@property(copy) NSString *label;
@end

@class NMV2IOCommandBuffer;

@interface NMV2IOCommandQueue : NMV2Object <MTLIOCommandQueue> {
@public
    NMV2Lock _lock;
    id<MTLDevice> _device;
    id<MTLIOScratchBufferAllocator> _allocator;
    dispatch_queue_t _threads;
    std::unique_ptr<nm_io::Order> _order;
    std::map<uint64_t, NMV2IOCommandBuffer *> _buffers;  // those with a place in the order
    id<MTLCommandQueue> _copies;                         // made for the first copy on the GPU
}
@property(copy) NSString *label;
@end

struct NMV2IOCommand {
    enum Kind { Bytes, Buffer, Texture, Status, Wait, Signal } kind;
    id target;               // the buffer, the texture or the event
    id<MTLIOFileHandle> file;
    void *pointer;           // Bytes
    uint64_t fileOffset;
    uint64_t offset, size;   // Bytes, Buffer, Status; the value of an event is in `size`
    NSUInteger slice, level; // Texture
    MTLSize extent;
    MTLOrigin origin;
    uint64_t rowBytes, imageBytes;
};

@interface NMV2IOCommandBuffer : NMV2Object <MTLIOCommandBuffer> {
@public
    NMV2Lock _lock;
    NMV2IOCommandQueue *_queue;
    std::vector<NMV2IOCommand> _commands;
    NSMutableArray<MTLIOCommandBufferHandler> *_handlers;
    uint64_t _place;          // in the queue's order, 0: none yet
    bool _committed;
    std::atomic<bool> _cancel;
    std::atomic<NSInteger> _state;  // MTLIOStatus
    NSError *_failure;
    dispatch_semaphore_t _done;
    id<MTLBuffer> _staging;
    id _scratch;              // the application's object that owns _staging, if it made it
}
@property(copy) NSString *label;
- (void)_run;
@end

static NSError *nm_v2_io_error(MTLIOError code, NSString *what, int posix = 0) {
    NSMutableDictionary *info = [@{NSLocalizedDescriptionKey: what} mutableCopy];
    if (posix > 0) info[NSUnderlyingErrorKey] = [NSError errorWithDomain:NSPOSIXErrorDomain code:posix userInfo:nil];
    return [NSError errorWithDomain:MTLIOErrorDomain code:code userInfo:info];
}

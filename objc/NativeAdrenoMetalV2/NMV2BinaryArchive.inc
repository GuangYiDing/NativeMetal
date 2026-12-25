// SPDX-License-Identifier: BSD-2-Clause-Patent
// Part of NativeAdrenoMetalV2.mm: see NMV2BinaryArchive.h.

// The path of a file URL, or nil. A path with a zero byte in it is none: the system would open what is before it.
static NSString *nm_v2_file_path(NSURL *url) {
    NSString *path = url.isFileURL ? url.path : nil;
    const char *c = path.UTF8String;
    return c && c[0] != '\0' && strlen(c) == [path lengthOfBytesUsingEncoding:NSUTF8StringEncoding] ? path : nil;
}

static NSError *nm_v2_archive_add_error(BOOL complete, NSError *cause) {
    if (!complete) return nm_make_archive_error(MTLBinaryArchiveErrorUnexpectedElement, @"the pipeline descriptor has no function");
    return nm_make_archive_error(MTLBinaryArchiveErrorCompilationFailure,
        [NSString stringWithFormat:@"the pipeline cannot be archived: %@", cause.localizedDescription ?: @"unknown"], cause);
}

@implementation NMV2BinaryArchive
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLBinaryArchive"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)options { return 0; }
- (void)dealloc {
#if NM_V2_HAS_AIR_CACHE
    nm_air_archive_destroy(_programs);
#endif
}

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            error:(NSError **)error {
    NSError *cause = nil;
    const NMV2ArchiveUse use(nil, MTLPipelineOptionNone, self);
    const BOOL complete = descriptor.computeFunction != nil;
    if (complete && [_device newComputePipelineStateWithDescriptor:descriptor
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&cause]) return YES;
    if (error) *error = nm_v2_archive_add_error(complete, cause);
    return NO;
}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                           error:(NSError **)error {
    NSError *cause = nil;
    const NMV2ArchiveUse use(nil, MTLPipelineOptionNone, self);
    const BOOL complete = descriptor.vertexFunction != nil;
    if (complete && [_device newRenderPipelineStateWithDescriptor:descriptor error:&cause]) return YES;
    if (error) *error = nm_v2_archive_add_error(complete, cause);
    return NO;
}

- (BOOL)_cannotAdd:(NSString *)why error:(NSError **)error {
    if (error) *error = nm_make_archive_error(MTLBinaryArchiveErrorUnexpectedElement, why);
    return NO;
}
- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                               error:(NSError **)error {
    (void)descriptor;
    return [self _cannotAdd:@"this device has no tile pipelines" error:error];
}
- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                               error:(NSError **)error {
    (void)descriptor;
    return [self _cannotAdd:@"this device has no mesh pipelines" error:error];
}
- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError **)error {
    (void)descriptor; (void)library;
    return [self _cannotAdd:@"visible functions are archived with the pipelines that link them, not alone" error:error];
}
- (BOOL)addLibraryWithDescriptor:(MTLStitchedLibraryDescriptor *)descriptor error:(NSError **)error {
    (void)descriptor;
    return [self _cannotAdd:@"stitched functions are archived with the pipelines that link them, not alone" error:error];
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    NSError *cause = nil;
#if NM_V2_HAS_AIR_CACHE
    if (nm_v2_file_path(url)) {
        uint8_t *bytes = nullptr;
        size_t size = 0;
        if (nm_air_archive_serialize(_programs, _chip, &bytes, &size) != NM_AIR_CACHE_HIT) {
            if (error) *error = nm_make_archive_error(MTLBinaryArchiveErrorInternalError, @"the binary archive is too large for a file");
            return NO;
        }
        NSData *file = [NSData dataWithBytesNoCopy:bytes length:size freeWhenDone:YES];
        if ([file writeToURL:url options:NSDataWritingAtomic error:&cause]) return YES;
    }
#endif
    if (error) *error = nm_make_archive_error(MTLBinaryArchiveErrorInvalidFile, @"the binary archive cannot be written to this URL", cause);
    return NO;
}
@end

static id<MTLBinaryArchive> nm_v2_new_binary_archive(id<MTLDevice> device, MTLBinaryArchiveDescriptor *descriptor, NSError **error) {
#if NM_V2_HAS_AIR_CACHE
    if (!descriptor) {
        if (error) *error = nm_make_archive_error(MTLBinaryArchiveErrorUnexpectedElement, @"the binary archive descriptor is nil");
        return nil;
    }
    NmAirArchive *programs = nullptr;
    if (NSURL *url = descriptor.url) {
        NSString *path = nm_v2_file_path(url);
        const NmAirCacheStatus st = path ? nm_air_archive_open(path.UTF8String, &programs) : NM_AIR_CACHE_ERR_INVALID;
        if (st != NM_AIR_CACHE_HIT) {
            NSString *why = st == NM_AIR_CACHE_ERR_INVALID ? @"the URL is not one of a file"
                          : st == NM_AIR_CACHE_MISS        ? @"there is no file at this URL"
                          : st == NM_AIR_CACHE_ERR_CORRUPT ? @"the file is damaged or no binary archive of this driver"
                                                           : @"the file cannot be read";
            nm_v2_note_error_once("binary archive", MTLBinaryArchiveErrorInvalidFile, why);
            if (error) *error = nm_make_archive_error(MTLBinaryArchiveErrorInvalidFile, why);
            return nil;
        }
    } else {
        programs = nm_air_archive_create();
    }
    NMV2BinaryArchive *archive = [[NMV2BinaryArchive alloc] init];
    archive->_device = device;
    archive->_programs = programs;
    const uint32_t chip = nm_v2_device_chip_id(device);
    archive->_chip = chip ? chip : NM_AIR_CHIP_ADRENO_740;  // as nm_v2_compile_air_function_ex has it
    return archive;
#else
    (void)device; (void)descriptor; (void)error;
    return nil;
#endif
}

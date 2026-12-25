// SPDX-License-Identifier: BSD-2-Clause-Patent
// MTLBinaryArchive. Part of NativeAdrenoMetalV2.mm, included behind the function and pipeline classes; the other half is
// NMV2BinaryArchive.inc.
//
// An archive has the compiled programs of pipelines, like our own shader store, in a file that the application keeps
// (nm_air_archive_* in air_cache_cabi.h). Adding a pipeline makes it in the normal way and archives whatever that compiles, so
// the archive has exactly what such a pipeline asks for, and the store has it as well. A pipeline with binaryArchives looks
// there before it looks into the store. Nothing goes from an archive into the store. A file from another GPU or another version
// of the driver opens, but nothing is found in it; Metal's header describes that for an archive that an update made outdated.
//
// MTLPipelineOptionFailOnBinaryArchiveMiss counts when the descriptor names archives; without any it changes nothing, as the
// header has it for the same option of functions and stitched libraries. A variant that a dispatch or draw compiles later, for its
// threadgroup size for one, is no part of the pipeline: the store takes care of it.
//
// Visible and stitched functions have no code of their own here, they are archived with the pipelines that link them. Adding
// one alone is refused, as are tile and mesh pipelines, which the driver does not have.
//
// Off with NATIVE_METAL_DISABLE_BINARY_ARCHIVES=1 or the boot word nm-binary-archives=0: then there are no archives and
// descriptors that name some are not looked at. WindowServer never has them. supportsBinaryArchives (not public) stays NO.

static bool nm_v2_binary_archives_on(void) {
#if NM_V2_HAS_AIR_CACHE
    static const bool on = !nm_v2_is_window_server_proc() &&
                           nm_v2_nmx_switch_on("NATIVE_METAL_DISABLE_BINARY_ARCHIVES", "nm-binary-archives=0");
    return on;
#else
    return false;
#endif
}

@interface NMV2BinaryArchive : NMV2Object <MTLBinaryArchive> {
@public
    __weak id<MTLDevice> _device;
#if NM_V2_HAS_AIR_CACHE
    uint32_t _chip;
    NmAirArchive *_programs;  // its own lock; freed with the archive
#endif
}
@property(copy) NSString *label;
@end

static NSError *nm_make_archive_error(MTLBinaryArchiveError code, NSString *msg, NSError *cause = nil) {
    NSMutableDictionary *info = [@{NSLocalizedDescriptionKey: msg} mutableCopy];
    if (cause) info[NSUnderlyingErrorKey] = cause;
    return [NSError errorWithDomain:MTLBinaryArchiveDomain code:(NSInteger)code userInfo:info];
}

// What archives have to do with the pipeline that this thread is making. A pipeline is compiled by the thread that makes it, so
// this reaches every function it needs. One inside another one adds to it.
struct NMV2ArchiveUse;
static thread_local const NMV2ArchiveUse *tNMV2ArchiveUse = nullptr;  // nullptr: nothing, as for nearly all pipelines

struct NMV2ArchiveUse {
    NSArray *lookIn = nil;             // binaryArchives of the descriptor
    bool only = false;                 // MTLPipelineOptionFailOnBinaryArchiveMiss
    NMV2BinaryArchive *addTo = nil;    // the archive that the pipeline is made for

    NMV2ArchiveUse(NSArray *archives, MTLPipelineOption options, NMV2BinaryArchive *into = nil)
        : lookIn(archives), only((options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0), addTo(into), _outer(tNMV2ArchiveUse) {
        if (_outer) {
            if (lookIn.count == 0) lookIn = _outer->lookIn;
            only = only || _outer->only;
            if (!addTo) addTo = _outer->addTo;
        }
        if ((lookIn.count > 0 || only || addTo) && nm_v2_binary_archives_on()) tNMV2ArchiveUse = this;
    }
    ~NMV2ArchiveUse() { tNMV2ArchiveUse = _outer; }
    NMV2ArchiveUse(const NMV2ArchiveUse &) = delete;
    NMV2ArchiveUse &operator=(const NMV2ArchiveUse &) = delete;

#if NM_V2_HAS_AIR_CACHE
    bool find(const NmAirCacheKey &key, NmAirCompiledShader *out) const {
        for (id a in lookIn) {
            if (![a isKindOfClass:[NMV2BinaryArchive class]]) continue;
            NMV2BinaryArchive *archive = (NMV2BinaryArchive *)a;
            if (nm_air_archive_load(archive->_programs, archive->_chip, &key, out) == NM_AIR_CACHE_HIT) return true;
        }
        return false;
    }

    // A program is archived as it was compiled in the end, which can be with a flag that the first compile asks for. The flags out
    // of `a` and `b` with which the program of `req` is there, or 0.
    uint32_t foundWith(uint32_t chip, NmAirCompileRequest req, uint32_t a, uint32_t b) const {
        const uint32_t flags = req.flags;
        for (const uint32_t more : {a, b, a | b}) {
            if ((flags | more) == flags) continue;
            req.flags = flags | more;
            NmAirCacheKey key{};
            if (nm_air_cache_compute_key(chip, &req, &key) == NM_AIR_OK && find(key, nullptr)) return more;
        }
        return 0u;
    }

    // Whether the pipeline may use a function that is not in the archives.
    BOOL allowsMiss(NSString *function, NSError **error) const {
        if (!only || lookIn.count == 0) return YES;
        if (error) {
            *error = nm_make_archive_error(MTLBinaryArchiveErrorUnexpectedElement,
                [NSString stringWithFormat:@"'%@' is in none of the binary archives and "
                                           @"MTLPipelineOptionFailOnBinaryArchiveMiss does not let it be compiled", function]);
        }
        return NO;
    }

    // `fn` is compiled: adds it if the pipeline is made for an archive.
    BOOL keep(NMV2Function *fn, NSError **error) const {
        if (!addTo || nm_air_archive_add(addTo->_programs, &fn->_airCompiledKey, &fn->_airCompiled) == NM_AIR_CACHE_STORED) return YES;
        if (error) {
            *error = nm_make_archive_error(MTLBinaryArchiveErrorInternalError,
                                           [NSString stringWithFormat:@"'%@' cannot be archived", fn->_name]);
        }
        return NO;
    }
#endif

private:
    const NMV2ArchiveUse *const _outer;
};

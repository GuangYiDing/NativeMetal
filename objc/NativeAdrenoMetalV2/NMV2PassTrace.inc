// SPDX-License-Identifier: BSD-2-Clause-Patent
// Part of NativeAdrenoMetalV2.mm.
//
// NATIVE_METAL_TRACE_DIR=<folder>: writes down what the render passes of a process draw, to find out why something is missing
// from a picture. Every pass becomes <pid>-pass-NNN.txt: its attachments, every draw with the state it runs with, and the
// values the attachments hold after the pass. The bytes of the bound buffers and of the attachments lie next to it in .bin
// files. The GPU copies them right behind the pass, so they are what a shader would have read there. The copies also put
// barriers between the passes: a picture that comes out right only with the trace on is missing one. Nothing of this runs
// unless the variable is set.

static constexpr uint32_t kNMV2TracePasses = 400u;             // in one process
static constexpr uint64_t kNMV2TraceBufferBytes = 256u << 10;  // of one bound buffer
static constexpr size_t kNMV2TraceValues = 4096u;              // different values told apart in one attachment

static NSString *nm_v2_trace_dir(void) {
    static NSString *const dir = []() -> NSString * {
        const char *e = getenv("NATIVE_METAL_TRACE_DIR");
        return e && e[0] != '\0' ? @(e) : nil;
    }();
    return dir;
}

struct NMV2TraceBuffer {
    NMV2Buffer *buffer;
    uint64_t offset, size, place;  // place: in the staging buffer
    NSString *file;
};
struct NMV2TraceImage {
    NMV2Texture *texture;
    NSUInteger level, slice, plane;
    NSString *name;
    NSUInteger width, height, bytesPerPixel, bytesPerRow;
    uint64_t place;
};

@interface NMV2PassTrace : NSObject {
@public
    NSString *_name;           // of the files of this pass
    NSMutableString *_text;
    uint32_t _draws;
    NMV2Buffer *_indexBuffer;  // of the draw that comes next
    std::vector<NMV2TraceBuffer> _buffers;
    std::vector<NMV2TraceImage> _images;
    uint64_t _bytes;           // needed in the staging buffer
}
@end

@implementation NMV2PassTrace
@end

static NSString *nm_v2_trace_path(NMV2PassTrace *t, NSString *suffix) {
    return [nm_v2_trace_dir() stringByAppendingPathComponent:[t->_name stringByAppendingString:suffix]];
}

static NSString *nm_v2_trace_hex(const void *bytes, size_t n) {
    NSMutableString *s = [NSMutableString string];
    for (size_t i = 0; i < n; ++i) [s appendFormat:@"%02x", ((const uint8_t *)bytes)[i]];
    return s;
}

static NSString *nm_v2_trace_texture(NMV2Texture *t) {
    if (!t) return @"none";
    MTLTextureDescriptor *d = t->_desc;
    NSMutableString *s = [NSMutableString
        stringWithFormat:@"%p \"%@\" type %lu format %lu (nm %u) %lux%lux%lu levels %lu layers %lu samples %lu usage 0x%lx storage %lu "
                         @"layout %u swizzle %u,%u,%u,%u va 0x%llx",
                         (__bridge void *)t, t.label ?: @"", (unsigned long)d.textureType, (unsigned long)d.pixelFormat,
                         t->_nmPixelFormat, (unsigned long)d.width, (unsigned long)d.height, (unsigned long)d.depth,
                         (unsigned long)d.mipmapLevelCount, (unsigned long)d.arrayLength, (unsigned long)d.sampleCount,
                         (unsigned long)d.usage, (unsigned long)d.storageMode, t->_layout, t->_swizzle[0], t->_swizzle[1],
                         t->_swizzle[2], t->_swizzle[3], (unsigned long long)t->_res.gpu_va];
    if (t->_parentTexture) {
        [s appendFormat:@" view of %p from level %lu slice %lu", (__bridge void *)t->_parentTexture,
                        (unsigned long)t->_parentRelativeLevel, (unsigned long)t->_parentRelativeSlice];
    }
    return s;
}

// The file that gets the bytes of a bound buffer from `offset` on.
static NSString *nm_v2_trace_bytes(NMV2PassTrace *t, NMV2Buffer *buffer, NMV2TransientBO *transient, uint64_t offset, uint64_t size) {
    size = std::min(size, kNMV2TraceBufferBytes);
    if (buffer) {
        const uint64_t at = offset & ~3ULL;
        const uint64_t n = at < buffer->_length ? std::min<uint64_t>(size + (offset - at), buffer->_length - at) & ~3ULL : 0u;
        if (n == 0u) return @"nothing";
        for (const NMV2TraceBuffer &b : t->_buffers) {
            if (b.buffer == buffer && b.offset == at && b.size == n) return b.file;
        }
        NSString *file = [NSString stringWithFormat:@"-b%zu.bin", t->_buffers.size()];
        t->_buffers.push_back({buffer, at, n, t->_bytes, file});
        t->_bytes += (n + 255u) & ~255ULL;
        return file;
    }
    if (!transient || !transient->_res.cpu_ptr || offset >= transient->_res.size_bytes) return @"nothing";
    // Bytes that the driver keeps for the draw, as from -setVertexBytes:. They are complete already.
    NSString *file = [NSString stringWithFormat:@"-d%u-%llx.bin", t->_draws, (unsigned long long)(transient->_res.gpu_va + offset)];
    [[NSData dataWithBytes:(const uint8_t *)transient->_res.cpu_ptr + offset
                    length:(NSUInteger)std::min<uint64_t>(size, transient->_res.size_bytes - offset)]
        writeToFile:nm_v2_trace_path(t, file) atomically:NO];
    return file;
}

static void nm_v2_trace_attachment(NMV2PassTrace *t, NSString *name, MTLRenderPassAttachmentDescriptor *a, NSString *clear) {
    NMV2Texture *tex = nm_v2_as_texture(a.texture);
    if (!tex) return;
    [t->_text appendFormat:@"%@: level %lu slice %lu plane %lu load %lu store %lu clear %@ resolve %@\n    %@\n", name,
                           (unsigned long)a.level, (unsigned long)a.slice, (unsigned long)a.depthPlane, (unsigned long)a.loadAction,
                           (unsigned long)a.storeAction, clear,
                           a.resolveTexture ? nm_v2_trace_texture(nm_v2_as_texture(a.resolveTexture)) : @"none",
                           nm_v2_trace_texture(tex)];
    NMV2TraceImage image{tex, a.level, a.slice, a.depthPlane, name, 0u, 0u, 0u, 0u, 0u};
    if (NMV2Texture *resolve = nm_v2_as_texture(a.resolveTexture)) {
        image = {resolve, a.resolveLevel, a.resolveSlice, a.resolveDepthPlane, name, 0u, 0u, 0u, 0u, 0u};
    }
    NMV2Texture *read = image.texture;
    const BOOL depthOfBoth = read->_nmPixelFormat == NM_FMT_DEPTH32_FLOAT_STENCIL8;
    image.bytesPerPixel = depthOfBoth ? 4u : nm_v2_bytes_per_pixel(read->_nmPixelFormat);
    if (nm_v2_tex_hw_sample_count(read) > 1u || read->_desc.storageMode == MTLStorageModeMemoryless || image.bytesPerPixel == 0u) {
        [t->_text appendFormat:@"    (its values cannot be copied to a buffer)\n"];
        return;
    }
    image.width = std::max<NSUInteger>(1u, read->_desc.width >> image.level);
    image.height = std::max<NSUInteger>(1u, read->_desc.height >> image.level);
    image.bytesPerRow = (image.width * image.bytesPerPixel + 255u) & ~(NSUInteger)255u;
    image.place = t->_bytes;
    t->_bytes += (uint64_t)image.bytesPerRow * image.height;
    t->_images.push_back(image);
}

static NMV2PassTrace *nm_v2_trace_begin(NMV2CommandBuffer *cb, NMV2RenderCommandEncoder *enc, MTLRenderPassDescriptor *d) {
    static std::atomic<uint32_t> sPasses{0u};
    if (!nm_v2_trace_dir()) return nil;
    const uint32_t number = sPasses.fetch_add(1u, std::memory_order_relaxed);
    if (number >= kNMV2TracePasses) return nil;
    NMV2PassTrace *t = [[NMV2PassTrace alloc] init];
    t->_name = [NSString stringWithFormat:@"%d-pass-%03u", (int)getpid(), number];
    t->_text = [NSMutableString stringWithFormat:@"pass %u of command buffer %p \"%@\", %ux%u, array length %lu\n", number,
                                                 (__bridge void *)cb, cb.label ?: @"", enc->_renderWidth, enc->_renderHeight,
                                                 (unsigned long)d.renderTargetArrayLength];
    for (NSUInteger i = 0; i < 8u; ++i) {
        MTLRenderPassColorAttachmentDescriptor *a = d.colorAttachments[i];
        nm_v2_trace_attachment(t, [NSString stringWithFormat:@"color%lu", (unsigned long)i], a,
                               [NSString stringWithFormat:@"%g,%g,%g,%g", a.clearColor.red, a.clearColor.green, a.clearColor.blue,
                                                          a.clearColor.alpha]);
    }
    nm_v2_trace_attachment(t, @"depth", d.depthAttachment, [NSString stringWithFormat:@"%g", d.depthAttachment.clearDepth]);
    if (d.stencilAttachment.texture) {
        [t->_text appendFormat:@"stencil: load %lu store %lu clear %u\n    %@\n", (unsigned long)d.stencilAttachment.loadAction,
                               (unsigned long)d.stencilAttachment.storeAction, d.stencilAttachment.clearStencil,
                               nm_v2_trace_texture(nm_v2_as_texture(d.stencilAttachment.texture))];
    }
    return t;
}

static void nm_v2_trace_function(NMV2PassTrace *t, const char *stage, NMV2Function *fn) {
    if (!fn) return;
    [t->_text appendFormat:@"  %s function %@ from %@, bitcode %@\n", stage, fn->_name ?: @"", fn->_parentLibrary.label ?: @"",
                           nm_v2_trace_hex(fn->_bitCodeHash, 8u)];
#if NM_V2_HAS_AIR_COMPILER
    std::vector<NmAirFuncConstValue> values;
    uint8_t hash[32];
    if (!fn->_constantValuesSnapshot || !nm_v2_extract_fc_values(fn, fn->_constantValuesSnapshot, values, hash, nullptr)) return;
    std::unordered_map<uint32_t, NSString *> names;
    for (NSString *name in fn->_functionConstantsDictionary) {
        names[(uint32_t)fn->_functionConstantsDictionary[name].index] = name;
    }
    [t->_text appendString:@"    constants:"];
    for (const NmAirFuncConstValue &v : values) {
        [t->_text appendFormat:@" %@(%u)=%@", names[v.index] ?: @"?", v.index, nm_v2_trace_hex(v.data, std::min<size_t>(v.size, sizeof(v.data)))];
    }
    [t->_text appendString:@"\n"];
#endif
}

static void nm_v2_trace_bound(NMV2PassTrace *t, const char *stage, uint32_t buffers, uint32_t usedBuffers, uint64_t textures,
                              uint64_t usedTextures, uint32_t samplers, __unsafe_unretained NMV2Buffer *const *buffer,
                              __unsafe_unretained NMV2TransientBO *const *transient, const uint64_t *offset, const uint64_t *size,
                              __unsafe_unretained NMV2Texture *const *texture) {
    [t->_text appendFormat:@"  %s reads buffers 0x%x textures 0x%llx, bound samplers 0x%x\n", stage, usedBuffers,
                           (unsigned long long)usedTextures, samplers];
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (((buffers >> i) & 1u) == 0u) continue;
        [t->_text appendFormat:@"    %s buffer %u: \"%@\" offset %llu size %llu %@\n", stage, i, buffer[i].label ?: @"",
                               (unsigned long long)offset[i], (unsigned long long)size[i],
                               nm_v2_trace_bytes(t, buffer[i], transient[i], offset[i], size[i])];
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (((textures >> i) & 1u) == 0u) continue;
        uint32_t words[16] = {};
        NMV2Texture *bound = texture[i];
        const BOOL packed = [bound _packA740Descriptor:words];
        [t->_text appendFormat:@"    %s texture %u: %@\n      descriptor", stage, i, nm_v2_trace_texture(bound)];
        for (uint32_t w = 0u; w < 16u; ++w) [t->_text appendFormat:@" %08x", packed ? words[w] : 0u];
        [t->_text appendString:@"\n"];
    }
}

static void nm_v2_trace_draw(NMV2RenderCommandEncoder *e, const NMV2DrawTail *tail) {
    NMV2PassTrace *t = e->_trace;
    NMV2RenderPipelineState *p = e->_pipeline;
    const NMV2RenderSlotTable *slots = e->_slots;
    NSMutableString *s = t->_text;
    [s appendFormat:@"\ndraw %u: ", t->_draws];
    if (!tail) {
        [s appendString:@"numbers from a buffer"];
    } else {
        [s appendFormat:@"primitive %u, %u %s from %u, %u instances from %u, base vertex %d", tail->draw_prim_type, tail->draw_count,
                        t->_indexBuffer ? "indices" : "vertices", tail->draw_vertex_start, tail->draw_instance_count,
                        tail->draw_base_instance, tail->draw_vertex_offset];
        if (t->_indexBuffer) {
            const uint32_t bytes = tail->draw_index_type == NM_INDEX_TYPE_UINT32 ? 4u : 2u;
            [s appendFormat:@", %u-byte indices at %llu of \"%@\" %@", bytes, (unsigned long long)tail->draw_idx_offset,
                            t->_indexBuffer.label ?: @"",
                            nm_v2_trace_bytes(t, t->_indexBuffer, nil, tail->draw_idx_offset, (uint64_t)tail->draw_count * bytes)];
        }
    }
    [s appendFormat:@"\n  pipeline \"%@\": %u samples, clip distances 0x%x at %u, layer at %u, viewport at %u, position at %u, "
                    @"stride %u, masked samples 0x%x, flags 0x%x\n",
                    p->_label ?: @"", p->_descTemplate.sample_count, p->_ext2.clip_mask, p->_ext2.clip_dist_03_loc,
                    p->_linkageExt.layer_loc, p->_linkageExt.viewport_loc, p->_descTemplate.pos_loc, p->_descTemplate.vpc_stride,
                    p->_ext2.masked_samples, p->_ext2.ext2_flags];
    for (uint32_t i = 0u; p->_hasMrtExt && i < std::min(p->_mrtExt.mrt_count, 8u); ++i) {
        const NmV2RenderPipelineMrtState &m = p->_mrtExt.mrts[i];
        [s appendFormat:@"    colour %u: format %u write 0x%x blend %u (%u %u %u, %u %u %u) register 0x%x%s\n", i, m.pixel_format,
                        m.color_write_mask, m.blend_enable, m.src_rgb_factor, m.dst_rgb_factor, m.rgb_blend_op, m.src_alpha_factor,
                        m.dst_alpha_factor, m.alpha_blend_op, m.ps_output_regid, m.ps_output_half ? " half" : ""];
    }
    nm_v2_trace_function(t, "vertex", p->_vertexFunction);
    nm_v2_trace_function(t, "fragment", p->_fragmentFunction);
    [s appendFormat:@"  cull %u, front clockwise %u, lines %u, clamp depth %u, bias %g %g %g\n", e->_cullMode, e->_frontFacingCw,
                    e->_fillMode, e->_depthClipClamp, e->_depthBias, e->_depthSlopeScale, e->_depthBiasClamp];
    if (NMV2DepthStencilState *ds = e->_depthStencil) {
        [s appendFormat:@"  depth test %u write %u compare %u, stencil %u front 0x%x back 0x%x masks %x %x %x %x references %u %u\n",
                        ds->_depthTestEnable, ds->_depthWriteEnable, ds->_depthCompareFunc, ds->_stencilEnable, ds->_stencilFrontWord,
                        ds->_stencilBackWord, ds->_stencilFrontReadMask, ds->_stencilBackReadMask, ds->_stencilFrontWriteMask,
                        ds->_stencilBackWriteMask, e->_stencilFrontRef, e->_stencilBackRef];
    }
    [s appendFormat:@"  visibility mode %lu at %lu\n", (unsigned long)e->_visibilityMode, (unsigned long)e->_visibilityOffset];
    for (uint32_t i = 0u; i < e->_viewportCount; ++i) {
        const MTLViewport &v = slots->viewports[i];
        [s appendFormat:@"  viewport %u: %g,%g %gx%g depth %g..%g\n", i, v.originX, v.originY, v.width, v.height, v.znear, v.zfar];
    }
    for (uint32_t i = 0u; i < e->_scissorCount; ++i) {
        const MTLScissorRect &r = slots->scissors[i];
        [s appendFormat:@"  scissor %u: %lu,%lu %lux%lu\n", i, (unsigned long)r.x, (unsigned long)r.y, (unsigned long)r.width,
                        (unsigned long)r.height];
    }
    for (uint32_t i = 0u; i < p->_vertexBindingCount; ++i) {
        [s appendFormat:@"  vertex layout %u: buffer %u stride %u step rate %u%s\n", i, p->_vertexBindingSlotMap[i],
                        p->_vertexBindingStrides[i], p->_vertexBindingStepRate[i],
                        ((p->_vertexBindingDynamicStrideMask >> i) & 1u) != 0u ? " (stride from the encoder)" : ""];
    }
    for (uint32_t i = 0u; i < p->_vertexAttrCount; ++i) {
        const NmV2VertexAttrDesc &a = p->_vertexAttrs[i];
        [s appendFormat:@"  vertex attribute %u: layout %u offset %u format %u register 0x%x\n", i, a.buffer_index, a.offset,
                        a.vertex_format, a.dst_regid];
    }
    nm_v2_trace_bound(t, "vertex", e->_vsBufMask, p->_vsUsedBufSlotMask, e->_vsTexMaskLo, p->_vsUsedTexSlotMaskLo, e->_vsSampMask,
                      slots->vertexBuffers, slots->vertexTransientBuffers, slots->vertexOffsets, slots->vertexSizes,
                      slots->vertexTextures);
    nm_v2_trace_bound(t, "fragment", e->_fsBufMask, p->_fsUsedBufSlotMask, e->_fsTexMaskLo, p->_fsUsedTexSlotMaskLo, e->_fsSampMask,
                      slots->fragmentBuffers, slots->fragmentTransientBuffers, slots->fragmentOffsets, slots->fragmentSizes,
                      slots->fragmentTextures);
    t->_indexBuffer = nil;
    ++t->_draws;
}

static NSString *nm_v2_trace_value(uint32_t format, const uint8_t *bytes, size_t n) {
    NSMutableString *s = [NSMutableString stringWithString:nm_v2_trace_hex(bytes, n)];
    if (format == NM_FMT_RGBA16_FLOAT) {
        __fp16 v[4];
        memcpy(v, bytes, sizeof(v));
        [s appendFormat:@" (%g, %g, %g, %g)", (double)v[0], (double)v[1], (double)v[2], (double)v[3]];
    } else if (format == NM_FMT_DEPTH32_FLOAT || format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
        float v;
        memcpy(&v, bytes, sizeof(v));
        [s appendFormat:@" (%g)", (double)v];
    }
    return s;
}

// The most frequent values of an attachment, each with the place where it is found first.
static NSString *nm_v2_trace_values(const NMV2TraceImage &image, const uint8_t *bytes) {
    struct Seen {
        uint64_t count = 0u;
        NSUInteger x = 0u, y = 0u;
    };
    std::map<std::string, Seen> values;
    uint64_t others = 0u;
    for (NSUInteger y = 0; y < image.height; ++y) {
        for (NSUInteger x = 0; x < image.width; ++x) {
            const std::string v((const char *)bytes + y * image.bytesPerRow + x * image.bytesPerPixel, image.bytesPerPixel);
            auto it = values.find(v);
            if (it == values.end()) {
                if (values.size() >= kNMV2TraceValues) {
                    ++others;
                    continue;
                }
                it = values.emplace(v, Seen{0u, x, y}).first;
            }
            ++it->second.count;
        }
    }
    std::vector<std::pair<std::string, Seen>> sorted(values.begin(), values.end());
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second.count > b.second.count; });
    NSMutableString *s = [NSMutableString stringWithFormat:@"%@ after the pass, %lux%lu, %zu%s different values:\n", image.name,
                                                           (unsigned long)image.width, (unsigned long)image.height, values.size(),
                                                           others != 0u ? "+" : ""];
    for (size_t i = 0u; i < std::min<size_t>(sorted.size(), 16u); ++i) {
        const Seen &seen = sorted[i].second;
        [s appendFormat:@"  %llu times %@, first at %lu,%lu\n", (unsigned long long)seen.count,
                        nm_v2_trace_value(image.texture->_nmPixelFormat, (const uint8_t *)sorted[i].first.data(), image.bytesPerPixel),
                        (unsigned long)seen.x, (unsigned long)seen.y];
    }
    return s;
}

// The pass has ended: copies what it read and wrote behind it, and writes the files when the command buffer is done.
static void nm_v2_trace_end(NMV2CommandBuffer *cb, NMV2PassTrace *t) {
    id<MTLBuffer> staging = nil;
    if (t->_bytes != 0u) {
        staging = [cb->_device newBufferWithLength:(NSUInteger)t->_bytes options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> blit = staging ? [cb blitCommandEncoder] : nil;
        for (const NMV2TraceBuffer &b : t->_buffers) {
            [blit copyFromBuffer:b.buffer sourceOffset:(NSUInteger)b.offset toBuffer:staging destinationOffset:(NSUInteger)b.place
                            size:(NSUInteger)b.size];
        }
        for (const NMV2TraceImage &i : t->_images) {
            const BOOL depthOfBoth = i.texture->_nmPixelFormat == NM_FMT_DEPTH32_FLOAT_STENCIL8;
            [blit copyFromTexture:i.texture
                             sourceSlice:i.slice
                             sourceLevel:i.level
                            sourceOrigin:MTLOriginMake(0, 0, i.plane)
                              sourceSize:MTLSizeMake(i.width, i.height, 1)
                                toBuffer:staging
                       destinationOffset:(NSUInteger)i.place
                  destinationBytesPerRow:i.bytesPerRow
                destinationBytesPerImage:i.bytesPerRow * i.height
                                 options:depthOfBoth ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
        }
        [blit endEncoding];
    }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        const uint8_t *bytes = (const uint8_t *)staging.contents;
        [t->_text appendFormat:@"\ncommand buffer: status %lu, error %@\n", (unsigned long)done.status, done.error ?: @"none"];
        if (bytes) {
            for (const NMV2TraceBuffer &b : t->_buffers) {
                [[NSData dataWithBytes:bytes + b.place length:(NSUInteger)b.size] writeToFile:nm_v2_trace_path(t, b.file) atomically:NO];
            }
            for (const NMV2TraceImage &i : t->_images) {
                [[NSData dataWithBytes:bytes + i.place length:i.bytesPerRow * i.height]
                    writeToFile:nm_v2_trace_path(t, [NSString stringWithFormat:@"-%@.bin", i.name]) atomically:NO];
                [t->_text appendString:nm_v2_trace_values(i, bytes + i.place)];
            }
        }
        [t->_text writeToFile:nm_v2_trace_path(t, @".txt") atomically:NO encoding:NSUTF8StringEncoding error:nil];
    }];
}

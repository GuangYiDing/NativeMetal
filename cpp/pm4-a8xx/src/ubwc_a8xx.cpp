// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Memory layout of compressed (UBWC) colour textures and of depth/stencil textures with levels on Adreno 8xx.
// Numbers from Mesa's src/freedreno/fdl/fd6_layout.c (MIT, commit in manifests/mesa_pin_a8xx.json).
//
// One level: the same bytes as nm_a8xx_compute_ubwc_layout. Several levels are laid out differently here: levels narrower
// than 16 texels are linear and have no flag slice, as Mesa does for colour textures, where the A7XX functions keep every
// level tiled. The descriptor must say the same (TILE_ALL), so the two must not be mixed.

#include "pm4_a8xx/ubwc_a8xx.h"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a8xx/mesa_a8xx_regs.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

constexpr uint32_t ceil_div_u32(uint32_t v, uint32_t d) {
    return (v + d - 1u) / d;
}

uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p <= (1u << 30u)) {
        p <<= 1u;
    }
    return p;
}

uint32_t ceil_log2_u32(uint32_t v) {
    if (v <= 1u) return 0u;
    uint32_t bits = 0u;
    uint32_t x = v - 1u;
    while (x > 0u) {
        x >>= 1u;
        bits += 1u;
    }
    return bits;
}

bool is_r8g8_2comp_format(uint16_t fmt) {
    return fmt == NM_FMT_RG8_UNORM || fmt == NM_FMT_RG8_UNORM_SRGB ||
           fmt == NM_FMT_RG8_SNORM || fmt == NM_FMT_RG8_UINT || fmt == NM_FMT_RG8_SINT;
}

uint32_t base_cpp_ubwc(uint16_t fmt) {
    // Match Mesa 85fda3b36405 tu_image.cc:341-357, fd6_resource.cc:80-113, and freedreno_devices.py:
    // - Adreno 740/750 have `has_8bpp_ubwc = false` (all 8bpp 1-plane formats R8*/A8_UNORM must NOT use UBWC).
    // - RGB9E5_FLOAT (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32`) and SNORM formats do not use UBWC.
    switch (fmt) {
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_DEPTH16_UNORM:     return 2u;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_BGR10_XR_UNORM:
        case NM_FMT_BGR10_XR_SRGB:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:     return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:      return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:      return 16u;
        default:                       return 0u;
    }
}

bool get_ubwc_blocksize(uint16_t fmt, uint32_t base_cpp, uint32_t samples,
                        uint32_t &bw_out, uint32_t &bh_out) {
    // Match Mesa 85fda3b36405 fd6_layout.c:17-75 fdl6_get_ubwc_blockwidth.
    if (is_r8g8_2comp_format(fmt) && samples == 1u) {
        bw_out = 16u;
        bh_out = 8u;
        return true;
    }
    if (base_cpp <= 2u && samples > 1u) {
        if (samples == 2u) {
            bw_out = 8u; bh_out = 4u; return true;
        }
        if (samples == 4u) {
            bw_out = 4u; bh_out = 4u; return true;
        }
        if (samples == 8u) {
            // Mesa fd6_layout.c fdl6_get_ubwc_blockwidth (pinned tree): <=2cpp @8x is {4,2}.
            bw_out = 4u; bh_out = 2u; return true;
        }
        return false;
    }
    const uint32_t cpp = base_cpp * samples;
    switch (cpp) {
        case 1u:  bw_out = 16u; bh_out = 4u; return true;
        case 2u:  bw_out = 16u; bh_out = 4u; return true;
        case 4u:  bw_out = 16u; bh_out = 4u; return true;
        case 8u:  bw_out = 8u;  bh_out = 4u; return true;
        case 16u: bw_out = 4u;  bh_out = 4u; return true;
        case 32u: bw_out = 4u;  bh_out = 2u; return true;
        default:  return false;
    }
}

uint32_t ctz_u32(uint32_t v) {
    uint32_t s = 0u;
    while ((v & 1u) == 0u && s < 32u) {
        v >>= 1u;
        s += 1u;
    }
    return s;
}

} // namespace

extern "C" {

int nm_a8xx_ubwc_mip_enabled(void) {
    // NM_A840_UBWC_MIP (read once): mipmapped UBWC is on by default; =0 restores the exact
    // the old refusal of mip_levels > 1 in nm_a8xx_compute_ubwc_layout below.
    static const int enabled = []() {
        const char *env = std::getenv("NM_A840_UBWC_MIP");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

NmEmitStatus nm_a8xx_compute_ubwc_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA8xxUbwcLayout *out_layout) {
    if (!out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_layout, 0, sizeof(*out_layout));

    if (width == 0 || height == 0 || width > 16384u || height > 16384u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    if (width < NM_A740_UBWC_MIN_WIDTH) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t samples = sample_count ? sample_count : 1u;
    // 8x MSAA NM_A840_MSAA8: Mesa fd6_layout.c fdl6_get_ubwc_blockwidth has the
    // cpp<=32 blocksize table for nr_samples==8 (and the <=2cpp@8 special case above); the A840
    // chain advertises 8x for <=64bpp formats (tu_formats.cc:654-657). Creation gates in the
    // ObjC layer keep A7XX at 1/2/4 exactly as before.
    if (samples != 1u && samples != 2u && samples != 4u && samples != 8u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t mips = mip_levels ? mip_levels : 1u;
    const uint32_t nlayers = layers ? layers : 1u;
    if (nlayers > 2048u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    // Mipmapped UBWC now uses the Mesa fdl6 per-mip tables below
    // (fd6_layout.c fdl6_layout_image: power-of-two flag plane for mipmapping, per-level
    // flag slices, LINEAR fallback for levels whose minified width is < 16 texels via
    // fdl_level_linear). NM_A840_UBWC_MIP=0 reproduces the former refusal exactly.
    if (mips > NM_A740_UBWC_MAX_MIP_LEVELS) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (mips > 1u && !nm_a8xx_ubwc_mip_enabled()) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }

    const uint32_t base_cpp = base_cpp_ubwc(pixel_format);
    if (base_cpp == 0u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    uint32_t bw = 0u, bh = 0u;
    if (!get_ubwc_blocksize(pixel_format, base_cpp, samples, bw, bh)) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    const uint32_t cpp = base_cpp * samples;
    const uint32_t cpp_shift = ctz_u32(cpp);

    // Match Mesa fd6_layout.c:78-92 fdl6_tile_alignment + fdl_set_pitchalign(pitchalign + 6).
    uint32_t pitchalign_rel = cpp_shift;
    uint32_t height_align = 16u;
    if ((is_r8g8_2comp_format(pixel_format) && samples == 1u) || cpp == 1u) {
        pitchalign_rel = 1u;
        height_align = 32u;
    } else if (cpp == 2u) {
        pitchalign_rel = 2u;
    }
    const uint32_t pitch_align_bytes = 1u << (pitchalign_rel + 6u);
    const uint64_t raw_row0 = static_cast<uint64_t>(width) * static_cast<uint64_t>(cpp);
    const uint64_t pitch0_64 = align_up_u64(raw_row0, pitch_align_bytes);
    if (pitch0_64 > 0x3FFFC0ULL) { // hardware 16-bit shifted pitch limit
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    const uint32_t pitch0 = static_cast<uint32_t>(pitch0_64);

    // Match Mesa fd6_layout.c:236-248 UBWC metadata dimensions.
    const uint32_t ubwc_w0_tex = (mips > 1u) ? next_pow2_u32(width) : width;
    const uint32_t ubwc_h0_tex = (mips > 1u) ? next_pow2_u32(height) : height;
    const uint32_t ubwc_h_align =
        (mips > 1u) ? NM_A740_UBWC_FLAG_MIP_H_ALIGN : NM_A740_UBWC_FLAG_HEIGHT_ALIGN;

    const uint32_t ubwc_width0 = align_up_u32(ceil_div_u32(ubwc_w0_tex, bw), NM_A740_UBWC_FLAG_PITCH_ALIGN);
    const uint32_t ubwc_height0 = align_up_u32(ceil_div_u32(ubwc_h0_tex, bh), ubwc_h_align);

    // Mesa fdl6_layout_image per-level loop (fd6_layout.c), restricted to this UBWC tiled
    // layout: fdl_pitch(level) = align(minify(pitch0, level), 1 << pitchalign); a level is
    // LINEAR iff fdl_level_linear (minified width < 16 texels here; depth formats are
    // tile_all and never linear), in which case its height
    // is NOT height-aligned and it carries no UBWC flag slice, and the cumulative pixel size
    // is NOT 4 KiB-aligned after it. Tiled levels align height to height_align (and the last
    // level to 4) and 4 KiB-align the cumulative pixel size. Flag slices exist only on tiled
    // levels: align(fdl_ubwc_pitch(level) * align(minify(ubwc_height0, level), tile_h_align),
    // 4096) with tile_h_align = 64 when mipmapping. For mips == 1 this is exactly the former
    // single-level computation (level 0 is tiled because width >= NM_A740_UBWC_MIN_WIDTH).
    uint64_t pixel_cum = 0u;
    uint64_t flag_cum = 0u;
    uint32_t h0_aligned = 0u;
    for (uint32_t lvl = 0u; lvl < mips; ++lvl) {
        const uint32_t lw = std::max(1u, width >> lvl);
        const uint32_t lh = std::max(1u, height >> lvl);
        // Mesa: depth/stencil images are tile_all (fd6_layout.c:163-165), so they never take
        // the linear fallback. The UBWC-eligible depth formats here are D16/D32F.
        const bool level_linear = lw < 16u && pixel_format != NM_FMT_DEPTH16_UNORM &&
                                  pixel_format != NM_FMT_DEPTH32_FLOAT;
        const uint32_t l_pitch = align_up_u32(std::max(1u, pitch0 >> lvl), pitch_align_bytes);
        uint32_t nblocksy = lh;
        if (!level_linear) {
            nblocksy = align_up_u32(nblocksy, height_align);
        }
        if (lvl == mips - 1u) {
            nblocksy = align_up_u32(nblocksy, 4u);
        }
        if (lvl == 0u) {
            h0_aligned = nblocksy;
        }
        const uint64_t slice_size = static_cast<uint64_t>(nblocksy) * static_cast<uint64_t>(l_pitch);
        if (pixel_cum > UINT32_MAX || slice_size > UINT32_MAX) {
            return NM_EMIT_ERR_BOUNDS_OVERFLOW;
        }
        out_layout->level_linear[lvl] = level_linear ? 1u : 0u;
        out_layout->level_pitch[lvl] = l_pitch;
        out_layout->level_pixel_offset[lvl] = static_cast<uint32_t>(pixel_cum);
        out_layout->level_pixel_size[lvl] = static_cast<uint32_t>(slice_size);
        pixel_cum += slice_size;
        if (!level_linear) {
            pixel_cum = align_up_u64(pixel_cum, NM_A740_UBWC_BASE_ALIGN);
            const uint32_t mp = align_up_u32(std::max(1u, ubwc_width0 >> lvl), NM_A740_UBWC_FLAG_PITCH_ALIGN);
            const uint32_t mh = align_up_u32(std::max(1u, ubwc_height0 >> lvl), ubwc_h_align);
            const uint64_t m_sz = align_up_u64(static_cast<uint64_t>(mp) * static_cast<uint64_t>(mh),
                                               NM_A740_UBWC_FLAG_PLANE_ALIGN);
            if (flag_cum > UINT32_MAX || m_sz > UINT32_MAX) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
            out_layout->level_flag_pitch[lvl] = mp;
            out_layout->level_flag_offset[lvl] = static_cast<uint32_t>(flag_cum);
            out_layout->level_flag_size[lvl] = static_cast<uint32_t>(m_sz);
            flag_cum += m_sz;
        }
    }
    const uint64_t pixel_layer_size = align_up_u64(pixel_cum, NM_A740_UBWC_BASE_ALIGN);
    const uint64_t flag_layer_size = flag_cum;
    out_layout->mip_levels = mips;
    for (uint32_t lvl = 0u; lvl < mips; ++lvl) {
        if (!out_layout->level_linear[lvl]) {
            const auto lvl_reg = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
                .pitch = out_layout->level_flag_pitch[lvl],
                .array_pitch = static_cast<uint32_t>(flag_layer_size >> 2u),
            );
            out_layout->level_flag_pitch_reg_val[lvl] = static_cast<uint32_t>(lvl_reg.value);
        }
    }

    // Check hardware register field limits before packing FLAG_BUFFER_PITCH & TEX_MEMOBJ_9:
    //   RB_DEPTH_FLAG_BUFFER_PITCH.PITCH: (pitch >> 6) fits in 7 bits (<= 8128 B)
    //   RB_*_FLAG_BUFFER_PITCH.ARRAY_PITCH: ((flag_layer_size >> 2) >> 7) fits in 17 bits
    //   TEX_MEMOBJ_9_FLAG_BUFFER_ARRAY_PITCH: ((flag_layer_size >> 2) >> 4) fits in 17 bits
    if (pixel_layer_size > UINT32_MAX || flag_layer_size > UINT32_MAX ||
        ((ubwc_width0 >> 6u) & 0xFFFFFF80u) != 0u ||
        (((flag_layer_size >> 2u) >> 4u) & 0xFFFE0000ULL) != 0ULL) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    const uint64_t flag_total = flag_layer_size * static_cast<uint64_t>(nlayers);
    const uint64_t pixel_total = pixel_layer_size * static_cast<uint64_t>(nlayers);
    if (flag_total > UINT64_MAX - pixel_total) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }

    const auto pitch_reg = A6XX_RB_DEPTH_FLAG_BUFFER_PITCH(
        .pitch = ubwc_width0,
        .array_pitch = static_cast<uint32_t>(flag_layer_size >> 2u),
    );

    out_layout->block_width = bw;
    out_layout->block_height = bh;
    out_layout->cpp = cpp;
    out_layout->pitchalign_rel = pitchalign_rel;
    out_layout->pixel_pitch = pitch0;
    out_layout->pixel_height_aligned = h0_aligned;
    out_layout->pixel_layer_size = static_cast<uint32_t>(pixel_layer_size);
    out_layout->pixel_offset = flag_total;
    out_layout->flag_pitch = ubwc_width0;
    out_layout->flag_height_aligned = ubwc_height0;
    out_layout->flag_layer_size = static_cast<uint32_t>(flag_layer_size);
    out_layout->flag_total_bytes = flag_total;
    out_layout->flag_logw = ceil_log2_u32(ceil_div_u32(width, bw));
    out_layout->flag_logh = ceil_log2_u32(ceil_div_u32(height, bh));
    out_layout->flag_pitch_reg_val = static_cast<uint32_t>(pitch_reg.value);
    out_layout->total_bo_bytes = flag_total + pixel_total;
    return NM_EMIT_OK;
}

NmEmitStatus nm_a8xx_validate_ubwc_surface(uint64_t bo_va,
                                            uint64_t size_bytes,
                                            uint32_t check_size,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t stride_bytes,
                                            uint16_t pixel_format,
                                            uint32_t sample_count,
                                            uint32_t mip_levels,
                                            uint32_t layers,
                                            NmA8xxUbwcLayout *out_layout) {
    if (bo_va == 0 || (bo_va & (NM_A740_UBWC_BASE_ALIGN - 1u)) != 0u) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    NmA8xxUbwcLayout tmp{};
    NmA8xxUbwcLayout *dst = out_layout ? out_layout : &tmp;
    // From PR #71: 8-slot direct-mapped TLS cache of the pure layout
    // computation, keyed on its full input tuple. Hit/miss produce identical layouts.
    struct UbwcCacheEntry {
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint16_t pixel_format = 0u;
        uint32_t sample_count = 0u;
        uint32_t mip_levels = 0u;
        uint32_t layers = 0u;
        NmA8xxUbwcLayout layout{};
        bool valid = false;
    };
    static thread_local UbwcCacheEntry s_cache[8]{};
    const uint32_t h = ((width * 2654435761u) ^ (height * 2246822519u) ^
                        (static_cast<uint32_t>(pixel_format) * 3266489917u) ^
                        (sample_count * 668265263u) ^ (mip_levels << 4u) ^ layers) & 7u;
    auto &ce = s_cache[h];
    if (ce.valid && ce.width == width && ce.height == height &&
        ce.pixel_format == pixel_format && ce.sample_count == sample_count &&
        ce.mip_levels == mip_levels && ce.layers == layers) {
        *dst = ce.layout;
    } else {
        NmEmitStatus st = nm_a8xx_compute_ubwc_layout(
            width, height, pixel_format, sample_count, mip_levels, layers, dst);
        if (st != NM_EMIT_OK) {
            return st;
        }
        ce = {width, height, pixel_format, sample_count, mip_levels, layers, *dst, true};
    }
    if (stride_bytes != dst->pixel_pitch) {
        return NM_EMIT_ERR_INVALID_ALIGNMENT;
    }
    if (check_size && size_bytes < dst->total_bo_bytes) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    return NM_EMIT_OK;
}

NmEmitStatus nm_a8xx_compute_ds_mip_layout(uint32_t width,
                                           uint32_t height,
                                           uint16_t pixel_format,
                                           uint32_t mip_levels,
                                           NmA8xxDsMipLayout *out_layout) {
    if (!out_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    std::memset(out_layout, 0, sizeof(*out_layout));
    uint16_t plane_fmt[2] = {pixel_format, NM_FMT_NONE};
    switch (pixel_format) {
        case NM_FMT_DEPTH32_FLOAT_STENCIL8:
            plane_fmt[0] = NM_FMT_DEPTH32_FLOAT;
            plane_fmt[1] = NM_FMT_STENCIL8;
            break;
        case NM_FMT_DEPTH16_UNORM:
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_STENCIL8:
            break;
        default:
            return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    }
    const uint32_t max_dim = std::max(width, height);
    if (mip_levels == 0u || mip_levels > NM_A8XX_DS_MAX_MIP_LEVELS || (max_dim >> (mip_levels - 1u)) == 0u) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    uint64_t end = 0ULL;
    for (uint32_t plane = 0u; plane < 2u && plane_fmt[plane] != NM_FMT_NONE; ++plane) {
        NmA740Tiled63Layout level0{};
        const NmEmitStatus st = nm_a740_compute_tiled63_layout(width, height, plane_fmt[plane], 1u, 1u, &level0);
        if (st != NM_EMIT_OK) {
            return st;
        }
        for (uint32_t l = 0u; l < mip_levels; ++l) {
            // Mesa fdl_pitch(): from the pitch of level 0, not from the width of level l.
            const uint32_t pitch = align_up_u32(std::max(1u, level0.pixel_pitch >> l), level0.pitch_align_bytes);
            const uint32_t rows = align_up_u32(std::max(1u, height >> l), level0.height_align);
            const uint64_t bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(pitch);
            if (end + bytes > UINT32_MAX) {
                return NM_EMIT_ERR_BOUNDS_OVERFLOW;
            }
            out_layout->level_offset[plane][l] = static_cast<uint32_t>(end);
            out_layout->level_pitch[plane][l] = pitch;
            out_layout->level_size[plane][l] = static_cast<uint32_t>(bytes);
            end += bytes;
        }
        end = align_up_u64(end, NM_A740_UBWC_BASE_ALIGN);
    }
    if (end > UINT32_MAX) {
        return NM_EMIT_ERR_BOUNDS_OVERFLOW;
    }
    out_layout->mip_levels = mip_levels;
    out_layout->layer_size = static_cast<uint32_t>(end);
    return NM_EMIT_OK;
}

NmEmitStatus nm_a8xx_attachment_stencil_plane(const NmRenderPassAttachmentDesc *att,
                                              uint32_t sample_count,
                                              uint64_t *out_stencil_offset,
                                              NmA740Tiled63Layout *out_stencil_layout) {
    if (!att || !out_stencil_offset || !out_stencil_layout) {
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    }
    // The plane as it is without levels: its natural pitch and height, and the end of the depth plane.
    uint64_t depth_end = 0ULL;
    const NmEmitStatus st = nm_a740_compute_d32s8_stencil_plane(
        att->width, att->height, att->stride_bytes, sample_count, &depth_end, out_stencil_layout);
    if (st != NM_EMIT_OK) {
        return st;
    }
    const uint64_t offset = static_cast<uint64_t>(att->clear_value[NM_ATT_DS_STENCIL_OFFSET_4K]) << 12u;
    const uint32_t pitch = att->clear_value[NM_ATT_DS_STENCIL_PITCH];
    if (offset == 0ULL && pitch == 0u) {
        *out_stencil_offset = depth_end;
        return NM_EMIT_OK;
    }
    if (att->pixel_format != NM_FMT_DEPTH32_FLOAT_STENCIL8 || att->layout != NM_LAYOUT_TILED_6_3 ||
        sample_count > 1u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    if (offset < depth_end || pitch < out_stencil_layout->pixel_pitch ||
        (pitch % out_stencil_layout->pitch_align_bytes) != 0u) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ALIGNMENT);
    }
    const uint64_t bytes = align_up_u64(
        static_cast<uint64_t>(out_stencil_layout->pixel_height_aligned) * static_cast<uint64_t>(pitch),
        NM_A740_UBWC_BASE_ALIGN);
    if (bytes > UINT32_MAX || offset > att->size_bytes || bytes > att->size_bytes - offset) {
        return NM_EMIT_FAIL(NM_EMIT_ERR_BOUNDS_OVERFLOW);
    }
    out_stencil_layout->pixel_pitch = pitch;
    out_stencil_layout->layer_size = static_cast<uint32_t>(bytes);
    out_stencil_layout->total_bo_bytes = bytes;
    *out_stencil_offset = offset;
    return NM_EMIT_OK;
}

} // extern "C"

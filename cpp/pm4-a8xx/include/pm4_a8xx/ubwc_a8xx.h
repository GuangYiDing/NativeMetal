/* SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT */
/* Memory layout of compressed (UBWC) colour textures and of depth/stencil textures with levels on Adreno 8xx.
 * The uncompressed tiled layout (nm_a740_compute_tiled63_layout) and the constants are the same as on A7XX. */
#ifndef NATIVE_METAL_UBWC_A8XX_H
#define NATIVE_METAL_UBWC_A8XX_H

#include "pm4_a740/ubwc_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NmA8xxUbwcLayout {
    uint32_t block_width;
    uint32_t block_height;
    uint32_t cpp;
    uint32_t pitchalign_rel;
    uint32_t pixel_pitch;
    uint32_t pixel_height_aligned;
    uint32_t pixel_layer_size;
    uint64_t pixel_offset;
    uint32_t flag_pitch;
    uint32_t flag_height_aligned;
    uint32_t flag_layer_size;
    uint64_t flag_total_bytes;
    uint32_t flag_logw;
    uint32_t flag_logh;
    uint32_t flag_pitch_reg_val;
    uint64_t total_bo_bytes;
    /* NM_A840_UBWC_MIP: appended per-mip tables (Mesa fdl6_layout.c
     * slices[]/ubwc_slices[]). Zero-filled past mip_levels. level_pixel_offset is relative to
     * the pixel plane (BO + pixel_offset); level_flag_offset is relative to the flag plane
     * (BO + layer*flag_layer_size). level_linear[lvl]=1 when the level falls back to LINEAR
     * (Mesa fdl_level_linear: minified width < 16 texels; A7XX/A8XX both carry
     * has_ubwc_linear_mipmap_fallback + supports_linear_mipmap_threshold_in_blocks, and every
     * UBWC format here is 1x1-block, so the threshold is 16 texels). Linear levels carry no
     * flag slice (pitch/offset/size/reg all zero), exactly as in fdl6_layout_image. */
    uint32_t mip_levels;
    uint32_t level_linear[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_pitch[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_pixel_offset[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_pixel_size[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_flag_pitch[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_flag_offset[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_flag_size[NM_A740_UBWC_MAX_MIP_LEVELS];
    uint32_t level_flag_pitch_reg_val[NM_A740_UBWC_MAX_MIP_LEVELS];
} NmA8xxUbwcLayout;

/* NM_A840_UBWC_MIP (default on): mipmapped UBWC layouts (mip_levels > 1) are computed with the
 * Mesa fdl6 per-mip tables above. =0 restores the old refusal of every multi-mip UBWC
 * layout (NM_EMIT_ERR_UNSUPPORTED_FEATURE), byte-for-byte at the stream level. The layout math
 * itself is chip-neutral (Mesa computes one fdl6 UBWC layout for a6xx..a8xx); the gen8 gate
 * lives at texture creation (ObjC), the A8XX descriptor route and the mipgen emitter. */
int nm_a8xx_ubwc_mip_enabled(void);

/* Compute exact Adreno 740 UBWC 4.0 macrotile + flag metadata layout.
 * Returns NM_EMIT_ERR_UNSUPPORTED_FEATURE for ineligible formats/widths/samples. */
NmEmitStatus nm_a8xx_compute_ubwc_layout(uint32_t width,
                                          uint32_t height,
                                          uint16_t pixel_format,
                                          uint32_t sample_count,
                                          uint32_t mip_levels,
                                          uint32_t layers,
                                          NmA8xxUbwcLayout *out_layout);

/* Validate an existing UBWC 4.0 surface BO (4 KiB base VA, exact macrotile pitch,
 * and sufficient backing size when check_size != 0) and compute its layout. */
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
                                            NmA8xxUbwcLayout *out_layout);

#define NM_A8XX_DS_MAX_MIP_LEVELS UINT32_C(15)

/* One layer of a 1x TILE6_3 depth/stencil texture with mip levels, packed as Mesa packs it
 * (fdl/fd6_layout.c, MIT: depth and stencil are tile_all, so every level is tiled; the pitch of level n comes
 * from the pitch of level 0). The sampler finds level n of a plane by itself from level 0 of that plane, so
 * D32F_S8 keeps the levels of one plane together: [D0..Dn][S0..Sn]. Index 0 is the depth plane (or the only
 * plane of D16 / D32F / S8), index 1 the stencil plane of D32F_S8. Offsets are from the start of the layer. */
typedef struct NmA8xxDsMipLayout {
    uint32_t mip_levels;
    uint32_t layer_size;
    uint32_t level_offset[2][NM_A8XX_DS_MAX_MIP_LEVELS];
    uint32_t level_pitch[2][NM_A8XX_DS_MAX_MIP_LEVELS];
    uint32_t level_size[2][NM_A8XX_DS_MAX_MIP_LEVELS];
} NmA8xxDsMipLayout;

NmEmitStatus nm_a8xx_compute_ds_mip_layout(uint32_t width,
                                           uint32_t height,
                                           uint16_t pixel_format,
                                           uint32_t mip_levels,
                                           NmA8xxDsMipLayout *out_layout);

/* A level of such a D32F_S8 texture as an attachment: its stencil plane is not right behind its depth plane.
 * Two words of the depth/stencil attachment's clear_value say where it is (word 0 is the depth clear value,
 * the others are unused by a depth/stencil clear). Both 0: right behind the depth plane, as before. */
#define NM_ATT_DS_STENCIL_OFFSET_4K 1u /* (stencil VA - attachment VA) / 4096 */
#define NM_ATT_DS_STENCIL_PITCH     2u /* bytes */

/* Offset from att->va and layout of the stencil plane of a D32F_S8 TILE6_3 attachment, whichever way it is laid
 * out. A given location is checked against the plane it must hold and against att->size_bytes. */
NmEmitStatus nm_a8xx_attachment_stencil_plane(const NmRenderPassAttachmentDesc *att,
                                              uint32_t sample_count,
                                              uint64_t *out_stencil_offset,
                                              NmA740Tiled63Layout *out_stencil_layout);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_UBWC_A8XX_H */

/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* The rasterizer state that OpenGL has and Metal has not: the width of lines and the size of points whose vertex shader writes
 * none. Apple's OpenGL renderer hands them to the render command encoder (setLineWidth:, setPointSize:); they travel in the upper
 * bits of the flags of NM_CMD_SET_DEPTH_BIAS, which already carries the rest of the rasterizer state, in the fixed-point numbers of
 * the registers. Zero is what Metal draws: lines of one pixel, and a point size that is no part of the command. The sample coverage
 * of OpenGL is here too. */
#ifndef NATIVE_METAL_GL_RASTER_STATE_H
#define NATIVE_METAL_GL_RASTER_STATE_H

#include <stdint.h>

#define NM_DEPTH_BIAS_LINE_SHIFT  8u          /* GRAS_SU_CNTL.LINEHALFWIDTH: half the width, 2 fraction bits, 8 bits */
#define NM_DEPTH_BIAS_LINE_MASK   0xFFu
#define NM_DEPTH_BIAS_POINT_SHIFT 16u         /* GRAS_SU_POINT_SIZE: 4 fraction bits, 16 bits */
#define NM_DEPTH_BIAS_POINT_MASK  0xFFFFu

/* What openGLModeEnabled, which Apple's OpenGL renderer sets on its pipelines, changes in their fixed state: the point size stays out
 * of the pre-baked words. The clip range is Metal's 0..1: the vertex shaders the renderer hands over have converted z already, and
 * Apple's own driver looks at the property only when it compiles the fragment program. */
#define NM_GL_PIPELINE_EXT2_FLAGS NM_EXT2_FLAG_POINT_SIZE_INLINE

/* The widest line and the largest point of the hardware (Turnip: lineWidthRange 1..127.5, GRAS_SU_POINT_MINMAX 1/16..4092). */
#define NM_GL_LINE_WIDTH_MAX 127.5f
#define NM_GL_POINT_SIZE_MAX 4092.0f

/* The bits for a line width; 0 for one pixel, for less and for no number at all. */
static inline uint32_t nm_gl_line_bits(float width) {
    if (!(width > 1.0f)) return 0u;
    if (width > NM_GL_LINE_WIDTH_MAX) width = NM_GL_LINE_WIDTH_MAX;
    const uint32_t half = (uint32_t)(width * 2.0f + 0.5f);
    return half == 2u ? 0u : half << NM_DEPTH_BIAS_LINE_SHIFT;
}

/* The bits for a point size, never 0: a size of one pixel is sent as well, or it could not replace another one. Nothing or less
 * and no number at all are one pixel. */
static inline uint32_t nm_gl_point_bits(float size) {
    if (!(size > 0.0f)) size = 1.0f;
    if (size > NM_GL_POINT_SIZE_MAX) size = NM_GL_POINT_SIZE_MAX;
    const uint32_t fixed = (uint32_t)(size * 16.0f + 0.5f);
    return (fixed ? fixed : 1u) << NM_DEPTH_BIAS_POINT_SHIFT;
}

/* What the emitter reads out of the flags. */
static inline float nm_gl_line_half_width(uint32_t flags) {
    const uint32_t half = (flags >> NM_DEPTH_BIAS_LINE_SHIFT) & NM_DEPTH_BIAS_LINE_MASK;
    return half ? (float)half * 0.25f : 0.5f;
}
static inline int nm_gl_has_point_size(uint32_t flags) { return (flags >> NM_DEPTH_BIAS_POINT_SHIFT) != 0u; }
static inline float nm_gl_point_size(uint32_t flags) {
    const uint32_t fixed = (flags >> NM_DEPTH_BIAS_POINT_SHIFT) & NM_DEPTH_BIAS_POINT_MASK;
    return fixed ? (float)fixed * 0.0625f : 1.0f;
}

/* GL_SAMPLE_COVERAGE (OpenGL 2.1, 4.1.3): as many samples of a pixel are written as the value says, rounded to whole ones; with
 * `invert` the others. Returns the samples that are left alone, of `samples`. A pipeline without it has the value 1. */
static inline uint32_t nm_gl_uncovered_samples(uint32_t samples, float coverage, int invert) {
    const uint32_t all = samples >= 32u ? 0xFFFFFFFFu : (1u << samples) - 1u;
    if (!(coverage > 0.0f)) coverage = 0.0f;
    if (coverage > 1.0f) coverage = 1.0f;
    const uint32_t count = (uint32_t)(coverage * (float)samples + 0.5f);
    const uint32_t written = count >= 32u ? 0xFFFFFFFFu : (1u << count) - 1u;
    return all & (invert ? written : ~written);
}

#endif /* NATIVE_METAL_GL_RASTER_STATE_H */

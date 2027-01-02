// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Wide colour (Metal's BGR10_XR and BGRA10_XR) in programs (word nm-xr10-apps, built in; off with nm-xr10-apps=0 or
// NATIVE_METAL_DISABLE_XR10_APPS=1).
//
// Such a pixel holds a colour as a 10-bit code: (code - 384) / 510, so 384 is 0.0, 894 is 1.0, and a colour may lie outside
// 0..1. The chip has no such format. Its plain 10-10-10-2 format takes the same bits as code / 1023, keeps only 0..1, and
// blends the wrong numbers. So a picture the driver allocates for a program is kept as half-float: the colour itself, and
// filtering, blending and resolving are right without any step in a shader. A window (CAMetalLayer) that asks for wide
// colour gets half-float too, so no picture with codes goes to WindowServer, which would read it on the wrong scale. Only what
// a program hands over or reads back with the processor is converted here, and by the kernels of nm_xr10_copy.ll what it copies
// from or to a buffer or a picture with codes. Pictures of the two sRGB kinds (553, 555) are made elsewhere in the driver; a window
// that asks for one gets half-float with the linear twin of its colour space.
//
// The rule and the two rounding steps of nm_xr10_encode: FlintyLemming/snapdragon-hackintosh-x1, the pixel conversion of its
// Photos module (MIT), written fresh. Pure functions, shared by the front end and its host test.
#ifndef NM_XR10_H
#define NM_XR10_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// MTLPixelFormat numbers. BGRA10_XR has 16-bit lanes B, G, R, A with the code in the upper 10 bits; BGR10_XR has B, G, R from
// bit 0 up and no alpha (it reads as 1).
static constexpr uint64_t kNmMtlRGBA16Float = 115u;
static constexpr uint64_t kNmMtlBGRA10Xr = 552u;
static constexpr uint64_t kNmMtlBGR10Xr = 554u;
static constexpr uint64_t kNmMtlBGRA10XrSrgb = 553u, kNmMtlBGR10XrSrgb = 555u;

static inline bool nm_xr10_is(uint64_t mtl) { return mtl == kNmMtlBGRA10Xr || mtl == kNmMtlBGR10Xr; }
static inline bool nm_xr10_alpha(uint64_t mtl) { return mtl == kNmMtlBGRA10Xr; }
static inline bool nm_xr10_srgb(uint64_t mtl) { return mtl == kNmMtlBGRA10XrSrgb || mtl == kNmMtlBGR10XrSrgb; }
static inline bool nm_xr10_srgb_alpha(uint64_t mtl) { return mtl == kNmMtlBGRA10XrSrgb; }
static inline size_t nm_xr10_bytes(uint64_t mtl) { return nm_xr10_alpha(mtl) ? 8u : 4u; }

// A view of format `view` on a picture of format `parent` (both MTLPixelFormat).
enum NmXr10View : uint8_t {
    NM_XR10_VIEW_NOT_OURS = 0,   // the rule for every other format decides
    NM_XR10_VIEW_AS_PARENT = 1,  // the view reads what the parent is stored as
    NM_XR10_VIEW_REFUSED = 2,    // the stored numbers mean something else in that format
};
static inline NmXr10View nm_xr10_view(uint64_t view, uint64_t parent, bool parent_stored_half) {
    if (nm_xr10_is(parent)) {
        if (view == parent) return NM_XR10_VIEW_AS_PARENT;
        return parent_stored_half ? NM_XR10_VIEW_REFUSED : NM_XR10_VIEW_NOT_OURS;  // not half-float: an imported surface
    }
    // The picture of a window that asked for `view` is half-float.
    return nm_xr10_is(view) && parent == kNmMtlRGBA16Float ? NM_XR10_VIEW_AS_PARENT : NM_XR10_VIEW_NOT_OURS;
}

static inline float nm_xr10_decode(uint32_t code, bool alpha) {
    const float v = (float)((int32_t)code - 384) * (1.0f / 510.0f);
    return !alpha ? v : v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
}
static inline uint32_t nm_xr10_encode(float v, bool alpha) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (v != v) return alpha ? 384u : 0u;
    const float low = alpha ? 0.0f : -384.0f / 510.0f, high = alpha ? 1.0f : 639.0f / 510.0f;
    v = v < low ? low : v > high ? high : v;
    const float offset = v + 384.0f / 510.0f;  // two single-precision steps: they decide where a value halfway between two
    const float scaled = offset * 510.0f;      // codes goes
    return (uint32_t)(scaled + 0.5f);
}

// What a code can hold of a colour that the GPU stores as half-float. A drawn colour is limited in the fragment function
// (NM_AIR_FLAG_XR10_COLOR_MASK), the colour that clears a target here.
static inline double nm_xr10_limit(double v, bool alpha) {
    const double low = alpha ? 0.0 : -384.0 / 510.0, high = alpha ? 1.0 : 639.0 / 510.0;
    return !(v > low) ? low : v > high ? high : v;  // not a number: the lowest, as in nm_xr10_encode
}

// One pixel between a program's bytes and half-float R, G, B, A. No alignment is assumed.
static inline void nm_xr10_pixel_to_half(uint64_t mtl, const uint8_t *in, uint8_t *out) {
    const bool wide = nm_xr10_alpha(mtl);
    uint64_t w = 0;
    memcpy(&w, in, nm_xr10_bytes(mtl));
    const uint32_t first = wide ? 6u : 0u, step = wide ? 16u : 10u;
    const _Float16 half[4] = {
        (_Float16)nm_xr10_decode((uint32_t)(w >> (first + 2u * step)) & 1023u, false),
        (_Float16)nm_xr10_decode((uint32_t)(w >> (first + step)) & 1023u, false),
        (_Float16)nm_xr10_decode((uint32_t)(w >> first) & 1023u, false),
        wide ? (_Float16)nm_xr10_decode((uint32_t)(w >> 54u) & 1023u, true) : (_Float16)1.0f,
    };
    memcpy(out, half, sizeof(half));
}
static inline void nm_xr10_pixel_from_half(uint64_t mtl, const uint8_t *in, uint8_t *out) {
    _Float16 half[4];
    memcpy(half, in, sizeof(half));
    const uint64_t r = nm_xr10_encode((float)half[0], false), g = nm_xr10_encode((float)half[1], false);
    const uint64_t b = nm_xr10_encode((float)half[2], false);
    const uint64_t w = nm_xr10_alpha(mtl)
                           ? (b << 6) | (g << 22) | (r << 38) | ((uint64_t)nm_xr10_encode((float)half[3], true) << 54)
                           : b | (g << 10) | (r << 20);
    memcpy(out, &w, nm_xr10_bytes(mtl));
}

// A region of w x h x d pixels between a program's layout (`row` and `image` bytes apart; 0: close together, as in
// -replaceRegion:) and close-packed half-float. False, and nothing written: the numbers do not fit together.
static inline bool nm_xr10_region(uint64_t mtl, bool to_half, size_t w, size_t h, size_t d, uint8_t *program, size_t row,
                                  size_t image, uint8_t *half) {
    if (!nm_xr10_is(mtl) || !program || !half || w == 0 || h == 0 || d == 0 || w > 1u << 20 || h > 1u << 20 || d > 1u << 20)
        return false;
    const size_t n = nm_xr10_bytes(mtl);
    if (row == 0) row = w * n;
    if (row < w * n || h > SIZE_MAX / 2u / row) return false;
    if (image == 0) image = row * h;
    if (d > 1u && (image < row * h || d > SIZE_MAX / 2u / image)) return false;
    for (size_t z = 0; z < d; ++z)
        for (size_t y = 0; y < h; ++y) {
            uint8_t *p = program + z * image + y * row, *q = half + (z * h + y) * w * 8u;
            for (size_t x = 0; x < w; ++x, p += n, q += 8u) {
                if (to_half) nm_xr10_pixel_to_half(mtl, p, q);
                else nm_xr10_pixel_from_half(mtl, q, p);
            }
        }
    return true;
}

// A copy between a buffer with a program's codes and a picture that is stored as half-float: a kernel of nm_xr10_copy.ll
// converts between that buffer and one with half-float pixels, which is what the picture is copied from or to.
struct NmXr10CopyParams {
    uint32_t words;                  // of a pixel's codes
    uint32_t row, image;             // from one to the next, in words of 32 bits
    uint32_t half_row, half_image;   // the same between the half-float pixels, in pixels
};
// The numbers for w x h x d pixels from `offset` on in a buffer of `length` bytes. `row` and `image` may be 0, then they are close
// together; `half_bytes` is what the other buffer needs. False: the region is not inside the buffer, or it is not at whole words.
static inline bool nm_xr10_copy_params(uint64_t mtl, uint64_t w, uint64_t h, uint64_t d, uint64_t offset, uint64_t row, uint64_t image,
                                       uint64_t length, NmXr10CopyParams *p, uint64_t *half_bytes) {
    if (!nm_xr10_is(mtl) || w == 0 || h == 0 || d == 0 || w > 1u << 14 || h > 1u << 14 || d > 1u << 14) return false;
    const uint64_t n = nm_xr10_bytes(mtl);
    if (row == 0) row = w * n;
    if (image == 0 || d == 1u) image = row * h;  // one image: the distance to the next means nothing
    if (row < w * n || row > UINT32_MAX || image < row * h || image / 4u > UINT32_MAX || ((offset | row | image) & 3u) != 0) return false;
    const uint64_t last = (d - 1u) * image + (h - 1u) * row + w * n;
    if (offset > length || last > length - offset || last / 4u > UINT32_MAX) return false;
    const uint64_t half_row = (w + 7u) & ~7ull;  // 64 bytes, what the copy engine wants
    *p = {(uint32_t)(n / 4u), (uint32_t)(row / 4u), (uint32_t)(image / 4u), (uint32_t)half_row, (uint32_t)(half_row * h)};
    *half_bytes = half_row * h * d * 8u;
    return true;
}

#endif  // NM_XR10_H

// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's private two-plane YCbCr formats over a video IOSurface.
//
// Core Animation asks for them when it shows a video or a moving wallpaper. A texture of such a format reads either
//   colours (500..507, 520..523): the surface's Y'CbCr through its own matrix and range, as R'G'B', or
//   codes (540..545): the three numbers as they are stored, red Cr, green Y', blue Cb.
// Adreno samples the two planes of a 4:2:0 surface as one texture, but has no matrix. So codes of 4:2:0 are read in place,
// and everything else goes through a small render pass into an RGB picture (nm_ycbcr_2p_metallib.h).
//
// What the formats mean: yzddmr6/onepluspad-2pro-macos, NativeBridgeMetalFrontend.mm (BSD-2-Clause-Patent). Matrices and
// ranges: ITU-T H.273, tables 4 and equations 8.3. Pure functions, shared by the front end and its host test.
#ifndef NM_YCBCR_H
#define NM_YCBCR_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum NmYCbCrKind : uint8_t {
    NM_YCBCR_NOT_OURS = 0,
    NM_YCBCR_IN_PLACE = 1,  // the hardware's two-plane texture gives the answer
    NM_YCBCR_CONVERT = 2,   // through the RGB picture
};

struct NmYCbCrRequest {
    NmYCbCrKind kind;
    uint8_t bits;          // 8, or 10 in the upper bits of 16
    bool halfWidth, halfHeight;  // of the second plane
    bool full;             // range of the codes
    bool codes;            // Cr, Y', Cb as they are
    bool srgb;             // the colours are decoded once more, as with any _sRGB format
};

// `mtl`: MTLPixelFormat, `fourcc`: IOSurfaceGetPixelFormat. Only surfaces with rows of plain pixels; the compressed kinds have
// other four-character codes. A format whose layout is not that of the surface is not ours.
static inline NmYCbCrRequest nm_ycbcr_request(uint64_t mtl, uint32_t fourcc) {
    NmYCbCrRequest r{};
    static const struct { char name[5]; uint8_t bits, sub; bool full; } kSurfaces[] = {
        {"420v", 8, 2, false}, {"420f", 8, 2, true}, {"422v", 8, 1, false}, {"422f", 8, 1, true},
        {"444v", 8, 0, false}, {"444f", 8, 0, true}, {"x420", 10, 2, false}, {"xf20", 10, 2, true},
        {"x422", 10, 1, false}, {"xf22", 10, 1, true}, {"x444", 10, 0, false}, {"xf44", 10, 0, true},
    };
    uint8_t bits = 0, sub = 0;
    switch (mtl) {
        case 500: case 502: case 503: bits = 8; sub = (mtl == 500) ? 2 : (mtl == 502) ? 1 : 0; break;
        case 520: case 522: case 523: bits = 8; sub = (mtl == 520) ? 2 : (mtl == 522) ? 1 : 0; r.srgb = true; break;
        case 505: case 506: case 507: bits = 10; sub = (uint8_t)(507 - mtl); break;
        case 540: case 541: case 542: bits = 8; sub = (uint8_t)(542 - mtl); r.codes = true; break;
        case 543: case 544: case 545: bits = 10; sub = (uint8_t)(545 - mtl); r.codes = true; break;
        default: return NmYCbCrRequest{};
    }
    for (const auto &s : kSurfaces) {
        const uint32_t name = (uint32_t)(uint8_t)s.name[0] << 24 | (uint32_t)(uint8_t)s.name[1] << 16 |
                              (uint32_t)(uint8_t)s.name[2] << 8 | (uint32_t)(uint8_t)s.name[3];
        if (name != fourcc) continue;
        if (s.bits != bits || s.sub != sub) break;
        r.kind = (r.codes && sub == 2) ? NM_YCBCR_IN_PLACE : NM_YCBCR_CONVERT;
        r.bits = bits;
        r.halfWidth = sub != 0;
        r.halfHeight = sub == 2;
        r.full = s.full;
        return r;
    }
    return NmYCbCrRequest{};
}

// Argument of the shader nm_ycbcr_fs, 48 bytes.
struct NmYCbCrParams {
    float scale[4];  // Y' at black, 1 / its range; Cb and Cr at grey, 1 / their range
    float mat[4];    // Cr in red, Cb in green, Cr in green, Cb in blue
    float extra[4];  // from the texture's 0..1 to code / highest code; 1: codes, no matrix
};

// `matrix`: the surface's IOSurfaceYCbCrMatrix, null if it has none (BT.601, as in Core Video).
static inline NmYCbCrParams nm_ycbcr_params(const NmYCbCrRequest &r, const char *matrix) {
    double kr = 0.299, kb = 0.114;
    if (matrix) {
        static const struct { const char *name; double kr, kb; } kMatrices[] = {
            {"ITU_R_709_2", 0.2126, 0.0722},
            {"ITU_R_2020", 0.2627, 0.0593},
            {"SMPTE_240M_1995", 0.212, 0.087},
            {"P3_D65", 0.2289745641, 0.0792869141},
            {"DCI_P3", 0.2094916779, 0.0689130679},
        };
        for (const auto &m : kMatrices)
            if (strcmp(matrix, m.name) == 0) { kr = m.kr; kb = m.kb; }
    }
    const double kg = 1.0 - kr - kb, unit = (double)(1u << (r.bits - 8u)), top = 256.0 * unit - 1.0;
    NmYCbCrParams p{};
    p.scale[0] = r.full ? 0.0f : (float)(16.0 * unit / top);
    p.scale[1] = r.full ? 1.0f : (float)(top / (219.0 * unit));
    p.scale[2] = (float)(128.0 * unit / top);
    p.scale[3] = r.full ? 1.0f : (float)(top / (224.0 * unit));
    p.mat[0] = (float)(2.0 * (1.0 - kr));
    p.mat[1] = (float)(-2.0 * (1.0 - kb) * kb / kg);
    p.mat[2] = (float)(-2.0 * (1.0 - kr) * kr / kg);
    p.mat[3] = (float)(2.0 * (1.0 - kb));
    p.extra[0] = (r.bits == 8u) ? 1.0f : (float)(65535.0 / (top * 64.0));
    p.extra[1] = r.codes ? 1.0f : 0.0f;
    return p;
}

// A sum over `grid` x `grid` spots of a plane, to notice a new picture in a surface whose seed did not change. `rowBytes` bytes
// of each of `height` rows are pixels. Start with kNmYCbCrSumStart, then add the second plane to the first one's sum.
static constexpr uint64_t kNmYCbCrSumStart = 14695981039346656037ULL;
static inline uint64_t nm_ycbcr_sum(uint64_t sum, const void *plane, size_t stride, size_t rowBytes, size_t height, size_t grid) {
    const uint8_t *base = static_cast<const uint8_t *>(plane);
    if (!base || rowBytes < 4u || rowBytes > stride || height == 0u) return sum;
    const size_t rows = height < grid ? height : grid, words = rowBytes / 4u, columns = words < grid ? words : grid;
    for (size_t y = 0; y < rows; ++y) {
        const uint8_t *row = base + ((2u * y + 1u) * height / (2u * rows)) * stride;
        for (size_t x = 0; x < columns; ++x) {
            uint32_t word;
            memcpy(&word, row + ((2u * x + 1u) * words / (2u * columns)) * 4u, sizeof(word));
            sum = (sum ^ word) * 1099511628211ULL;
        }
    }
    return sum;
}

#endif  // NM_YCBCR_H

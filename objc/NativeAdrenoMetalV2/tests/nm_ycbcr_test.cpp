// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of the two-plane YCbCr formats (nm_ycbcr.h): which request goes which way, and the numbers for the shader against
// the codes of 100 % colour bars after the ITU recommendations. Build and run:
//   c++ -std=c++20 -Wall -Wextra tests/nm_ycbcr_test.cpp -o /tmp/nm_ycbcr_test && /tmp/nm_ycbcr_test
#include "../nm_ycbcr.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
static uint32_t code(const char *s) {
    return (uint32_t)s[0] << 24 | (uint32_t)s[1] << 16 | (uint32_t)s[2] << 8 | (uint32_t)s[3];
}

struct Rgb { double c[3]; };
// What nm_ycbcr_fs does with the numbers that the textures give (8 bits: code / 255, 10 bits: code * 64 / 65535).
static Rgb shade(const NmYCbCrParams &p, unsigned bits, unsigned y, unsigned cb, unsigned cr) {
    const double one = bits == 8 ? 255.0 : 65535.0 / 64.0;
    const double Y = y / one * p.extra[0], B = cb / one * p.extra[0], R = cr / one * p.extra[0];
    Rgb out;
    if (p.extra[1] > 0.5f) {
        out = {{R, Y, B}};
    } else {
        const double l = (Y - p.scale[0]) * p.scale[1], b = (B - p.scale[2]) * p.scale[3], r = (R - p.scale[2]) * p.scale[3];
        out = {{l + p.mat[0] * r, l + p.mat[1] * b + p.mat[2] * r, l + p.mat[3] * b}};
    }
    for (double &c : out.c) c = std::fmin(1.0, std::fmax(0.0, c));
    return out;
}

struct Bar { unsigned y, cb, cr; double r, g, b; };
static void bars(const char *what, const NmYCbCrRequest &r, const char *matrix, const std::vector<Bar> &list) {
    const NmYCbCrParams p = nm_ycbcr_params(r, matrix);
    const double tolerance = 1.6 / 219.0 / (r.bits == 10 ? 4.0 : 1.0);  // the bars' codes are rounded
    for (const Bar &b : list) {
        const Rgb got = shade(p, r.bits, b.y, b.cb, b.cr);
        const double want[3] = {b.r, b.g, b.b};
        for (int i = 0; i < 3; ++i) {
            if (std::fabs(got.c[i] - want[i]) > tolerance) {
                ++failures;
                std::fprintf(stderr, "FAIL: %s: code %u %u %u gives %.4f %.4f %.4f\n", what, b.y, b.cb, b.cr, got.c[0], got.c[1], got.c[2]);
                break;
            }
        }
    }
}

int main() {
    // Every pair of a format and a surface: exactly those with the same depth and layout are taken.
    const char *surfaces[] = {"420v", "420f", "422v", "422f", "444v", "444f", "x420", "xf20", "x422", "xf22", "x444", "xf44"};
    const unsigned formats[][3] = {{500, 520, 540}, {502, 522, 541}, {503, 523, 542}, {505, 0, 543}, {506, 0, 544}, {507, 0, 545}};
    int taken = 0;
    for (unsigned mtl = 0; mtl < 700; ++mtl) {
        for (int s = 0; s < 12; ++s) {
            const NmYCbCrRequest r = nm_ycbcr_request(mtl, code(surfaces[s]));
            const auto &f = formats[s / 2];
            const bool want = mtl != 0 && (mtl == f[0] || mtl == f[1] || mtl == f[2]);
            check((r.kind != NM_YCBCR_NOT_OURS) == want, "a format goes with the surfaces of its own layout");
            if (!want) continue;
            ++taken;
            check(r.full == ((s & 1) != 0) && r.bits == (s < 6 ? 8 : 10), "range and depth");
            check(r.halfWidth == ((s / 2) % 3 != 2) && r.halfHeight == ((s / 2) % 3 == 0), "size of the second plane");
            check(r.codes == (mtl >= 540) && r.srgb == (mtl >= 520 && mtl < 540), "codes and sRGB");
            check((r.kind == NM_YCBCR_IN_PLACE) == (mtl == 540 || mtl == 543), "only codes of 4:2:0 are read in place");
        }
    }
    check(taken == 30, "fifteen formats, two ranges each");
    check(nm_ycbcr_request(500, code("BGRA")).kind == NM_YCBCR_NOT_OURS, "not a video surface");
    check(nm_ycbcr_request(500, code("&8v0")).kind == NM_YCBCR_NOT_OURS, "compressed planes");
    check(nm_ycbcr_request(505, code("&xv0")).kind == NM_YCBCR_NOT_OURS, "compressed planes, 10 bits");

    // 100 % colour bars: BT.709 and BT.601 in 8 bits, BT.2020 in 10 bits; white and black in full range.
    bars("BT.709", nm_ycbcr_request(500, code("420v")), "ITU_R_709_2",
         {{235, 128, 128, 1, 1, 1}, {219, 16, 138, 1, 1, 0}, {188, 154, 16, 0, 1, 1}, {173, 42, 26, 0, 1, 0},
          {78, 214, 230, 1, 0, 1}, {63, 102, 240, 1, 0, 0}, {32, 240, 118, 0, 0, 1}, {16, 128, 128, 0, 0, 0}});
    const std::vector<Bar> sd = {{235, 128, 128, 1, 1, 1}, {210, 16, 146, 1, 1, 0}, {170, 166, 16, 0, 1, 1}, {145, 54, 34, 0, 1, 0},
                                 {106, 202, 222, 1, 0, 1}, {81, 90, 240, 1, 0, 0}, {41, 240, 110, 0, 0, 1}, {16, 128, 128, 0, 0, 0}};
    bars("BT.601", nm_ycbcr_request(503, code("444v")), "ITU_R_601_4", sd);
    bars("no matrix is BT.601", nm_ycbcr_request(502, code("422v")), nullptr, sd);
    // BT.2020 the other way round, with the numbers of its table 4: colour to 10-bit code.
    std::vector<Bar> uhd;
    for (int i = 0; i < 8; ++i) {
        const double r = i & 1, g = i >> 1 & 1, b = i >> 2 & 1, y = 0.2627 * r + 0.6780 * g + 0.0593 * b;
        uhd.push_back({(unsigned)std::lround((219 * y + 16) * 4), (unsigned)std::lround((224 * (b - y) / 1.8814 + 128) * 4),
                       (unsigned)std::lround((224 * (r - y) / 1.4746 + 128) * 4), r, g, b});
    }
    bars("BT.2020", nm_ycbcr_request(505, code("x420")), "ITU_R_2020", uhd);
    bars("full range", nm_ycbcr_request(500, code("420f")), "ITU_R_709_2", {{255, 128, 128, 1, 1, 1}, {0, 128, 128, 0, 0, 0}});
    bars("full range, 10 bits", nm_ycbcr_request(505, code("xf20")), "ITU_R_2020", {{1023, 512, 512, 1, 1, 1}, {0, 512, 512, 0, 0, 0}});
    bars("codes", nm_ycbcr_request(542, code("444v")), "ITU_R_709_2", {{51, 102, 204, 204 / 255., 51 / 255., 102 / 255.}});
    bars("codes, 10 bits", nm_ycbcr_request(545, code("x444")), nullptr, {{1023, 0, 341, 341 / 1023., 1, 0}});

    // The sum sees a new picture and does not read the space behind the rows.
    std::vector<uint8_t> plane(256 * 64, 7);
    const uint64_t before = nm_ycbcr_sum(kNmYCbCrSumStart, plane.data(), 256, 200, 64, 16);
    for (size_t y = 0; y < 64; ++y) for (size_t x = 200; x < 256; ++x) plane[y * 256 + x] = 9;
    check(nm_ycbcr_sum(kNmYCbCrSumStart, plane.data(), 256, 200, 64, 16) == before, "the space behind the rows does not count");
    for (size_t y = 0; y < 64; ++y) for (size_t x = 0; x < 200; ++x) plane[y * 256 + x] = 8;
    check(nm_ycbcr_sum(kNmYCbCrSumStart, plane.data(), 256, 200, 64, 16) != before, "a new picture changes the sum");
    check(nm_ycbcr_sum(5, plane.data(), 4, 2, 1, 16) == 5, "a plane too small to look at");
    std::vector<uint8_t> tiny(4, 1);
    check(nm_ycbcr_sum(5, tiny.data(), 4, 4, 1, 16) != 5, "one word");

    if (failures) return std::fprintf(stderr, "nm_ycbcr_test: %d failures\n", failures), 1;
    std::printf("nm_ycbcr_test: PASS\n");
    return 0;
}

// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Host test of the wide-colour (XR10) rules and pixel conversion (nm_xr10.h): every code, every half-float number, what a
// view may be, and regions with gaps between rows and images. Build and run:
//   c++ -std=c++20 -Wall -Wextra tests/nm_xr10_test.cpp -o /tmp/nm_xr10_test && /tmp/nm_xr10_test
#include "../nm_xr10.h"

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
static _Float16 half(uint16_t b) {
    _Float16 v;
    memcpy(&v, &b, 2);
    return v;
}
static const uint8_t *in(const void *p) { return static_cast<const uint8_t *>(p); }
static uint8_t *out(void *p) { return static_cast<uint8_t *>(p); }

int main() {
    // The three codes that show a wrong scale at once: 384 is 0, 894 is 1, 1023 is about 1.25.
    check(nm_xr10_decode(384u, false) == 0.0f, "code 384 is 0");
    check((_Float16)nm_xr10_decode(894u, false) == (_Float16)1.0f, "code 894 is 1");
    check(std::fabs(nm_xr10_decode(1023u, false) - 639.0f / 510.0f) < 1e-6f, "code 1023 is 639/510");
    check(nm_xr10_decode(0u, true) == 0.0f && nm_xr10_decode(1023u, true) == 1.0f, "alpha stays in 0..1");
    check(nm_xr10_encode(-9.0f, false) == 0u && nm_xr10_encode(9.0f, false) == 1023u, "colour is cut to the codes");
    check(nm_xr10_encode(-1.0f, true) == 384u && nm_xr10_encode(2.0f, true) == 894u, "alpha codes are 384..894");
    check(nm_xr10_encode(NAN, false) == 0u && nm_xr10_encode(NAN, true) == 384u, "not a number");

    for (const bool alpha : {false, true})
        for (const double v : {-20.0, -1.0, -0.7, 0.0, 0.5, 1.0, 1.2, 1.5, 100.0, (double)NAN, (double)INFINITY, -(double)INFINITY}) {
            const uint32_t c = nm_xr10_encode((float)v, alpha);
            check(nm_xr10_encode((float)nm_xr10_limit(v, alpha), alpha) == c, "a limited colour has the same code");
            check(std::fabs(nm_xr10_limit(v, alpha) - nm_xr10_decode(c, alpha)) < 0.51 / 510.0, "and is what that code stands for");
        }

    // Every code survives the way through half-float, and the order of the values is kept.
    for (uint32_t c = 0; c < 1024u; ++c) {
        const _Float16 v = (_Float16)nm_xr10_decode(c, false);
        check(nm_xr10_encode((float)v, false) == c, "code -> half -> code");
        if (c > 0u) check(v > (_Float16)nm_xr10_decode(c - 1u, false), "values rise with the code");
    }
    // Every half-float number: the nearest code (either one where two are equally near), never out of range.
    for (uint32_t b = 0; b < 65536u; ++b) {
        const float v = (float)half((uint16_t)b);
        const uint32_t c = nm_xr10_encode(v, false), a = nm_xr10_encode(v, true);
        check(c < 1024u && a >= 384u && a <= 894u, "code in range");
        if (v == v && v > -384.0f / 510.0f && v < 639.0f / 510.0f)
            check(std::fabs((double)v * 510.0 + 384.0 - (double)c) <= 0.50001, "nearest code");
    }

    // Pixels: the places of the lanes, alpha, and the two spare bits.
    const uint32_t red = (894u << 20) | (384u << 10) | 384u, spare = red | (3u << 30);
    _Float16 p[4];
    nm_xr10_pixel_to_half(kNmMtlBGR10Xr, in(&red), out(p));
    check(p[0] == (_Float16)1.0f && p[1] == (_Float16)0.0f && p[2] == (_Float16)0.0f && p[3] == (_Float16)1.0f, "red of BGR10_XR");
    nm_xr10_pixel_to_half(kNmMtlBGR10Xr, in(&spare), out(p));
    check(p[0] == (_Float16)1.0f && p[3] == (_Float16)1.0f, "the spare bits are ignored");
    uint32_t back = 0xFFFFFFFFu;
    p[3] = (_Float16)0.0f;
    nm_xr10_pixel_from_half(kNmMtlBGR10Xr, in(p), out(&back));
    check(back == red, "back to BGR10_XR, spare bits zero");
    const uint64_t blue = (894ull << 6) | (384ull << 22) | (384ull << 38) | (639ull << 54);
    nm_xr10_pixel_to_half(kNmMtlBGRA10Xr, in(&blue), out(p));
    check(p[2] == (_Float16)1.0f && p[0] == (_Float16)0.0f && p[3] == (_Float16)0.5f, "blue and half alpha of BGRA10_XR");
    uint64_t back64 = ~0ull;
    nm_xr10_pixel_from_half(kNmMtlBGRA10Xr, in(p), out(&back64));
    check(back64 == blue, "back to BGRA10_XR");

    // Regions: odd addresses, rows and images with gaps that stay untouched, and refused sizes.
    for (const uint64_t f : {kNmMtlBGRA10Xr, kNmMtlBGR10Xr}) {
        const size_t n = nm_xr10_bytes(f), w = 5, h = 3, d = 2, row = w * n + 7, image = row * h + 13;
        std::vector<uint8_t> src(1 + image * d, 0xA5), dst(1 + image * d, 0x5A), mid(w * h * d * 8);
        uint32_t c = 1;
        for (size_t z = 0; z < d; ++z)
            for (size_t y = 0; y < h; ++y)
                for (size_t x = 0; x < w; ++x, c = (c * 37u + 11u) & 1023u) {
                    const uint64_t b = c, g = (c * 5u) & 1023u, r = (c * 11u) & 1023u, al = 384u + c % 511u;
                    const uint64_t px = n == 8 ? (b << 6) | (g << 22) | (r << 38) | (al << 54) : b | (g << 10) | (r << 20);
                    memcpy(src.data() + 1 + z * image + y * row + x * n, &px, n);
                }
        check(nm_xr10_region(f, true, w, h, d, src.data() + 1, row, image, mid.data()), "region to half");
        check(nm_xr10_region(f, false, w, h, d, dst.data() + 1, row, image, mid.data()), "region from half");
        bool same = dst[0] == 0x5A, gaps = true;
        for (size_t i = 0; i < image * d; ++i) {
            const size_t inImage = i % image;
            const bool pixel = inImage < row * h && inImage % row < w * n;
            if (pixel) same = same && src[1 + i] == dst[1 + i];
            else gaps = gaps && dst[1 + i] == 0x5A;
        }
        check(same, "region there and back");
        check(gaps, "gaps untouched");
        check(!nm_xr10_region(f, true, w, h, d, src.data(), w * n - 1, image, mid.data()), "a row that is too short");
        check(!nm_xr10_region(f, true, w, h, d, src.data(), row, row * h - 1, mid.data()), "an image that is too short");
        check(!nm_xr10_region(f, true, 0, h, d, src.data(), row, image, mid.data()), "an empty region");
        check(!nm_xr10_region(f, true, (size_t)1 << 40, h, d, src.data(), 0, 0, mid.data()), "a size that overflows");
        std::vector<uint8_t> tight(w * h * n);
        check(nm_xr10_region(f, false, w, h, 1, tight.data(), 0, 0, mid.data()) && !memcmp(tight.data(), src.data() + 1, w * n),
              "close-packed");
    }
    check(!nm_xr10_region(80u, true, 1, 1, 1, out(&back), 0, 0, out(p)), "another format");

    // The numbers for the kernels that convert on the GPU (their arithmetic: cpp/air-to-nir/tests/test_xr10_copy.cpp).
    NmXr10CopyParams q{};
    uint64_t bytes = 0;
    check(nm_xr10_copy_params(kNmMtlBGR10Xr, 37, 19, 1, 0, 0, 0, 37 * 19 * 4, &q, &bytes) && q.words == 1 && q.row == 37 &&
              q.image == 37 * 19 && q.half_row == 40 && q.half_image == 40 * 19 && bytes == 40 * 19 * 8,
          "close-packed BGR10_XR");
    check(nm_xr10_copy_params(kNmMtlBGRA10Xr, 8, 4, 3, 256, 80, 400, 256 + 2 * 400 + 3 * 80 + 64, &q, &bytes) && q.words == 2 &&
              q.row == 20 && q.image == 100 && q.half_row == 8 && q.half_image == 32 && bytes == 3 * 32 * 8,
          "BGRA10_XR with gaps, the last row ends with the buffer");
    check(!nm_xr10_copy_params(kNmMtlBGRA10Xr, 8, 4, 3, 256, 80, 400, 256 + 2 * 400 + 3 * 80 + 63, &q, &bytes), "one byte too few");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 1, 1, 17, 0, 0, 16, &q, &bytes), "an offset behind the end");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 2, 1, 2, 16, 0, 64, &q, &bytes), "an offset inside a word");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 2, 1, 0, 18, 0, 64, &q, &bytes), "a row that ends inside a word");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 2, 1, 0, 12, 0, 64, &q, &bytes), "a row shorter than its pixels");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 2, 2, 0, 16, 28, 64, &q, &bytes), "an image shorter than its rows");
    check(nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 2, 1, 0, 16, 28, 32, &q, &bytes) && q.image == 8, "of one image its size does not matter");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 0, 2, 1, 0, 16, 0, 64, &q, &bytes), "nothing to copy");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, UINT64_MAX / 2, 2, 1, 0, 0, 0, 64, &q, &bytes), "a width that overflows");
    check(!nm_xr10_copy_params(kNmMtlBGR10Xr, 4, 2, 2, 0, 16, UINT64_MAX - 3, UINT64_MAX, &q, &bytes), "an image that overflows");
    check(!nm_xr10_copy_params(80u, 4, 2, 1, 0, 16, 0, 64, &q, &bytes), "another format for the kernels");

    // Which formats are meant, and what a view may be.
    for (uint64_t f = 0; f < 700; ++f)
        if (f != 552 && f != 554)
            check(!nm_xr10_is(f) && nm_xr10_view(f, f, false) == NM_XR10_VIEW_NOT_OURS && nm_xr10_view(f, 80, false) == NM_XR10_VIEW_NOT_OURS,
                  "every other format as before");
    check(nm_xr10_view(554, 554, true) == NM_XR10_VIEW_AS_PARENT && nm_xr10_view(554, 554, false) == NM_XR10_VIEW_AS_PARENT, "same format");
    check(nm_xr10_view(555, 554, true) == NM_XR10_VIEW_REFUSED && nm_xr10_view(115, 554, true) == NM_XR10_VIEW_REFUSED &&
              nm_xr10_view(554, 552, true) == NM_XR10_VIEW_REFUSED,
          "half-float seen as something else");
    check(nm_xr10_view(555, 554, false) == NM_XR10_VIEW_NOT_OURS && nm_xr10_view(554, 555, false) == NM_XR10_VIEW_NOT_OURS,
          "10-bit pictures keep the rule of before");
    check(nm_xr10_view(554, 115, true) == NM_XR10_VIEW_AS_PARENT && nm_xr10_view(552, 115, true) == NM_XR10_VIEW_AS_PARENT,
          "the picture of a wide-colour window");

    if (failures == 0) std::printf("PASS: nm_xr10\n");
    return failures == 0 ? 0 : 1;
}

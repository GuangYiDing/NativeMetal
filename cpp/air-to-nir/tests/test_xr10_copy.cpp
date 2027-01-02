// SPDX-License-Identifier: BSD-2-Clause-Patent
// The kernels that convert between the 10-bit codes of BGR10_XR and BGRA10_XR and half-float when a buffer is copied to such a
// picture or back (objc/NativeAdrenoMetalV2/nm_xr10_copy.ll): read out of the library in the front end, compiled by the real
// pipeline for an Adreno 829 and run on the CPU just before ir3 takes over. For every code and every half-float number they must
// give the bytes of the conversion on the processor (nm_xr10.h), and leave the gaps between rows and images alone.
#include "../../../objc/NativeAdrenoMetalV2/nm_xr10.h"
#include "../../../objc/NativeAdrenoMetalV2/nm_xr10_copy_metallib.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "air_to_nir/mtlb_parser.hpp"
#include "kernel_run.hpp"

#include <cstdio>

using namespace nm::air;
using namespace nm::air::test;

namespace {

int g_failed = 0;
void check(const std::string &wrong, const std::string &name) {
    std::printf("[%s] %s%s%s\n", wrong.empty() ? "PASS" : "FAIL", name.c_str(), wrong.empty() ? "" : ": ", wrong.c_str());
    g_failed += !wrong.empty();
}

using Buffers = std::array<Bytes, 2>; // The codes and the half-float pixels

// Runs `kernel` over a grid of w x h x d threads and returns both buffers as they are afterwards.
std::string dispatch(const char *kernel, uint32_t w, uint32_t h, uint32_t d, const NmXr10CopyParams &params, Buffers &buffers) {
    MtlbArchive library;
    std::string error;
    if (!parse_mtlb(kNmV2Xr10CopyMetallib, sizeof(kNmV2Xr10CopyMetallib), true, library, error)) return "library: " + error;
    const MtlbFunctionEntry *function = library.find_function(kernel);
    AirModule module;
    if (!function || !parse_air_bitcode(function->bitcode_ptr, function->bitcode_size, module, error) || !parse_air_metadata(module, error))
        return "function: " + error;
    if (module.fast_math_enabled) return "compiled with fast math";
    for (const AirEntryPointMeta &entry : module.entries) {
        if (entry.func_name != kernel) continue;
        LoweringOptions opts;
        opts.inspect_nir = [&](const nir_shader *nir) {
            NirExec exec;
            exec.grid = {w, h, d};
            exec.workgroup_size = {64, 1, 1};
            exec.num_workgroups = {(w + 63) / 64, h, d};
            const std::array<size_t, 2> size = {buffers[0].size(), buffers[1].size()};
            for (uint32_t i = 0; i < 2; ++i) {
                exec.buffers[i] = buffers[i];
                exec.buffers[i].resize((size[i] + 15) & ~size_t(15));
            }
            exec.buffers[2].resize(32);
            std::memcpy(exec.buffers[2].data(), &params, sizeof(params));
            nir_shader *s = nir_shader_clone(nullptr, nir);
            nir_index_ssa_defs(nir_shader_get_entrypoint(s));
            if (!exec.run(s)) error = exec.error;
            ralloc_free(s);
            for (uint32_t i = 0; i < 2; ++i) {
                buffers[i] = exec.buffers[i];
                buffers[i].resize(size[i]);
            }
        };
        const LoweringResult r = compile_air_entry_to_ir3(test_compiler(NM_AIR_CHIP_ADRENO_829), NM_AIR_CHIP_ADRENO_829, module, entry, opts);
        return r.status == NM_AIR_OK ? error : "refused: " + r.error_detail;
    }
    return "no such kernel";
}

std::string differ(const Bytes &got, const Bytes &want, const char *what) {
    for (size_t i = 0; i < want.size(); ++i)
        if (got[i] != want[i]) return std::string(what) + " differ at byte " + std::to_string(i) + ": " + std::to_string(got[i]) + ", not " + std::to_string(want[i]);
    return "";
}

// Rows of w pixels and two images, both with gaps. Half-float: rows of whole 64 bytes, nothing between the images.
struct Shape {
    uint64_t format;
    uint32_t w, h, d;
    size_t pixel, row, image;
    NmXr10CopyParams params{};
    uint64_t half_bytes = 0;
    Shape(uint64_t f, uint32_t w_, uint32_t h_, uint32_t d_)
        : format(f), w(w_), h(h_), d(d_), pixel(nm_xr10_bytes(f)), row(w * pixel + 12), image(row * h + 20) {}
    bool fits() { return nm_xr10_copy_params(format, w, h, d, 0, row, image, image * d, &params, &half_bytes); }
};

std::string every_code(uint64_t format) {
    Shape s(format, 61, 17, 2); // 2074 pixels
    if (!s.fits()) return "the numbers do not fit";
    Buffers b;
    b[0].resize(s.image * s.d, 0xA5);
    uint32_t n = 0;
    for (uint32_t z = 0; z < s.d; ++z)
        for (uint32_t y = 0; y < s.h; ++y)
            for (uint32_t x = 0; x < s.w; ++x, ++n) {
                const uint64_t c = n & 1023u, g = (n * 5u + 3u) & 1023u, r = (n * 11u + 7u) & 1023u, a = (n * 3u + 1u) & 1023u;
                const uint64_t rest = 0x003F003F003F003Full; // The bits that mean nothing
                const uint64_t word = s.pixel == 8 ? (c << 6) | (g << 22) | (r << 38) | (a << 54) | rest : c | (g << 10) | (r << 20) | (uint64_t(n & 3u) << 30);
                std::memcpy(&b[0][z * s.image + y * s.row + x * s.pixel], &word, s.pixel);
            }
    b[1].resize(s.half_bytes, 0x5A);
    Bytes codes = b[0], want = b[1];
    for (uint32_t z = 0; z < s.d; ++z)
        for (uint32_t y = 0; y < s.h; ++y)
            for (uint32_t x = 0; x < s.w; ++x)
                nm_xr10_pixel_to_half(format, &codes[z * s.image + y * s.row + x * s.pixel], &want[((z * s.h + y) * size_t(s.params.half_row) + x) * 8]);
    const std::string wrong = dispatch("nm_xr10_to_half", s.w, s.h, s.d, s.params, b);
    if (!wrong.empty()) return wrong;
    const std::string first = differ(b[1], want, "the pixels");
    return first.empty() ? differ(b[0], codes, "the codes, which are only read,") : first;
}

std::string every_half(uint64_t format) {
    Shape s(format, 253, 131, 2); // 66286 pixels
    if (!s.fits()) return "the numbers do not fit";
    Buffers b;
    b[0].resize(s.image * s.d, 0xA5);
    b[1].resize(s.half_bytes, 0x5A);
    Bytes want = b[0];
    uint32_t n = 0;
    for (uint32_t z = 0; z < s.d; ++z)
        for (uint32_t y = 0; y < s.h; ++y)
            for (uint32_t x = 0; x < s.w; ++x, ++n) {
                const uint16_t half[4] = {uint16_t(n), uint16_t(n * 3u + 1u), uint16_t(n * 5u + 2u), uint16_t(n * 7u + 3u)}; // Each lane sees all 65536
                uint8_t *pixel = &b[1][((z * s.h + y) * size_t(s.params.half_row) + x) * 8];
                std::memcpy(pixel, half, 8);
                nm_xr10_pixel_from_half(format, pixel, &want[z * s.image + y * s.row + x * s.pixel]);
            }
    const std::string wrong = dispatch("nm_xr10_from_half", s.w, s.h, s.d, s.params, b);
    return wrong.empty() ? differ(b[0], want, "the codes") : wrong;
}

} // namespace

int main() {
    check(every_code(kNmMtlBGR10Xr), "BGR10_XR to half-float, every code");
    check(every_code(kNmMtlBGRA10Xr), "BGRA10_XR to half-float, every code");
    check(every_half(kNmMtlBGR10Xr), "half-float to BGR10_XR, every number");
    check(every_half(kNmMtlBGRA10Xr), "half-float to BGRA10_XR, every number");
    std::printf("test_xr10_copy: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}

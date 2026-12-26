// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of the rasterizer state that OpenGL has and Metal has not: line width, point size, sample coverage.
//
// The expected numbers are not our own output. The registers are GRAS_SU_CNTL.LINEHALFWIDTH (half the width, 2 fraction bits, bits 3..10)
// and GRAS_SU_POINT_SIZE (4 fraction bits) of Mesa's a6xx.xml, and freedreno's OpenGL driver fills them with line_width / 2 and
// point_size (fd6_rasterizer.cc). The samples of a coverage value are the words of the OpenGL 2.1 specification, 4.1.3.
//
// usage: a8xx_gl_raster_test

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/gl_raster_state.h"
#include "pm4_a8xx/ib_writer.hpp"

using namespace nm::pm4_a8xx;

namespace {

int g_fail = 0, g_run = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        ++g_run;                                                          \
        if (!(cond)) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);     \
            std::fprintf(stderr, __VA_ARGS__);                            \
            std::fprintf(stderr, "\n");                                   \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

// Register numbers of gen8 (a6xx.xml, variants="A8XX-").
constexpr uint32_t kRegSuCntl = 0x8209u, kRegPointSize = 0x820bu, kRegClCntl = 0x8200u, kZeroGbScaleZ = 0x40u;

// Every register the words set, in order: type-4 packets and register bunches.
std::vector<std::pair<uint32_t, uint32_t>> writes(const std::vector<uint32_t> &w) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (size_t i = 0; i < w.size();) {
        const uint32_t h = w[i];
        if ((h >> 28) == 4u) {
            const uint32_t n = h & 0x7Fu, reg = (h >> 8) & 0x3FFFFu;
            for (uint32_t k = 0; k < n && i + 1u + k < w.size(); ++k) out.emplace_back(reg + k, w[i + 1u + k]);
            i += 1u + n;
        } else if ((h >> 28) == 7u) {
            i += 1u + (h & 0x3FFFu);
        } else {
            ++i;
        }
    }
    return out;
}
int count(const std::vector<uint32_t> &w, uint32_t reg) {
    int n = 0;
    for (const auto &r : writes(w)) n += r.first == reg;
    return n;
}
// The value a register has after the words; ~0 when they do not set it.
uint32_t last(const std::vector<uint32_t> &w, uint32_t reg) {
    uint32_t v = 0xFFFFFFFFu;
    for (const auto &r : writes(w)) if (r.first == reg) v = r.second;
    return v;
}

template <class F> std::vector<uint32_t> words_of(F &&emit, const char *what) {
    IbLimits lim{};
    lim.max_segments = 1;
    lim.emit_ib1_preamble = false;
    IbWriter w(lim);
    SegmentedBatch out;
    NmEmitStatus st = w.ensure_budget(1024u, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS);
    if (st == NM_EMIT_OK) st = emit(w);
    if (st == NM_EMIT_OK) st = w.finish(out);
    CHECK(st == NM_EMIT_OK, "%s: rc=%d", what, static_cast<int>(st));
    return out.words;
}

void test_numbers() {
    // width -> LINEHALFWIDTH (half the width, in quarters); 0 = the default of one pixel
    const struct { float width; uint32_t half; } lines[] = {
        {1.0f, 0}, {0.0f, 0}, {-3.0f, 0}, {NAN, 0}, {0.5f, 0}, {1.5f, 3}, {2.0f, 4}, {3.0f, 6}, {5.0f, 10}, {10.0f, 20},
        {127.5f, 255}, {128.0f, 255}, {1e9f, 255}, {INFINITY, 255}};
    for (const auto &l : lines)
        CHECK(nm_gl_line_bits(l.width) == l.half << 8, "line %g: 0x%x", l.width, nm_gl_line_bits(l.width));
    const struct { float size; uint32_t fixed; } points[] = {
        {1.0f, 16}, {0.0f, 16}, {-1.0f, 16}, {NAN, 16}, {0.01f, 1}, {0.5f, 8}, {2.0f, 32}, {8.0f, 128}, {64.0f, 1024}, {4092.0f, 65472},
        {5000.0f, 65472}, {INFINITY, 65472}};
    for (const auto &p : points)
        CHECK(nm_gl_point_bits(p.size) == p.fixed << 16, "point %g: 0x%x", p.size, nm_gl_point_bits(p.size));
    CHECK(nm_gl_line_half_width(0) == 0.5f && nm_gl_point_size(0) == 1.0f && !nm_gl_has_point_size(0), "no bits: the state of Metal");
    CHECK(nm_gl_line_half_width(nm_gl_line_bits(7.0f)) == 3.5f && nm_gl_point_size(nm_gl_point_bits(7.25f)) == 7.25f, "back again");
    // The other flags of the command stay untouched.
    CHECK(((nm_gl_line_bits(127.5f) | nm_gl_point_bits(4092.0f)) & 0xFFu) == 0u, "bits below 8");
    CHECK((nm_gl_line_bits(127.5f) & nm_gl_point_bits(4092.0f)) == 0u, "line and point share bits");
}

void test_coverage() {
    // samples, value, invert -> samples left alone
    const struct { uint32_t n; float v; int inv; uint32_t off; } c[] = {
        {4, 1.0f, 0, 0x0}, {4, 0.5f, 0, 0xC}, {4, 0.5f, 1, 0x3}, {4, 0.0f, 0, 0xF}, {4, 0.0f, 1, 0x0}, {4, 1.0f, 1, 0xF},
        {4, 0.25f, 0, 0xE}, {4, 0.75f, 0, 0x8}, {2, 0.5f, 0, 0x2}, {2, 0.5f, 1, 0x1}, {1, 1.0f, 0, 0x0}, {8, 0.5f, 0, 0xF0},
        {4, NAN, 0, 0xF}, {4, 7.0f, 0, 0x0}};
    for (const auto &k : c)
        CHECK(nm_gl_uncovered_samples(k.n, k.v, k.inv) == k.off, "coverage %g of %u%s: 0x%x", k.v, k.n, k.inv ? " inverted" : "",
              nm_gl_uncovered_samples(k.n, k.v, k.inv));
    for (uint32_t n : {1u, 2u, 4u, 8u, 32u})   // a value and its inverse share no sample and leave none out
        for (float v = 0.0f; v <= 1.0f; v += 0.0625f)
            CHECK((nm_gl_uncovered_samples(n, v, 0) ^ nm_gl_uncovered_samples(n, v, 1)) == (n == 32u ? 0xFFFFFFFFu : (1u << n) - 1u),
                  "%u samples, %g: not the complement", n, v);
}

void test_state() {
    const uint32_t gl = NM_DEPTH_BIAS_FLAG_APPLY_CLIP_MODE | NM_DEPTH_BIAS_FLAG_HAS_CULL_STATE | NM_DEPTH_BIAS_FLAG_FRONT_CW;
    auto state = [&](uint32_t flags) {
        return words_of([&](IbWriter &w) { return emit_depth_bias_state(w, 0, 0, 0, 0, flags, NM_CULL_NONE, true); }, "depth bias");
    };
    const auto metal = state(gl), plain = state(gl | nm_gl_line_bits(1.0f) | nm_gl_point_bits(1.0f));
    CHECK(((last(metal, kRegSuCntl) >> 3) & 0xFFu) == 2u, "Metal: half a pixel to each side");
    CHECK(count(metal, kRegPointSize) == 0, "Metal: the point size is not part of the depth bias state");
    CHECK(((last(plain, kRegSuCntl) >> 3) & 0xFFu) == 2u && last(plain, kRegPointSize) == 16u, "back to one pixel: 1 and 1");
    const auto wide = state(gl | nm_gl_line_bits(5.0f) | nm_gl_point_bits(8.0f));
    CHECK(last(wide, kRegClCntl) == last(metal, kRegClCntl) && last(metal, kRegClCntl) != ~0u, "the clip range is that of Metal");
    CHECK(((last(wide, kRegSuCntl) >> 3) & 0xFFu) == 10u, "a line of 5 pixels: 2.5 to each side");
    CHECK(last(wide, kRegPointSize) == 128u, "a point of 8 pixels");
    CHECK((last(wide, kRegSuCntl) & ~(0xFFu << 3)) == (last(metal, kRegSuCntl) & ~(0xFFu << 3)), "the rest of GRAS_SU_CNTL is the same");
    CHECK(metal.size() == 10u && wide.size() <= 16u, "%zu and %zu words: the budgets are 10 for a tile and 16 for the command", metal.size(),
          wide.size());
}

void test_pipeline() {
    NmRenderPipelinePayload pl{};
    pl.vs_va = 0x100000000ull;
    pl.fs_va = 0x100010000ull;
    pl.vs_instrlen = pl.fs_instrlen = 1;
    pl.vs_full_regs = pl.fs_full_regs = 4;
    pl.psize_loc = 255;
    pl.sample_count = 1;
    pl.mrt0_format = NM_FMT_BGRA8_UNORM;
    NmRenderPipelineMrtExtPayload mrt{};
    NmRenderPipelineLinkageExtPayload link{};
    for (const bool open_gl : {false, true}) {
        NmRenderPipelineExt2Payload ext{};
        ext.ext2_flags = open_gl ? NM_GL_PIPELINE_EXT2_FLAGS : 0u;
        const auto baked = words_of([&](IbWriter &w) { return emit_render_pipeline_state_immutable(w, pl, &mrt, &link, &ext); }, "immutable");
        const auto bin = words_of([&](IbWriter &w) { return emit_render_pipeline_state_binning_immutable(w, pl, &mrt, &link, &ext); }, "binning");
        const auto dyn = words_of([&](IbWriter &w) { return emit_render_pipeline_state_dynamic(w, pl, &mrt, &link, &ext); }, "dynamic");
        const auto bdyn = words_of([&](IbWriter &w) { return emit_render_pipeline_state_binning_dynamic(w, pl, &mrt, &link, &ext); }, "bin. dyn.");
        const auto full = words_of([&](IbWriter &w) { return emit_render_pipeline_state(w, pl, &mrt, &link, &ext); }, "full");
        const auto vs = words_of([&](IbWriter &w) { return emit_render_pipeline_state_binning_vs_only(w, pl, &mrt, &link, &ext); }, "vs only");
        CHECK(count(baked, kRegPointSize) == (open_gl ? 0 : 1) && count(bin, kRegPointSize) == (open_gl ? 0 : 1),
              "%s: the pre-baked state, which is loaded at the draw, has the point size %d and %d times", open_gl ? "OpenGL" : "Metal",
              count(baked, kRegPointSize), count(bin, kRegPointSize));
        CHECK(count(dyn, kRegPointSize) == (open_gl ? 1 : 0) && count(bdyn, kRegPointSize) == (open_gl ? 1 : 0), "%s: inline",
              open_gl ? "OpenGL" : "Metal");
        for (const auto *w : {&full, &vs}) {
            CHECK((last(*w, kRegClCntl) & kZeroGbScaleZ) != 0u, "%s: a clip range of 0..1", open_gl ? "OpenGL" : "Metal");
            CHECK(count(*w, kRegPointSize) == 1 && last(*w, kRegPointSize) == 16u, "%s: one pixel after a bind", open_gl ? "OpenGL" : "Metal");
        }
        CHECK(dyn.size() <= 56u, "%zu words inline; a bind has 64, 8 of them for the draw state group and a stencil-only target", dyn.size());
    }
}

} // namespace

int main() {
    test_numbers();
    test_coverage();
    test_state();
    test_pipeline();
    if (g_fail) return std::fprintf(stderr, "%d of %d checks failed\n", g_fail, g_run), 1;
    std::printf("PASS: OpenGL raster state, %d checks\n", g_run);
}

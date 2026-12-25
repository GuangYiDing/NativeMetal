// SPDX-License-Identifier: BSD-2-Clause-Patent
// [[barycentric_coord]]: a fragment function, built as AIR, compiled by the real pipeline for an Adreno 829 and run on the CPU
// just before ir3 takes over (nir_exec.hpp), with known i and j in place of the interpolator's. Each of the six orders must give
// every vertex the weight that its line in air_to_nir_cabi.h says.
#include "air_to_nir/air_to_nir_cabi.h"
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

constexpr float kI = 0.25f, kJ = 0.125f, kRest = 0.625f;

struct Seen { nir_intrinsic_op op = nir_num_intrinsics; unsigned mode = 0, count = 0; } g_seen;
nir_shader *with_known_ij(const nir_shader *nir) {
    nir_shader *s = nir_shader_clone(nullptr, nir);
    g_seen = {};
    nir_shader_intrinsics_pass(
        s,
        [](nir_builder *b, nir_intrinsic_instr *in, void *) {
            if (in->intrinsic != nir_intrinsic_load_barycentric_pixel && in->intrinsic != nir_intrinsic_load_barycentric_centroid &&
                in->intrinsic != nir_intrinsic_load_barycentric_sample) return false;
            g_seen = {in->intrinsic, nir_intrinsic_interp_mode(in), g_seen.count + 1};
            b->cursor = nir_before_instr(&in->instr);
            nir_def_replace(&in->def, nir_imm_vec2(b, kI, kJ));
            return true;
        },
        nir_metadata_none, nullptr);
    nir_index_ssa_defs(nir_shader_get_entrypoint(s));
    return s;
}

struct Case {
    uint32_t order = 0;      // The flag: 1 + n
    uint32_t lanes = 3;
    bool half = false;
    AirInterpMode interp = AirInterpMode::Smooth;
    bool centroid = false, sample = false;
};

// fragment void f(floatN b [[barycentric_coord]], device floatN *out [[buffer(1)]]) { *out = b; }
LoweringResult compile(const Case &c, std::vector<uint8_t> *stored, std::string *wrong) {
    ModBuilder mb;
    const uint32_t v = mb.t_void(), scalar = c.half ? mb.t_half() : mb.t_float(), t = c.lanes > 1 ? mb.t_vec(scalar, c.lanes) : scalar;
    const uint32_t f = mb.add_func("f", mb.t_fn(v, {t, mb.t_ptr(t, 1)}), false);
    mb.begin_func_body(f, 1);
    const std::vector<uint32_t> a = mb.mod.functions[f].arg_value_ids;
    AirInst store{};
    store.kind = InstKind::Store;
    store.type_id = v;
    store.alignment = 4;
    store.operands = {a[1], a[0]};
    mb.emit(f, 0, store, false);
    AirInst ret{};
    ret.kind = InstKind::Ret;
    ret.type_id = v;
    mb.emit(f, 0, ret, false);
    AirEntryPointMeta entry;
    entry.stage = AirStage::Fragment;
    entry.func_val_id = mb.mod.functions[f].value_id;
    entry.func_name = "f";
    entry.inputs = {make_sys_arg(0, AirArgKind::BarycentricCoord), make_buf_arg(1, 1, 1, 0, 16)};
    entry.inputs[0].interp = c.interp;
    entry.inputs[0].centroid_interp = c.centroid;
    entry.inputs[0].sample_interp = c.sample;
    mb.mod.entries = {entry};
    mb.mod.precompute_type_layouts();
    LoweringOptions opts;
    opts.barycentric_order = c.order;
    opts.inspect_nir = [&](const nir_shader *nir) {
        NirExec exec;
        exec.buffers[1].resize(16);
        nir_shader *s = with_known_ij(nir);
        if (!exec.run(s)) *wrong = exec.error;
        ralloc_free(s);
        *stored = exec.buffers[1];
    };
    return compile_air_entry_to_ir3(test_compiler(NM_AIR_CHIP_ADRENO_829), NM_AIR_CHIP_ADRENO_829, mb.mod, entry, opts);
}

std::string run(const Case &c, const float want[3], nir_intrinsic_op op, unsigned mode) {
    std::vector<uint8_t> stored;
    std::string wrong;
    const LoweringResult r = compile(c, &stored, &wrong);
    if (r.status != NM_AIR_OK) return "refused: " + r.error_detail;
    if (!wrong.empty()) return wrong;
    if (g_seen.count != 1 || g_seen.op != op || g_seen.mode != mode) return "not the i and j that were asked for";
    for (uint32_t i = 0; i < c.lanes; ++i) {
        float got = 0;
        if (c.half) {
            uint16_t h;
            std::memcpy(&h, &stored[i * 2], 2);
            got = _mesa_half_to_float(h);
        } else {
            std::memcpy(&got, &stored[i * 4], 4);
        }
        if (got != want[i]) return "vertex " + std::to_string(i) + ": " + std::to_string(got) + ", not " + std::to_string(want[i]);
    }
    return "";
}

} // namespace

int main() {
    static constexpr float kWant[NM_AIR_BARYCENTRIC_ORDERS][3] = {
        {kRest, kI, kJ}, {kRest, kJ, kI}, {kI, kRest, kJ}, {kJ, kRest, kI}, {kI, kJ, kRest}, {kJ, kI, kRest}};
    for (uint32_t n = 0; n < NM_AIR_BARYCENTRIC_ORDERS; ++n) {
        const std::string name = "order " + std::to_string(n);
        check(run({.order = n + 1}, kWant[n], nir_intrinsic_load_barycentric_pixel, INTERP_MODE_SMOOTH), name + ", perspective");
        check(run({.order = n + 1, .interp = AirInterpMode::NoPerspective}, kWant[n], nir_intrinsic_load_barycentric_pixel, INTERP_MODE_NOPERSPECTIVE),
              name + ", no perspective");
    }
    check(run({.order = 1, .centroid = true}, kWant[0], nir_intrinsic_load_barycentric_centroid, INTERP_MODE_SMOOTH), "centroid");
    check(run({.order = 1, .sample = true}, kWant[0], nir_intrinsic_load_barycentric_sample, INTERP_MODE_SMOOTH), "sample");
    check(run({.order = 4, .lanes = 2}, kWant[3], nir_intrinsic_load_barycentric_pixel, INTERP_MODE_SMOOTH), "float2");
    check(run({.order = 4, .lanes = 1}, kWant[3], nir_intrinsic_load_barycentric_pixel, INTERP_MODE_SMOOTH), "float");
    check(run({.order = 5, .half = true}, kWant[4], nir_intrinsic_load_barycentric_pixel, INTERP_MODE_SMOOTH), "half3");
    for (uint32_t order : {0u, 7u}) {
        std::vector<uint8_t> stored;
        std::string wrong;
        const LoweringResult r = compile({.order = order}, &stored, &wrong);
        check(r.status == NM_AIR_ERR_UNSUPPORTED_INTRINSIC && r.error_detail.find("[[barycentric_coord]]") != std::string::npos ? "" : r.error_detail,
              "refused with " + std::to_string(order) + " in the flags");
    }
    std::printf("test_air_barycentric: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}

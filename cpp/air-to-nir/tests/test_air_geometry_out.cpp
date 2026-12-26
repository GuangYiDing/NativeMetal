// SPDX-License-Identifier: BSD-2-Clause-Patent
// OpenGL's geometry shaders arrive as a compute kernel and a vertex function that hands its results on. gl_PrimitiveID is then an
// output of that vertex function ("air.primitive_id" in the output list, which no vertex function of Metal has), and the fragment
// function must get this number and not the hardware's count of triangles (GLSL 4.10, 7.1: "the value written by the geometry shader").
#include "air_to_nir/air_to_nir_cabi.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "kernel_run.hpp"

#include <cstdio>
#include <cstdlib>

using namespace nm::air;
using namespace nm::air::test;

namespace {

int g_failed = 0;
void check(bool ok, const char *name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    g_failed += !ok;
}

uint32_t add(AirModule &m, AirMetadata d) {
    if (m.metadata.empty()) m.metadata.emplace_back(); // 0 is no node
    m.metadata.push_back(std::move(d));
    return static_cast<uint32_t>(m.metadata.size() - 1);
}
uint32_t word(AirModule &m, const char *s) { AirMetadata d; d.kind = MdKind::String; d.str = s; return add(m, d); }
uint32_t node(AirModule &m, std::vector<uint32_t> of) { AirMetadata d; d.kind = MdKind::Node; d.operands = std::move(of); return add(m, d); }
uint32_t value(AirModule &m, uint32_t type, uint32_t id) { AirMetadata d; d.kind = MdKind::Value; d.val_type_id = type; d.val_id = id; return add(m, d); }

LoweringResult compile(const AirModule &m, const AirEntryPointMeta &ep) {
    LoweringOptions opts;
    LoweringResult r = compile_air_entry_to_ir3(test_compiler(NM_AIR_CHIP_ADRENO_829), NM_AIR_CHIP_ADRENO_829, m, ep, opts);
    if (r.status != NM_AIR_OK) std::printf("compile: %d %s\n", r.status, r.error_detail.c_str());
    return r;
}

// Position and one int, both as they came in. `what` is the first word of the second output.
LoweringResult vertex(const char *what) {
    ModBuilder b;
    const uint32_t i32 = b.t_int(32), v4 = b.t_vec(b.t_float(), 4), out = b.t_struct({v4, i32});
    const uint32_t f = b.add_func("vs", b.t_fn(out, {v4, i32}), false), undef = b.add_const_undef(out);
    b.begin_func_body(f, 1);
    const auto args = b.mod.functions[f].arg_value_ids;
    uint32_t s = undef;
    for (uint32_t i = 0; i < 2; ++i) {
        AirInst in{}; in.kind = InstKind::InsertValue; in.type_id = out; in.operands = {s, args[i]}; in.indices = {i};
        s = b.emit(f, 0, in);
    }
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = out; ret.operands = {s};
    b.emit(f, 0, ret, false);

    AirModule &m = b.mod;
    std::vector<uint32_t> second{word(m, what)};
    if (!std::strcmp(what, "air.vertex_output")) second.push_back(word(m, "user(number)"));
    second.insert(second.end(), {word(m, "air.arg_type_name"), word(m, "int")});
    const uint32_t outs = node(m, {node(m, {word(m, "air.position"), word(m, "air.arg_type_name"), word(m, "float4")}), node(m, second)});
    m.named_metadata["air.vertex"] = {node(m, {value(m, m.functions[f].ptr_type_id, m.functions[f].value_id), outs, node(m, {})})};
    std::string err;
    if (!parse_air_metadata(m, err) || m.entries.size() != 1) { std::printf("[FAIL] metadata\n"); std::exit(1); }
    AirEntryPointMeta ep = m.entries[0];
    for (uint32_t i = 0; i < 2; ++i) {
        AirArgMeta a{}; a.arg_index = i; a.kind = AirArgKind::VertexInput; a.location_index = i; a.has_location_index = true;
        a.type_name = i ? "int" : "float4";
        ep.inputs.push_back(a);
    }
    return compile(m, ep);
}

LoweringResult fragment() {
    ModBuilder b;
    const uint32_t i32 = b.t_int(32), f = b.add_func("fs", b.t_fn(i32, {i32}), false);
    b.begin_func_body(f, 1);
    AirInst ret{}; ret.kind = InstKind::Ret; ret.type_id = i32; ret.operands = {b.mod.functions[f].arg_value_ids[0]};
    b.emit(f, 0, ret, false);
    AirEntryPointMeta ep;
    ep.stage = AirStage::Fragment; ep.func_val_id = b.mod.functions[f].value_id; ep.func_name = "fs";
    AirArgMeta a{}; a.arg_index = 0; a.kind = AirArgKind::PrimitiveId; a.type_name = "uint";
    AirOutputMeta o{}; o.struct_elem_index = 0; o.kind = AirOutputKind::RenderTarget; o.type_name = "uint";
    ep.inputs = {a}; ep.outputs = {o};
    return compile(b.mod, ep);
}

NmAirReflection reflection(const LoweringResult &r) { // As a finished shader has it (air_to_nir_cabi.cpp)
    NmAirReflection x = r.reflection;
    x.inputs = const_cast<NmAirIoSlot *>(r.meta.inputs.data()); x.input_count = static_cast<uint32_t>(r.meta.inputs.size());
    x.outputs = const_cast<NmAirIoSlot *>(r.meta.outputs.data()); x.output_count = static_cast<uint32_t>(r.meta.outputs.size());
    return x;
}

// The register that the link sends to `loc`, or -1. SP_VS_OUTPUT_REG: register 0-7, mask 8-11, two in a word; the places by four.
int sent_to(const NmAirVsFsLinkage &l, uint32_t loc) {
    for (uint32_t i = 0; i < l.vs_out_count; ++i)
        if (((l.vs_vpc_dst[i / 4] >> (i % 4 * 8)) & 0xffu) == loc) return static_cast<int>((l.vs_out_reg[i / 2] >> (i % 2 * 16)) & 0xffu);
    return -1;
}

} // namespace

int main() {
    const LoweringResult fs = fragment(), gs = vertex("air.primitive_id"), plain = vertex("air.vertex_output");
    if (fs.status != NM_AIR_OK || gs.status != NM_AIR_OK || plain.status != NM_AIR_OK) { std::printf("[FAIL] compile\n"); return 1; }
    const NmAirReflection rf = reflection(fs), rg = reflection(gs), rp = reflection(plain);
    const uint32_t loc = rf.fs_primid_loc;
    check(loc != 0xffu, "the fragment function takes a number");

    NmAirVsFsLinkage link{};
    check(nm_air_link_vs_fs(&rg, &rf, &link) == NM_AIR_OK, "links behind a geometry shader");
    check(link.primid_loc == 0xffu, "the hardware does not put its own number there");
    uint32_t reg = 0xffffu;
    for (const NmAirIoSlot &o : gs.meta.outputs) if (o.slot != VARYING_SLOT_POS) reg = o.regid & 0xffu;
    check(sent_to(link, loc) == static_cast<int>(reg), "the number of the geometry shader goes there");
    check(((link.vpc_interp_mode[loc / 16] >> (loc % 16 * 2)) & 3u) == 1u, "and is not interpolated");

    link = {};
    check(nm_air_link_vs_fs(&rp, &rf, &link) == NM_AIR_OK && link.primid_loc == loc && sent_to(link, loc) == -1,
          "with a vertex function of Metal it is the hardware's number, as before");
    std::printf("test_air_geometry_out: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed != 0;
}

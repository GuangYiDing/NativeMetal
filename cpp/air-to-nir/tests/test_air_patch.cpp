// SPDX-License-Identifier: BSD-2-Clause-Patent
// A post-tessellation vertex function, built as AIR, compiled by the real pipeline for an Adreno 829 and run on the CPU just
// before ir3 takes over (nir_exec.hpp). The vertex attributes and the records are the ones the front end makes (patch_layout.h);
// every value the function stores must be the attribute the test put there. And an ordinary vertex function whose attributes are
// FloatRGB9E5, which it converts itself.
#include "air_patch.hpp"
#include "air_to_nir_internal.hpp"
#include "mod_builder.hpp"
#include "nir_exec.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace nm::air;
using namespace nm::air::test;

namespace {

constexpr uint32_t kVertices = 6, kControlPoints = 4;
constexpr uint32_t kOut = 1, kRecords = 4, kInputs = 5;  // NirExec::buffers
constexpr uint64_t va(uint32_t buffer) { return (buffer + 1) * NirExec::kVaStep; }

int g_failed = 0;
void check(bool ok, const char *name, const std::string &why = "") {
    std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, why.empty() ? "" : ": ", why.c_str());
    g_failed += !ok;
}

struct ir3_compiler *compiler_829() {
    struct Destroy { void operator()(struct ir3_compiler *c) const { ir3_compiler_destroy(c); } };
    static std::unique_ptr<struct ir3_compiler, Destroy> made;
    if (made) return made.get();
    glsl_type_singleton_init_or_ref();
    struct fd_dev_id id{};
    id.chip_id = NM_AIR_CHIP_ADRENO_829;
    static struct fd_dev_info info;
    info = *fd_dev_info_raw(&id);
    info.props.load_shader_consts_via_preamble = false;
    struct ir3_compiler_options opts{};
    opts.disable_cache = true;
    opts.push_ubo_with_preamble = true;
    opts.bindless_fb_read_descriptor = -1;
    opts.bindless_fb_read_slot = -1;
    opts.storage_16bit = info.props.storage_16bit;
    opts.uche_trap_base = 0x0001fffffffff000ull;
    made.reset(ir3_compiler_create(nullptr, &id, &info, &opts));
    return made.get();
}

// The executor knows compute shaders: attribute `n` of vertex `v` is read from the memory at kInputs instead.
nir_shader *with_inputs_in_memory(const nir_shader *nir) {
    nir_shader *s = nir_shader_clone(nullptr, nir);
    nir_shader_intrinsics_pass(
        s,
        [](nir_builder *b, nir_intrinsic_instr *in, void *) {
            if (in->intrinsic != nir_intrinsic_load_input) return false;
            b->cursor = nir_before_instr(&in->instr);
            const uint32_t at = (nir_intrinsic_io_semantics(in).location - VERT_ATTRIB_GENERIC0) * 16 + nir_intrinsic_component(in) * 4;
            nir_def *address = nir_iadd(b, nir_imm_int64(b, static_cast<int64_t>(va(kInputs) + at)),
                                        nir_u2u64(b, nir_imul_imm(b, nir_load_local_invocation_index(b), 256)));
            struct _nir_load_global_indices x{};
            x.align_mul = 4;
            nir_def_replace(&in->def, _nir_build_load_global(b, in->def.num_components, in->def.bit_size, address, x));
            return true;
        },
        nir_metadata_none, nullptr);
    nir_index_ssa_defs(nir_shader_get_entrypoint(s));
    return s;
}

// struct CP { float4 p [[attribute(2)]]; half2 h [[attribute(4)]]; char4 c [[attribute(9)]]; };
// struct Patch { patch_control_point<CP> cp; float4 tint [[attribute(5)]]; ushort tag [[attribute(0)]]; };
// [[patch(quad, 4)]] vertex void v(Patch in [[stage_in]], float2 uv [[position_in_patch]], ushort id [[patch_id]],
//                                  uint instance [[instance_id]], uint base [[base_instance]], device float4 *out [[buffer(1)]])
struct Module {
    ModBuilder mb;
    AirEntryPointMeta entry;

    static AirArgMeta attribute(uint32_t location, const char *type) {
        AirArgMeta a;
        a.kind = AirArgKind::PatchInput;
        a.location_index = location;
        a.has_location_index = true;
        a.type_name = type;
        return a;
    }
    // `point`: a constant control point, or the instance as one.
    explicit Module(int point) {
        const uint32_t v = mb.t_void(), i8 = mb.t_int(8), i16 = mb.t_int(16), i32 = mb.t_int(32), f16 = mb.t_half(), f32 = mb.t_float();
        const uint32_t v2 = mb.t_vec(f32, 2), v4 = mb.t_vec(f32, 4), h2 = mb.t_vec(f16, 2), c4 = mb.t_vec(i8, 4), i4 = mb.t_vec(i32, 4);
        const uint32_t cp = mb.t_struct({v4, h2, c4}), handle = mb.t_ptr(mb.t_opaque("struct._patch_control_point_t"), 0);
        const uint32_t out = mb.t_ptr(v4, 1), iout = mb.t_ptr(i4, 1);
        const uint32_t get = mb.add_func("_Z2CP.MTL_CONTROL_POINT_FN", mb.t_fn(cp, {i32, handle}), true);
        const uint32_t to_float = mb.add_func("air.convert.f.v2f32.f.v2f16", mb.t_fn(v2, {h2}), true);
        uint32_t n[8];
        for (uint32_t k = 0; k < 8; ++k) n[k] = mb.add_const_int(i32, k);
        const uint32_t undef4 = mb.add_const_undef(i4);
        const uint32_t f = mb.add_func("v", mb.t_fn(v, {handle, v4, i16, v2, i16, i32, i32, out}), false);
        mb.begin_func_body(f, 1);
        const std::vector<uint32_t> a = mb.mod.functions[f].arg_value_ids;
        auto emit = [&](InstKind kind, uint32_t type, std::vector<uint32_t> ops, uint32_t opcode = 0, uint32_t aux = 0, bool result = true) {
            AirInst i{};
            i.kind = kind;
            i.type_id = type;
            i.operands = std::move(ops);
            i.opcode = opcode;
            i.aux_type_id = aux;
            i.alignment = kind == InstKind::Store ? 16 : 0;
            return mb.emit(f, 0, i, result);
        };
        auto call = [&](uint32_t fn, uint32_t type, std::vector<uint32_t> ops) {
            AirInst c{};
            c.kind = InstKind::Call;
            c.type_id = type;
            c.aux_type_id = mb.mod.functions[fn].func_type_id;
            c.callee_val_id = mb.mod.functions[fn].value_id;
            c.operands = std::move(ops);
            return mb.emit(f, 0, c);
        };
        auto member = [&](uint32_t from, uint32_t type, uint32_t k) {
            AirInst i{};
            i.kind = InstKind::ExtractValue;
            i.type_id = type;
            i.operands = {from};
            i.indices = {k};
            return mb.emit(f, 0, i);
        };
        const uint32_t first = emit(InstKind::BinOp, i32, {a[5], n[4]}, 2);  // instance * 4
        auto store = [&](uint32_t slot, uint32_t value, bool ints) {
            uint32_t p = emit(InstKind::Gep, out, {a[7], emit(InstKind::BinOp, i32, {first, n[slot]}, 0)}, 0, v4);
            if (ints) p = emit(InstKind::Cast, iout, {p}, 11);  // bitcast
            emit(InstKind::Store, v, {p, value}, 0, 0, false);
        };
        const uint32_t got = call(get, cp, {point < 0 ? a[5] : n[point], a[0]});
        store(0, member(got, v4, 0), false);
        store(1, a[1], false);
        auto pack = [&](std::vector<uint32_t> lanes) {
            uint32_t r = undef4;
            for (uint32_t k = 0; k < 4; ++k) r = emit(InstKind::InsertElement, i4, {r, lanes[k], n[k]});
            return r;
        };
        auto wide = [&](uint32_t x, uint32_t cast) { return emit(InstKind::Cast, i32, {x}, cast); };  // 1 zext, 2 sext
        const uint32_t chars = member(got, c4, 2);
        store(2, pack({wide(a[2], 1), wide(a[4], 1), a[6], wide(emit(InstKind::ExtractElement, i8, {chars, n[3]}), 2)}), true);
        const uint32_t half = call(to_float, v2, {member(got, h2, 1)});
        store(3, pack({emit(InstKind::Cast, i32, {emit(InstKind::ExtractElement, f32, {half, n[0]})}, 11),
                       emit(InstKind::Cast, i32, {emit(InstKind::ExtractElement, f32, {half, n[1]})}, 11),
                       emit(InstKind::Cast, i32, {emit(InstKind::ExtractElement, f32, {a[3], n[0]})}, 11),
                       emit(InstKind::Cast, i32, {emit(InstKind::ExtractElement, f32, {a[3], n[1]})}, 11)}), true);
        AirInst ret{};
        ret.kind = InstKind::Ret;
        ret.type_id = v;
        mb.emit(f, 0, ret, false);

        entry.stage = AirStage::Vertex;
        entry.func_val_id = mb.mod.functions[f].value_id;
        entry.func_name = "v";
        entry.patch = {2, kControlPoints};
        AirArgMeta points = make_sys_arg(0, AirArgKind::PatchControlPoints);
        points.control_point_fields = {attribute(2, "float4"), attribute(4, "half2"), attribute(9, "char4")};
        AirArgMeta tint = attribute(5, "float4"), tag = attribute(0, "ushort");
        tint.arg_index = 1;
        tag.arg_index = 2;
        entry.inputs = {points, tint, tag, make_sys_arg(3, AirArgKind::PositionInPatch), make_sys_arg(4, AirArgKind::PatchId),
                        make_sys_arg(5, AirArgKind::InstanceId), make_sys_arg(6, AirArgKind::BaseInstance), make_buf_arg(7, 1, 1, 0, 16)};
        entry.inputs[3].type_name = "float2";
        entry.inputs[4].type_name = "ushort";
        mb.mod.entries = {entry};
        mb.mod.precompute_type_layouts();
    }
};

void test_masks() {
    const Module m(0);
    NmPatchAttributes a;
    check(patch_attributes(m.entry, a) && a.patch == 0x21 && a.control_point == 0x214, "the locations of a patch and its control points");
    check(nm_patch_record_size(a, kControlPoints) == 16 * (2 + 4 * 3) && nm_patch_rank(a.control_point, 9) == 2 &&
              nm_patch_rank(a.patch, 0) == 0 && nm_patch_rank(a.patch, 5) == 1, "the vectors of a record");
}

void test_run(const char *name, int point) {
    Module m(point);
    std::vector<uint32_t> out;
    std::string bad;
    LoweringOptions opts;
    opts.tessellation = true;
    opts.inspect_nir = [&](const nir_shader *nir) {
        NirExec exec;
        exec.workgroup_size = {kVertices, 1, 1};
        exec.buffers[kOut].resize(kVertices * 64);
        std::vector<uint32_t> records(kVertices * 64), inputs(kVertices * 64);
        const uint32_t record_words = 4 * (2 + kControlPoints * 3);
        for (uint32_t v = 0; v < kVertices; ++v) {
            uint32_t *r = &records[v * record_words], *in = &inputs[v * 64];
            r[0] = 700 + v;                                                    // tag, location 0
            for (uint32_t k = 0; k < 4; ++k) r[4 + k] = fui(10.0f * v + k);    // tint, location 5
            for (uint32_t c = 0; c < kControlPoints; ++c) {
                uint32_t *p = &r[8 + c * 12];
                for (uint32_t k = 0; k < 4; ++k) p[k] = fui(1000.0f * v + 100 * c + k);
                p[4] = fui(0.5f * c);
                p[5] = fui(-2.0f - v);
                p[8 + 3] = static_cast<uint32_t>(-5 - static_cast<int>(c));
            }
            const uint64_t address = va(kRecords) + v * record_words * 4;
            in[0] = fui(0.25f * v);
            in[1] = fui(0.125f * v);
            in[4] = static_cast<uint32_t>(address);
            in[5] = static_cast<uint32_t>(address >> 32);
            in[8] = 0x10000 + 40 + v;  // a ushort takes the low half
            in[12] = v;
            in[16] = 90 + v;
        }
        auto bytes = [](const std::vector<uint32_t> &w) {
            const uint8_t *p = reinterpret_cast<const uint8_t *>(w.data());
            return std::vector<uint8_t>(p, p + w.size() * 4);
        };
        exec.buffers[kRecords] = bytes(records);
        exec.buffers[kInputs] = bytes(inputs);
        nir_shader *s = with_inputs_in_memory(nir);
        if (!exec.run(s)) bad = exec.error;
        ralloc_free(s);
        out.resize(kVertices * 16);
        std::memcpy(out.data(), exec.buffers[kOut].data(), out.size() * 4);
    };
    const LoweringResult r = compile_air_entry_to_ir3(compiler_829(), NM_AIR_CHIP_ADRENO_829, m.mb.mod, m.entry, opts);
    std::string wrong = r.status != NM_AIR_OK ? "refused: " + r.error_detail : bad;
    for (uint32_t v = 0; v < kVertices && wrong.empty(); ++v) {
        const uint32_t c = point < 0 ? std::min(v, kControlPoints - 1) : static_cast<uint32_t>(point);
        uint32_t want[16];
        for (uint32_t k = 0; k < 4; ++k) {
            want[k] = fui(1000.0f * v + 100 * c + k);
            want[4 + k] = fui(10.0f * v + k);
        }
        const uint32_t rest[8] = {700 + v, 40 + v, 90 + v, static_cast<uint32_t>(-5 - static_cast<int>(c)),
                                  fui(0.5f * c), fui(-2.0f - v), fui(0.25f * v), fui(0.125f * v)};
        std::memcpy(want + 8, rest, sizeof(rest));
        for (uint32_t k = 0; k < 16 && wrong.empty(); ++k)
            if (out[v * 16 + k] != want[k]) {
                char text[128];
                std::snprintf(text, sizeof(text), "vertex %u word %u: %08x, not %08x", v, k, out[v * 16 + k], want[k]);
                wrong = text;
            }
    }
    check(wrong.empty(), name, wrong);
}

void test_off() {
    Module m(0);
    const LoweringResult r = compile_air_entry_to_ir3(compiler_829(), NM_AIR_CHIP_ADRENO_829, m.mb.mod, m.entry, LoweringOptions{});
    check(r.status == NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "refused without the flag");
}

// vertex void v(uint at [[attribute(0)]], float4 a [[attribute(1)]], half2 b [[attribute(2)]], float4 plain [[attribute(3)]],
//               device float4 *out [[buffer(1)]]) { out[at * 3] = a; out[at * 3 + 1].xy = float2(b); out[at * 3 + 2] = plain; }
// with FloatRGB9E5 for a and b. A value is mantissa * 2^(exponent - 24), of 9 and 5 bits (EXT_texture_shared_exponent).
void test_shared_exponent() {
    ModBuilder mb;
    const uint32_t v = mb.t_void(), i32 = mb.t_int(32), f32 = mb.t_float(), v2 = mb.t_vec(f32, 2), v4 = mb.t_vec(f32, 4);
    const uint32_t h2 = mb.t_vec(mb.t_half(), 2), out4 = mb.t_ptr(v4, 1), out2 = mb.t_ptr(v2, 1);
    const uint32_t to_float = mb.add_func("air.convert.f.v2f32.f.v2f16", mb.t_fn(v2, {h2}), true);
    const uint32_t three = mb.add_const_int(i32, 3), n[3] = {mb.add_const_int(i32, 0), mb.add_const_int(i32, 1), mb.add_const_int(i32, 2)};
    const uint32_t f = mb.add_func("v", mb.t_fn(v, {i32, v4, h2, v4, out4}), false);
    mb.begin_func_body(f, 1);
    const std::vector<uint32_t> a = mb.mod.functions[f].arg_value_ids;
    auto emit = [&](InstKind kind, uint32_t type, std::vector<uint32_t> ops, uint32_t opcode = 0, uint32_t aux = 0, bool result = true) {
        AirInst i{};
        i.kind = kind;
        i.type_id = type;
        i.operands = std::move(ops);
        i.opcode = opcode;
        i.aux_type_id = aux;
        i.alignment = kind == InstKind::Store ? 8 : 0;
        return mb.emit(f, 0, i, result);
    };
    const uint32_t first = emit(InstKind::BinOp, i32, {a[0], three}, 2);
    auto place = [&](uint32_t k) { return emit(InstKind::Gep, out4, {a[4], emit(InstKind::BinOp, i32, {first, n[k]}, 0)}, 0, v4); };
    emit(InstKind::Store, v, {place(0), a[1]}, 0, 0, false);
    AirInst c{};
    c.kind = InstKind::Call;
    c.type_id = v2;
    c.aux_type_id = mb.mod.functions[to_float].func_type_id;
    c.callee_val_id = mb.mod.functions[to_float].value_id;
    c.operands = {a[2]};
    const uint32_t wide = mb.emit(f, 0, c);
    emit(InstKind::Store, v, {emit(InstKind::Cast, out2, {place(1)}, 11), wide}, 0, 0, false);
    emit(InstKind::Store, v, {place(2), a[3]}, 0, 0, false);
    AirInst ret{};
    ret.kind = InstKind::Ret;
    ret.type_id = v;
    mb.emit(f, 0, ret, false);
    AirEntryPointMeta entry;
    entry.stage = AirStage::Vertex;
    entry.func_val_id = mb.mod.functions[f].value_id;
    entry.func_name = "v";
    static const char *const kTypes[4] = {"uint", "float4", "half2", "float4"};
    for (uint32_t k = 0; k < 4; ++k) {
        AirArgMeta at = Module::attribute(k, kTypes[k]);
        at.kind = AirArgKind::VertexInput;
        at.arg_index = k;
        entry.inputs.push_back(at);
    }
    entry.inputs.push_back(make_buf_arg(4, 1, 1, 0, 16));
    mb.mod.entries = {entry};
    mb.mod.precompute_type_layouts();

    // red 1, green 0.5, blue 0; the largest mantissas with the largest exponent; the smallest number that is not 0, alone in blue
    static const uint32_t kWords[kVertices] = {16u << 27 | 128u << 9 | 256u, 31u << 27 | 511u << 18 | 511u << 9 | 511u, 1u << 18,
                                               0u, 15u << 27 | 3u, 24u << 27 | 1u << 18 | 2u << 9 | 3u};
    static const float kWant[kVertices][3] = {{1.0f, 0.5f, 0.0f}, {65408.0f, 65408.0f, 65408.0f}, {0.0f, 0.0f, 0x1p-24f}, {0, 0, 0},
                                              {0x3p-9f, 0, 0}, {3, 2, 1}};
    NmAirStageIn from{};
    from.attributes[1].format = from.attributes[2].format = 55;  // MTLVertexFormatFloatRGB9E5
    std::vector<float> out(kVertices * 12);
    std::string wrong;
    LoweringOptions opts;
    opts.stage_in = &from;
    opts.inspect_nir = [&](const nir_shader *nir) {
        NirExec exec;
        exec.workgroup_size = {kVertices, 1, 1};
        exec.buffers[kOut].resize(out.size() * 4);
        std::vector<uint32_t> in(kVertices * 64);
        for (uint32_t i = 0; i < kVertices; ++i) {
            in[i * 64] = i;
            in[i * 64 + 4] = kWords[i];
            in[i * 64 + 8] = kWords[i];
            for (uint32_t k = 0; k < 4; ++k) in[i * 64 + 12 + k] = fui(10.0f * i + k);
        }
        exec.buffers[kInputs].resize(in.size() * 4);
        std::memcpy(exec.buffers[kInputs].data(), in.data(), in.size() * 4);
        nir_shader *s = with_inputs_in_memory(nir);
        if (!exec.run(s)) wrong = exec.error;
        ralloc_free(s);
        std::memcpy(out.data(), exec.buffers[kOut].data(), out.size() * 4);
    };
    const LoweringResult r = compile_air_entry_to_ir3(compiler_829(), NM_AIR_CHIP_ADRENO_829, mb.mod, entry, opts);
    if (r.status != NM_AIR_OK) wrong = "refused: " + r.error_detail;
    for (uint32_t i = 0; i < kVertices && wrong.empty(); ++i) {
        const float *w = kWant[i];  // All of them are halves too, the largest as well
        const float want[12] = {w[0], w[1], w[2], 1.0f, w[0], w[1], 0, 0, 10.0f * i, 10.0f * i + 1, 10.0f * i + 2, 10.0f * i + 3};
        for (uint32_t k = 0; k < 12 && wrong.empty(); ++k)
            if (out[i * 12 + k] != want[k]) {
                char text[128];
                std::snprintf(text, sizeof(text), "vertex %u float %u: %g, not %g", i, k, out[i * 12 + k], want[k]);
                wrong = text;
            }
    }
    check(wrong.empty(), "attributes with a shared exponent", wrong);
}

} // namespace

int main() {
    test_shared_exponent();
    test_masks();
    test_off();
    test_run("a constant control point", 2);
    test_run("a control point chosen by the shader, kept inside the patch", -1);
    std::printf("test_air_patch: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}

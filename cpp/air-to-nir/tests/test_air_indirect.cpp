// SPDX-License-Identifier: BSD-2-Clause-Patent
// Kernels that encode indirect commands, built as AIR, compiled by the real pipeline for an Adreno 829 and run on the CPU just
// before ir3 takes over (nir_exec.hpp). What lies in memory afterwards is compared, to the last byte, with commands written
// through the structures of icb_layout.h, which is how the front end reads them.
#include "air_to_nir_internal.hpp"
#include "mod_builder.hpp"
#include "nir_exec.hpp"

#include "../../../schema/include/native_metal/icb_layout.h"

#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nm::air;
using namespace nm::air::test;

namespace {

constexpr uint32_t kCommands = 8, kThreads = 12;  // four threads more than there are commands
constexpr uint32_t kArguments = 0, kData = 1, kStore = 4, kSource = 5;  // NirExec::buffers
constexpr uint64_t va(uint32_t buffer, uint64_t offset = 0) { return (buffer + 1) * NirExec::kVaStep + offset; }
constexpr uint64_t kPipelineId = 0x1234567890ull, kDepthId = 0x4321ull;

int g_failed = 0;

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

// kernel void k(constant Arguments &a [[buffer(0)]], device uchar *data [[buffer(1)]], uint tid [[thread_position_in_grid]])
// struct Arguments { command_buffer to; render_pipeline_state pipeline; depth_stencil_state depth; command_buffer from; };
class Encoder {
public:
    using Body = std::function<void(Encoder &)>;
    uint32_t to = 0, pipeline = 0, depth = 0, from = 0, data = 0, tid = 0;  // values the body can use

    uint32_t i32(uint32_t v) { return constant(i32_, v); }
    uint32_t i64(uint64_t v) { return constant(i64_, v); }
    uint32_t f32(float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        auto it = floats_.find(bits);
        return it != floats_.end() ? it->second : floats_[bits] = mb_.add_const_float_bits(f32_, bits);
    }
    uint32_t size3(uint32_t x, uint32_t y, uint32_t z) {
        const auto key = std::make_tuple(x, y, z);
        auto it = sizes_.find(key);
        return it != sizes_.end() ? it->second : sizes_[key] = mb_.add_const_agg(v3_, {i32(x), i32(y), i32(z)});
    }
    uint32_t mul(uint32_t a, uint32_t b) {
        AirInst i{};
        i.kind = InstKind::BinOp;
        i.opcode = 2;
        i.type_id = i32_;
        i.operands = {a, b};
        return mb_.emit(fn_, 0, i);
    }
    uint32_t data_at(uint32_t byte_offset) { return gep(data, byte_offset, byte1_); }
    void call(const std::string &name, const std::vector<uint32_t> &args) {
        auto it = callees_.find(name);
        if (it == callees_.end()) {
            std::vector<uint32_t> types;
            for (uint32_t a : args) types.push_back(type_of(a));
            it = callees_.emplace(name, mb_.add_func(name, mb_.t_fn(void_, types), true)).first;
        }
        AirInst c{};
        c.kind = InstKind::Call;
        c.type_id = void_;
        c.aux_type_id = mb_.mod.functions[it->second].func_type_id;
        c.callee_val_id = mb_.mod.functions[it->second].value_id;
        c.operands = args;
        mb_.emit(fn_, 0, c, false);
    }

    bool allowed = true;  // LoweringOptions::indirect_commands

    // What the buffer at `kStore` holds after kThreads threads. Throws when the kernel is refused.
    std::vector<uint8_t> run(const std::vector<uint8_t> &store, const std::vector<uint8_t> &source, const Body &body) {
        void_ = mb_.t_void();
        i8_ = mb_.t_int(8);
        i32_ = mb_.t_int(32);
        i64_ = mb_.t_int(64);
        f32_ = mb_.t_float();
        v3_ = mb_.t_vec(i32_, 3);
        byte1_ = mb_.t_ptr(i8_, 1);
        byte2_ = mb_.t_ptr(i8_, 2);
        handle_ = mb_.t_ptr(mb_.t_opaque("struct._command_buffer_t"), 1);
        handle_at_ = mb_.t_ptr(handle_, 2);
        build(body);  // finds the constants and callees, which are numbered before the kernel's own values
        build(body);
        std::vector<uint8_t> result;
        std::string bad;
        LoweringOptions opts;
        opts.indirect_commands = allowed;
        opts.tier2_argbuf = true;  // as the front end asks: argument buffers are read as the memory they are
        opts.inspect_nir = [&](const nir_shader *nir) {
            NirExec exec;
            exec.workgroup_size = {kThreads, 1, 1};
            const uint64_t arguments[4] = {va(kStore), kPipelineId, kDepthId, va(kSource)};
            exec.buffers[kArguments].resize(sizeof(arguments));
            std::memcpy(exec.buffers[kArguments].data(), arguments, sizeof(arguments));
            exec.buffers[kData].resize(4096);
            exec.buffers[kStore] = store;
            exec.buffers[kSource] = source;
            if (!exec.run(nir)) bad = exec.error;
            result = exec.buffers[kStore];
        };
        const LoweringResult r = compile_air_entry_to_ir3(compiler_829(), NM_AIR_CHIP_ADRENO_829, mb_.mod, entry_, opts);
        if (r.status != NM_AIR_OK) throw std::runtime_error("refused: " + r.error_detail);
        if (!bad.empty()) throw std::runtime_error("not run: " + bad);
        return result;
    }

private:
    ModBuilder mb_;
    AirEntryPointMeta entry_;
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> constants_;
    std::map<uint32_t, uint32_t> floats_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> sizes_;
    std::map<std::string, uint32_t> callees_;
    uint32_t void_ = 0, i8_ = 0, i32_ = 0, i64_ = 0, f32_ = 0, v3_ = 0, byte1_ = 0, byte2_ = 0, handle_ = 0, handle_at_ = 0, fn_ = 0;

    uint32_t constant(uint32_t type, uint64_t v) {
        const auto key = std::make_pair(type, v);
        auto it = constants_.find(key);
        const uint64_t bits = type == i32_ ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v))) : v;
        return it != constants_.end() ? it->second : constants_[key] = mb_.add_const_int(type, bits);
    }
    uint32_t type_of(uint32_t value) const {
        const AirFunction &f = mb_.mod.functions[fn_];
        return value >= f.local_value_base ? f.local_values[value - f.local_value_base].type_id : mb_.mod.values[value].type_id;
    }
    uint32_t gep(uint32_t base, uint32_t byte_offset, uint32_t type) {
        AirInst g{};
        g.kind = InstKind::Gep;
        g.type_id = type;
        g.aux_type_id = i8_;
        g.operands = {base, byte_offset};
        return mb_.emit(fn_, 0, g);
    }
    uint32_t load_handle(uint32_t arguments, uint32_t byte_offset) {
        AirInst l{};
        l.kind = InstKind::Load;
        l.type_id = handle_;
        l.alignment = 8;
        l.operands = {gep(arguments, i32(byte_offset), handle_at_)};
        return mb_.emit(fn_, 0, l);
    }
    void build(const Body &body) {
        fn_ = mb_.add_func("k", mb_.t_fn(void_, {byte2_, byte1_, i32_}), false);
        for (uint32_t o : {0u, 8u, 16u, 24u}) i32(o);
        mb_.begin_func_body(fn_, 1);
        const std::vector<uint32_t> args = mb_.mod.functions[fn_].arg_value_ids;
        data = args[1];
        tid = args[2];
        to = load_handle(args[0], 0);
        pipeline = load_handle(args[0], 8);
        depth = load_handle(args[0], 16);
        from = load_handle(args[0], 24);
        body(*this);
        AirInst ret{};
        ret.kind = InstKind::Ret;
        ret.type_id = void_;
        mb_.emit(fn_, 0, ret, false);
        entry_ = AirEntryPointMeta{};
        entry_.stage = AirStage::Compute;
        entry_.func_val_id = mb_.mod.functions[fn_].value_id;
        entry_.func_name = "k";
        entry_.reqd_workgroup_size[0] = kThreads;
        entry_.reqd_workgroup_size[1] = entry_.reqd_workgroup_size[2] = 1;
        entry_.inputs = {make_buf_arg(0, 0, 2, 32, 32), make_buf_arg(1, 1, 1, 0, 1), make_sys_arg(2, AirArgKind::ThreadPosInGrid)};
        entry_.inputs[0].kind = AirArgKind::ArgumentBuffer;
        entry_.inputs[0].access = 1;
        mb_.mod.entries = {entry_};
        mb_.mod.precompute_type_layouts();
    }
};

// The memory of an indirect command buffer.
struct Store {
    NmIcbHeader h{};
    std::vector<uint8_t> bytes;

    Store(uint32_t vertex, uint32_t fragment, uint32_t threadgroup, uint8_t fill = 0) {
        h.magic = NM_ICB_MAGIC;
        h.command_count = kCommands;
        h.vertex_slots = vertex;
        h.fragment_slots = fragment;
        h.threadgroup_slots = threadgroup;
        h.fragment_offset = 128 + 16 * vertex;
        h.threadgroup_offset = h.fragment_offset + 16 * fragment;
        h.stride = (h.threadgroup_offset + 4 * threadgroup + 15) / 16 * 16;
        bytes.assign(64 + size_t(kThreads) * h.stride, fill);  // room behind the last command, which nobody may write
        std::memcpy(bytes.data(), &h, sizeof(h));
    }
    uint8_t *at(uint32_t i, uint32_t offset = 0) { return bytes.data() + 64 + i * h.stride + offset; }
    NmIcbCommand &command(uint32_t i) { return *reinterpret_cast<NmIcbCommand *>(at(i)); }
    NmIcbBinding &vertex(uint32_t i, uint32_t slot) { return reinterpret_cast<NmIcbBinding *>(at(i, 128))[slot]; }
    NmIcbBinding &fragment(uint32_t i, uint32_t slot) { return reinterpret_cast<NmIcbBinding *>(at(i, h.fragment_offset))[slot]; }
    uint32_t &threadgroup(uint32_t i, uint32_t slot) { return reinterpret_cast<uint32_t *>(at(i, h.threadgroup_offset))[slot]; }
};

void check(const char *name, Store before, const Encoder::Body &body, const std::function<void(Store &, uint32_t)> &expect,
           const std::vector<uint8_t> &source = {}) {
    std::string wrong;
    try {
        Store want = before;
        for (uint32_t i = 0; i < kCommands; ++i) expect(want, i);
        const std::vector<uint8_t> got = Encoder().run(before.bytes, source, body);
        for (size_t o = 0; o < want.bytes.size() && wrong.empty(); ++o) {
            if (o < got.size() && got[o] == want.bytes[o]) continue;
            const size_t in = o < 64 ? o : (o - 64) % want.h.stride;
            wrong = "byte " + std::to_string(in) + (o < 64 ? " of the header" : " of command " + std::to_string((o - 64) / want.h.stride)) +
                    ": " + (o < got.size() ? std::to_string(got[o]) : "missing") + ", not " + std::to_string(want.bytes[o]);
        }
    } catch (const std::exception &e) {
        wrong = e.what();
    }
    std::printf("[%s] %s%s%s\n", wrong.empty() ? "PASS" : "FAIL", name, wrong.empty() ? "" : ": ", wrong.c_str());
    g_failed += !wrong.empty();
}

void check_refused(const char *name, const Encoder::Body &body, bool allowed = true) {
    std::string said;
    try {
        Encoder e;
        e.allowed = allowed;
        (void)e.run(Store(1, 1, 0).bytes, {}, body);
    } catch (const std::exception &e) {
        said = e.what();
    }
    const bool ok = said.find("refused: ") == 0 && said.find(allowed ? "unsupported AIR/LLVM intrinsic" : "indirect command buffers are off") != std::string::npos;
    std::printf("[%s] %s is refused\n", ok ? "PASS" : "FAIL", name);
    g_failed += !ok;
}

void test_render() {
    check("a draw with buffers and a pipeline", Store(2, 1, 0),
          [](Encoder &e) {
              const uint32_t mine = e.mul(e.tid, e.i32(64));
              e.call("air.set_pipeline_state_render_command", {e.to, e.tid, e.pipeline});
              e.call("air.set_vertex_buffer_render_command.p1i8", {e.to, e.tid, e.data, e.i64(~0ull), e.i32(0)});
              e.call("air.set_vertex_buffer_render_command.p1i8", {e.to, e.tid, e.data_at(mine), e.i64(24), e.i32(1)});
              e.call("air.set_fragment_buffer_render_command.p1i8", {e.to, e.tid, e.data_at(mine), e.i32(0)});
              e.call("air.draw_primitives_render_command", {e.to, e.tid, e.i32(4), mine, e.i32(6), e.i32(2), e.tid});
          },
          [](Store &s, uint32_t i) {
              NmIcbCommand &c = s.command(i);
              c.op = NM_ICB_OP_DRAW;
              c.primitive = 4;
              c.pipeline = kPipelineId;
              const uint32_t args[4] = {i * 64, 6, 2, i};
              std::memcpy(c.args, args, sizeof(args));
              s.vertex(i, 0).address = va(kData);
              s.vertex(i, 1) = {va(kData, i * 64), 24};
              s.fragment(i, 0).address = va(kData, i * 64);
          });
    check("the older form of set_vertex_buffer, without a stride", Store(1, 0, 0),
          [](Encoder &e) { e.call("air.set_vertex_buffer_render_command.p1i8", {e.to, e.tid, e.data, e.i32(0)}); },
          [](Store &s, uint32_t i) { s.vertex(i, 0).address = va(kData); });
    for (const uint32_t bits : {16u, 32u}) {
        check(("an indexed draw with indices of " + std::to_string(bits) + " bits").c_str(), Store(0, 0, 0),
              [bits](Encoder &e) {
                  e.call("air.draw_indexed_primitives_render_command.p1i" + std::to_string(bits),
                         {e.to, e.tid, e.i32(3), e.i32(36), e.data_at(e.i32(128)), e.i32(5), e.i32(static_cast<uint32_t>(-7)), e.i32(9)});
              },
              [bits](Store &s, uint32_t i) {
                  NmIcbCommand &c = s.command(i);
                  c.op = NM_ICB_OP_DRAW_INDEXED;
                  c.primitive = 3;
                  c.index_type = bits == 32;  // MTLIndexTypeUInt16 is 0, MTLIndexTypeUInt32 1
                  c.index_buffer = va(kData, 128);
                  const uint32_t args[4] = {36, 5, static_cast<uint32_t>(-7), 9};
                  std::memcpy(c.args, args, sizeof(args));
              });
    }
    check("patches", Store(0, 0, 0),
          [](Encoder &e) {
              e.call("air.draw_patches_render_command.p1i32.p1i8", {e.to, e.tid, e.i32(16), e.i32(1), e.i32(2), e.data, e.i32(3), e.i32(4),
                                                                   e.data_at(e.i32(256)), e.i32(5), e.f32(2.0f)});
          },
          [](Store &s, uint32_t i) {
              NmIcbCommand &c = s.command(i);
              c.op = NM_ICB_OP_DRAW_PATCHES;
              c.primitive = 16;
              c.index_buffer = va(kData);
              c.factor_buffer = va(kData, 256);
              const uint32_t args[6] = {1, 2, 3, 4, 5, 0x40000000u};
              std::memcpy(c.args, args, sizeof(args));
          });
    check("indexed patches", Store(0, 0, 0),
          [](Encoder &e) {
              e.call("air.draw_indexed_patches_render_command.p1i32.p1i8.p1i8",
                     {e.to, e.tid, e.i32(4), e.i32(1), e.i32(2), e.data, e.data_at(e.i32(64)), e.i32(3), e.i32(4), e.data_at(e.i32(256)),
                      e.i32(5), e.f32(1.0f)});
          },
          [](Store &s, uint32_t i) {
              NmIcbCommand &c = s.command(i);
              c.op = NM_ICB_OP_DRAW_INDEXED_PATCHES;
              c.primitive = 4;
              c.index_buffer = va(kData);
              c.control_point_index_buffer = va(kData, 64);
              c.factor_buffer = va(kData, 256);
              const uint32_t args[6] = {1, 2, 3, 4, 5, 0x3f800000u};
              std::memcpy(c.args, args, sizeof(args));
          });
    check("the state a render command brings itself", Store(0, 0, 0),
          [](Encoder &e) {
              e.call("air.set_cull_mode_render_command", {e.to, e.tid, e.i32(2)});
              e.call("air.set_front_facing_winding_render_command", {e.to, e.tid, e.i32(1)});
              e.call("air.set_triangle_fill_mode_render_command", {e.to, e.tid, e.i32(1)});
              e.call("air.set_depth_clip_mode_render_command", {e.to, e.tid, e.i32(1)});
              e.call("air.set_depth_bias_render_command", {e.to, e.tid, e.f32(1.0f), e.f32(2.0f), e.f32(0.5f)});
              e.call("air.set_depth_stencil_state_render_command", {e.to, e.tid, e.depth});
          },
          [](Store &s, uint32_t i) {
              NmIcbCommand &c = s.command(i);
              c.cull_mode = 2;
              c.winding = c.fill_mode = c.clip_mode = 1;
              c.depth_bias[0] = 1.0f;
              c.depth_bias[1] = 2.0f;
              c.depth_bias[2] = 0.5f;
              c.depth_stencil = kDepthId;
              c.state_mask = NM_ICB_STATE_CULL | NM_ICB_STATE_WINDING | NM_ICB_STATE_FILL | NM_ICB_STATE_CLIP | NM_ICB_STATE_DEPTH_BIAS |
                             NM_ICB_STATE_DEPTH_STENCIL;
          });
}

void test_compute() {
    check("a dispatch with buffers, threadgroup memory and a barrier", Store(2, 0, 2),
          [](Encoder &e) {
              e.call("air.set_pipeline_state_compute_command", {e.to, e.tid, e.pipeline});
              e.call("air.set_kernel_buffer_compute_command.p1i8", {e.to, e.tid, e.data, e.i64(0), e.i32(1)});
              e.call("air.set_threadgroup_memory_length_compute_command", {e.to, e.tid, e.i32(48), e.i32(1)});
              e.call("air.set_barrier_compute_command", {e.to, e.tid});
              e.call("air.concurrent_dispatch_threadgroups_compute_command", {e.to, e.tid, e.size3(2, 3, 4), e.size3(8, 9, 10)});
          },
          [](Store &s, uint32_t i) {
              NmIcbCommand &c = s.command(i);
              c.op = NM_ICB_OP_DISPATCH_GROUPS;
              c.barrier = 1;
              c.pipeline = kPipelineId;
              const uint32_t args[6] = {2, 3, 4, 8, 9, 10};
              std::memcpy(c.args, args, sizeof(args));
              s.vertex(i, 1).address = va(kData);
              s.threadgroup(i, 1) = 48;
          });
    check("a dispatch in threads, the barrier taken back", Store(0, 0, 0),
          [](Encoder &e) {
              e.call("air.set_barrier_compute_command", {e.to, e.tid});
              e.call("air.clear_barrier_compute_command", {e.to, e.tid});
              e.call("air.concurrent_dispatch_threads_compute_command", {e.to, e.tid, e.size3(100, 1, 1), e.size3(32, 1, 1)});
          },
          [](Store &s, uint32_t i) {
              s.command(i).op = NM_ICB_OP_DISPATCH_THREADS;
              const uint32_t args[6] = {100, 1, 1, 32, 1, 1};
              std::memcpy(s.command(i).args, args, sizeof(args));
          });
}

void test_whole_commands() {
    check("reset empties a command", Store(1, 1, 0, 0x5a), [](Encoder &e) { e.call("air.reset_render_command", {e.to, e.tid}); },
          [](Store &s, uint32_t i) { s.command(i) = NmIcbCommand{}; });
    Store source(1, 0, 1);
    for (uint32_t i = 0; i < kCommands; ++i)
        for (uint32_t o = 0; o < source.h.stride; ++o) *source.at(i, o) = static_cast<uint8_t>(i * 31 + o);
    check("copy takes a whole command", Store(1, 0, 1), [](Encoder &e) { e.call("air.copy_compute_command", {e.to, e.tid, e.from, e.tid}); },
          [&](Store &s, uint32_t i) { std::memcpy(s.at(i), source.at(i), s.h.stride); }, source.bytes);
}

void test_limits() {
    check("buffers past the limits of the buffer are left out", Store(1, 1, 1),
          [](Encoder &e) {
              e.call("air.set_vertex_buffer_render_command.p1i8", {e.to, e.tid, e.data, e.i64(0), e.i32(1)});
              e.call("air.set_fragment_buffer_render_command.p1i8", {e.to, e.tid, e.data, e.i32(1)});
              e.call("air.set_threadgroup_memory_length_compute_command", {e.to, e.tid, e.i32(48), e.i32(1)});
          },
          [](Store &, uint32_t) {});
    check_refused("a mesh draw", [](Encoder &e) {
        e.call("air.draw_mesh_threads_render_command", {e.to, e.tid, e.size3(1, 1, 1), e.size3(1, 1, 1), e.size3(1, 1, 1)});
    });
    check_refused("a draw with an argument missing", [](Encoder &e) {
        e.call("air.draw_primitives_render_command", {e.to, e.tid, e.i32(3), e.i32(0), e.i32(6), e.i32(1)});
    });
    check_refused("a reset, when the driver has no indirect command buffers", [](Encoder &e) { e.call("air.reset_render_command", {e.to, e.tid}); }, false);
}

} // namespace

int main() {
    test_render();
    test_compute();
    test_whole_commands();
    test_limits();
    std::printf("test_air_indirect: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}

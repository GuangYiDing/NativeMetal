// SPDX-License-Identifier: BSD-2-Clause-Patent
// render_command and compute_command of the Metal Shading Language: a shader that encodes commands into an indirect command
// buffer. Each member function is one AIR function, whose first two arguments are the command_buffer handle and the number of
// the command. The handle is the GPU address of the buffer's memory, and encoding means writing the fields of icb_layout.h
// there; the front end reads them when the commands are executed (NMV2IndirectCommands.inc).
//
// The names and arguments of the AIR functions are the ones Apple's compiler emits. How copy_command looks is a guess after the
// other names.
#pragma once

#include "air_to_nir_internal.hpp"
// Relative, so that nothing that builds this directory needs another include path.
#include "../../../schema/include/native_metal/icb_layout.h"

#ifdef NM_AIR_HAS_MESA

#include <cstddef>
#include <initializer_list>
#include <string>
#include <vector>

namespace nm::air {

class IndirectCommandLowering {
public:
    // `args` are the arguments of the call; a pointer is its 64-bit address.
    IndirectCommandLowering(nir_builder *b, const std::vector<nir_def *> &args) : b_(b), a_(args) {}

    static bool is_mine(const std::string &name) {
        return name.rfind("air.", 0) == 0 &&
               (name.find("_render_command") != std::string::npos || name.find("_compute_command") != std::string::npos);
    }

    // False: a function this does not know, or not the arguments it should have. Then nothing has been built.
    bool lower(const std::string &name) {
        const size_t dot = name.find('.', 4);
        std::string call = name.substr(4, dot == std::string::npos ? std::string::npos : dot - 4);
        for (const char *kind : {"_render_command", "_compute_command"}) {
            const std::string k = kind;
            if (call.size() > k.size() && call.compare(call.size() - k.size(), k.size(), k) == 0) call.resize(call.size() - k.size());
        }
        const Call *c = find(call);
        if (!c || a_.size() < 2 || !well_formed(*c)) return false;
        const bool long_indices = name.size() > 2 && name.compare(name.size() - 2, 2, "32") == 0;

        nir_def *head = load_header(a_[0], 0), *slots = load_header(a_[0], 16);
        vertex_slots_ = nir_channel(b_, slots, 1);
        fragment_slots_ = nir_channel(b_, slots, 2);
        threadgroup_slots_ = nir_channel(b_, slots, 3);
        fragment_offset_ = nir_channel(b_, head, 3);
        threadgroup_offset_ = nir_channel(b_, slots, 0);
        stride_ = nir_channel(b_, head, 2);
        nir_push_if(b_, nir_ult(b_, a_[1], nir_channel(b_, head, 1)));  // a command that does not exist would hit other memory
        record_ = command(a_[0], a_[1]);
        build(c->what, long_indices);
        nir_pop_if(b_, nullptr);
        return true;
    }

private:
    enum What {
        kDraw, kDrawIndexed, kDrawPatches, kDrawIndexedPatches, kDispatchGroups, kDispatchThreads, kVertexBuffer, kFragmentBuffer,
        kPipeline, kReset, kCopy, kSetBarrier, kClearBarrier, kThreadgroupMemory, kCull, kWinding, kFill, kClip, kDepthBias,
        kDepthStencil,
    };
    // Arguments behind handle and number: p a pointer, i 32 bits, s a 64-bit stride that older compilers leave out, v three
    // times 32 bits.
    struct Call {
        const char *name;
        What what;
        const char *args;
    };
    static const Call *find(const std::string &name) {
        static const Call calls[] = {
            {"draw_primitives", kDraw, "iiiii"},
            {"draw_indexed_primitives", kDrawIndexed, "iipiii"},
            {"draw_patches", kDrawPatches, "iiipiipii"},
            {"draw_indexed_patches", kDrawIndexedPatches, "iiippiipii"},
            {"concurrent_dispatch_threadgroups", kDispatchGroups, "vv"},
            {"concurrent_dispatch_threads", kDispatchThreads, "vv"},
            {"set_vertex_buffer", kVertexBuffer, "psi"},
            {"set_kernel_buffer", kVertexBuffer, "psi"},
            {"set_fragment_buffer", kFragmentBuffer, "pi"},
            {"set_pipeline_state", kPipeline, "p"},
            {"reset", kReset, ""},
            {"copy", kCopy, "pi"},
            {"set_barrier", kSetBarrier, ""},
            {"clear_barrier", kClearBarrier, ""},
            {"set_threadgroup_memory_length", kThreadgroupMemory, "ii"},
            {"set_cull_mode", kCull, "i"},
            {"set_front_facing_winding", kWinding, "i"},
            {"set_triangle_fill_mode", kFill, "i"},
            {"set_depth_clip_mode", kClip, "i"},
            {"set_depth_bias", kDepthBias, "iii"},
            {"set_depth_stencil_state", kDepthStencil, "p"},
        };
        for (const Call &c : calls)
            if (name == c.name) return &c;
        return nullptr;
    }
    bool well_formed(const Call &c) {
        auto is = [&](size_t i, unsigned bits, unsigned lanes) {
            return i < a_.size() && a_[i] && a_[i]->bit_size == bits && a_[i]->num_components == lanes;
        };
        if (!is(0, 64, 1) || !is(1, 32, 1)) return false;
        size_t i = 2;
        for (const char *p = c.args; *p; ++p) {
            if (*p == 's') {
                if (!is(i, 64, 1)) continue;
                attribute_stride_ = a_[i++];
                continue;
            }
            if (!(*p == 'p' ? is(i, 64, 1) : is(i, 32, *p == 'v' ? 3 : 1))) return false;
            v_.push_back(a_[i++]);
        }
        return i == a_.size();
    }

    nir_def *load_header(nir_def *buffer, uint32_t offset) {  // the header never changes, so equal loads become one
        struct _nir_load_global_indices x{};
        x.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
        x.align_mul = 16;
        return _nir_build_load_global(b_, 4, 32, nir_iadd_imm(b_, buffer, offset), x);
    }
    nir_def *at(nir_def *address, nir_def *offset) { return nir_iadd(b_, address, nir_u2u64(b_, offset)); }
    nir_def *command(nir_def *buffer, nir_def *index) {  // 32 bits are enough: a buffer has at most 1 GiB (nm_icb.h)
        return at(buffer, nir_iadd_imm(b_, nir_imul(b_, index, stride_), sizeof(NmIcbHeader)));
    }
    void store(nir_def *address, uint32_t offset, std::initializer_list<nir_def *> words) {
        nir_def *lanes[4];
        unsigned n = 0;
        for (nir_def *w : words) lanes[n++] = w;
        struct _nir_store_global_indices x{};
        x.write_mask = (1u << n) - 1u;
        x.align_mul = 16;
        x.align_offset = offset & 15u;
        _nir_build_store_global(b_, n == 1 ? lanes[0] : nir_vec(b_, lanes, n), nir_iadd_imm(b_, address, offset), x);
    }
    void store_address(uint32_t offset, nir_def *address) { store(record_, offset, {low(address), high(address)}); }
    nir_def *low(nir_def *v) { return nir_unpack_64_2x32_split_x(b_, v); }
    nir_def *high(nir_def *v) { return nir_unpack_64_2x32_split_y(b_, v); }
    nir_def *imm(uint32_t v) { return nir_imm_int(b_, static_cast<int>(v)); }

    void bind(nir_def *slot, nir_def *slots, nir_def *first) {
        nir_def *stride = imm(0);
        // ~0 is Metal's "the stride of the pipeline", which is 0 in memory
        if (attribute_stride_) stride = nir_bcsel(b_, nir_ieq_imm(b_, high(attribute_stride_), 0), low(attribute_stride_), stride);
        nir_push_if(b_, nir_ult(b_, slot, slots));
        store(at(record_, nir_iadd(b_, first, nir_imul_imm(b_, slot, sizeof(NmIcbBinding)))), 0,
              {low(v_[0]), high(v_[0]), stride, imm(0)});
        nir_pop_if(b_, nullptr);
    }
    void state(uint32_t bit) {
        struct _nir_load_global_indices x{};
        x.align_mul = 16;
        x.align_offset = offsetof(NmIcbCommand, state_mask) & 15u;
        nir_def *mask = _nir_build_load_global(b_, 1, 32, nir_iadd_imm(b_, record_, offsetof(NmIcbCommand, state_mask)), x);
        store(record_, offsetof(NmIcbCommand, state_mask), {nir_ior_imm(b_, mask, bit)});
    }
    void copy_from(nir_def *buffer, nir_def *index) {  // the same limits in both buffers, as Metal asks
        nir_def *from = command(buffer, index);
        nir_variable *done = nir_local_variable_create(b_->impl, glsl_uint_type(), "copied");
        nir_store_var(b_, done, imm(0), 1);
        nir_loop *loop = nir_push_loop(b_);
        nir_def *offset = nir_load_var(b_, done);
        nir_break_if(b_, nir_uge(b_, offset, stride_));
        struct _nir_load_global_indices x{};
        x.align_mul = 16;
        nir_def *words = _nir_build_load_global(b_, 4, 32, at(from, offset), x);
        store(at(record_, offset), 0,
              {nir_channel(b_, words, 0), nir_channel(b_, words, 1), nir_channel(b_, words, 2), nir_channel(b_, words, 3)});
        nir_store_var(b_, done, nir_iadd_imm(b_, offset, 16), 1);
        nir_pop_loop(b_, loop);
    }

    void build(What what, bool long_indices) {
        constexpr uint32_t args = offsetof(NmIcbCommand, args);
        switch (what) {
            case kDraw:
                store(record_, 0, {imm(NM_ICB_OP_DRAW), v_[0]});
                store(record_, args, {v_[1], v_[2], v_[3], v_[4]});
                break;
            case kDrawIndexed:
                store(record_, 0, {imm(NM_ICB_OP_DRAW_INDEXED), v_[0], imm(long_indices ? 1u : 0u)});
                store_address(offsetof(NmIcbCommand, index_buffer), v_[2]);
                store(record_, args, {v_[1], v_[3], v_[4], v_[5]});
                break;
            case kDrawPatches:
            case kDrawIndexedPatches: {
                const bool indexed = what == kDrawIndexedPatches;
                nir_def *const *rest = &v_[indexed ? 5 : 4];  // instances, base instance, factors, factor stride, factor scale
                store(record_, 0, {imm(indexed ? NM_ICB_OP_DRAW_INDEXED_PATCHES : NM_ICB_OP_DRAW_PATCHES), v_[0]});
                store_address(offsetof(NmIcbCommand, index_buffer), v_[3]);
                store(record_, args, {v_[1], v_[2], rest[0], rest[1]});
                store(record_, args + 16, {rest[3], rest[4]});
                if (indexed) store_address(offsetof(NmIcbCommand, control_point_index_buffer), v_[4]);
                store_address(offsetof(NmIcbCommand, factor_buffer), rest[2]);
                break;
            }
            case kDispatchGroups:
            case kDispatchThreads:
                store(record_, 0, {imm(what == kDispatchGroups ? NM_ICB_OP_DISPATCH_GROUPS : NM_ICB_OP_DISPATCH_THREADS)});
                store(record_, args, {nir_channel(b_, v_[0], 0), nir_channel(b_, v_[0], 1), nir_channel(b_, v_[0], 2),
                                      nir_channel(b_, v_[1], 0)});
                store(record_, args + 16, {nir_channel(b_, v_[1], 1), nir_channel(b_, v_[1], 2)});
                break;
            case kVertexBuffer: bind(v_[1], vertex_slots_, imm(sizeof(NmIcbCommand))); break;
            case kFragmentBuffer: bind(v_[1], fragment_slots_, fragment_offset_); break;
            case kPipeline: store_address(offsetof(NmIcbCommand, pipeline), v_[0]); break;
            case kReset:  // the buffers stay: nothing reads them until the command draws again
                for (uint32_t o = 0; o < sizeof(NmIcbCommand); o += 16) store(record_, o, {imm(0), imm(0), imm(0), imm(0)});
                break;
            case kCopy: copy_from(v_[0], v_[1]); break;
            case kSetBarrier:
            case kClearBarrier: store(record_, offsetof(NmIcbCommand, barrier), {imm(what == kSetBarrier ? 1u : 0u)}); break;
            case kThreadgroupMemory:
                nir_push_if(b_, nir_ult(b_, v_[1], threadgroup_slots_));
                store_word(at(record_, nir_iadd(b_, threadgroup_offset_, nir_imul_imm(b_, v_[1], 4))), v_[0]);
                nir_pop_if(b_, nullptr);
                break;
            case kCull: field(offsetof(NmIcbCommand, cull_mode), NM_ICB_STATE_CULL); break;
            case kWinding: field(offsetof(NmIcbCommand, winding), NM_ICB_STATE_WINDING); break;
            case kFill: field(offsetof(NmIcbCommand, fill_mode), NM_ICB_STATE_FILL); break;
            case kClip: field(offsetof(NmIcbCommand, clip_mode), NM_ICB_STATE_CLIP); break;
            case kDepthBias:
                store(record_, offsetof(NmIcbCommand, depth_bias), {v_[0], v_[1], v_[2]});
                state(NM_ICB_STATE_DEPTH_BIAS);
                break;
            case kDepthStencil:
                store_address(offsetof(NmIcbCommand, depth_stencil), v_[0]);
                state(NM_ICB_STATE_DEPTH_STENCIL);
                break;
        }
    }
    void field(uint32_t offset, uint32_t bit) {
        store(record_, offset, {v_[0]});
        state(bit);
    }
    void store_word(nir_def *address, nir_def *word) {
        struct _nir_store_global_indices x{};
        x.write_mask = 1;
        x.align_mul = 4;
        _nir_build_store_global(b_, word, address, x);
    }

    nir_builder *b_;
    const std::vector<nir_def *> &a_;
    std::vector<nir_def *> v_;  // the arguments behind handle and number, without the stride
    nir_def *attribute_stride_ = nullptr, *record_ = nullptr, *stride_ = nullptr;
    nir_def *vertex_slots_ = nullptr, *fragment_slots_ = nullptr, *threadgroup_slots_ = nullptr;
    nir_def *fragment_offset_ = nullptr, *threadgroup_offset_ = nullptr;
};

} // namespace nm::air

#endif // NM_AIR_HAS_MESA

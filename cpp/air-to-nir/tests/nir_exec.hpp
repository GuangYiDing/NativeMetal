// SPDX-License-Identifier: BSD-2-Clause-Patent
// Runs a compute shader's NIR on the CPU, a whole workgroup in lockstep, so that tests can compare what the front end built with
// results from an independent source. Arithmetic is Mesa's own constant evaluation (nir_eval_const_opcode). Bindless descriptor
// slot N of set 0 is buffers[N]; slot 31 holds the table of the buffers' addresses (8 bytes each) that atomics and Tier-2 use.
// Slots with textures are in views.
#pragma once

#include "air_to_nir_internal.hpp"
#include "ray_model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

extern "C" {
#include "compiler/nir/nir_constant_expressions.h"
}

namespace nm::air::test {

// Texels of 4 x 32 bits. The faces of cube n are the layers 6n to 6n + 5.
struct Texture {
    using Texel = std::array<uint32_t, 4>;
    uint32_t dim = 2; // As AirArgMeta::tex_dim: 2 = 2D, 3 = 3D, 4 = cube, 5 = texture_buffer
    bool array = false;
    uint32_t width = 1, height = 1, layers = 1;
    std::vector<std::vector<Texel>> levels;

    uint32_t across(uint32_t level) const { return std::max(width >> level, 1u); }
    uint32_t down(uint32_t level) const { return std::max(height >> level, 1u); }
    void allocate(uint32_t count) {
        levels.resize(count);
        for (uint32_t l = 0; l < count; ++l) levels[l].resize(size_t(across(l)) * down(l) * layers);
    }
    Texel *at(uint64_t level, uint64_t x, uint64_t y, uint64_t layer) {
        if (level >= levels.size() || x >= across(static_cast<uint32_t>(level)) || y >= down(static_cast<uint32_t>(level)) || layer >= layers) return nullptr;
        return &levels[level][(layer * down(static_cast<uint32_t>(level)) + y) * across(static_cast<uint32_t>(level)) + x];
    }
};

class NirExec {
public:
    // What a descriptor slot shows: a texture from this level on. An image operation gets that level whatever its own lod says.
    struct View { Texture *texture = nullptr; uint32_t level = 0; };
    std::map<uint32_t, View> views;
    std::vector<uint8_t> buffers[32];
    std::set<uint64_t> constant_buffers; // The slots that load_ubo has named
    std::array<uint32_t, 3> workgroup_size{1, 1, 1}, num_workgroups{1, 1, 1};
    std::array<uint32_t, 3> first_workgroup{0, 0, 0}; // The ones before it are left out
    std::array<uint32_t, 3> grid{0, 0, 0}; // In threads, when that is not whole workgroups: the last ones are smaller, and packed into waves
    uint32_t subgroup_size = 64;
    // Adreno as measured on an Adreno 829: rcp, rsq, sqrt, exp2 and log2 miss the nearest value by one or two units in the last
    // place (which way is decided by the bits of the operand), 32-bit denormals are zero, a plain conversion to half truncates,
    // mad rounds twice. sin and cos lose accuracy near their zeros.
    bool hardware = false;
    std::string error;
    uint64_t rays_tested = 0; // How often a ray met a node (ray_model.hpp)
    uint64_t leaves_again = 0; // How often a thread tested a triangle or box that it had tested before
    std::map<uint32_t, std::vector<uint32_t>> outputs; // Of a vertex or fragment shader, 4 words for each lane, by VARYING_SLOT or FRAG_RESULT

    static constexpr uint32_t kSetStep = 1u << 20; // Between the slots of two descriptor sets
    uint32_t set_of_buffers = 0; // The one that has the descriptors of `buffers`
    static constexpr uint64_t kVaStep = 1ull << 40; // Address of buffers[n]: (n + 1) * kVaStep

    bool run(const nir_shader *s) {
        shader_ = s;
        if (buffers[31].empty()) {
            buffers[31].resize(256);
            for (uint64_t i = 0; i < 31; ++i) {
                const uint64_t va = (i + 1) * kVaStep;
                std::memcpy(&buffers[31][i * 8], &va, 8);
            }
        }
        nir_function_impl *impl = nir_shader_get_entrypoint(const_cast<nir_shader *>(s));
        for (uint32_t z = first_workgroup[2]; z < num_workgroups[2]; ++z)
            for (uint32_t y = first_workgroup[1]; y < num_workgroups[1]; ++y)
                for (uint32_t x = first_workgroup[0]; x < num_workgroups[0]; ++x) {
                    group_ = {x, y, z};
                    here_ = workgroup_size;
                    if (grid[0]) for (uint32_t c = 0; c < 3; ++c) here_[c] = std::min(workgroup_size[c], grid[c] - group_[c] * workgroup_size[c]);
                    lanes_ = here_[0] * here_[1] * here_[2];
                    shared_.assign(s->info.shared_size + 65536u, 0);
                    defs_.assign(impl->ssa_alloc, {});
                    came_from_.assign(lanes_, nullptr);
                    Mask m(lanes_, 1);
                    exec_list(&impl->body, m);
                    if (!error.empty()) return false;
                }
        return true;
    }

private:
    using Mask = std::vector<uint8_t>;
    using Value = std::vector<nir_const_value>; // lanes * components

    const nir_shader *shader_ = nullptr;
    uint32_t lanes_ = 0;
    std::array<uint32_t, 3> group_{}, here_{};
    std::vector<Value> defs_;
    std::vector<uint8_t> shared_;
    std::set<const Texture *> written_;
    std::vector<const nir_block *> came_from_;
    std::set<std::array<uint64_t, 5>> leaves_seen_; // Workgroup, lane, address, two words of the ray
    struct Loop { Mask brk, cont; };
    std::vector<Loop> loops_;

    static bool any(const Mask &m) {
        for (uint8_t v : m) if (v) return true;
        return false;
    }
    void fail(const std::string &m) { if (error.empty()) error = m; }

    const nir_const_value &src(const nir_src &s, uint32_t lane, uint32_t c = 0) const {
        return defs_[s.ssa->index][lane * s.ssa->num_components + c];
    }
    static uint64_t as_u64(const nir_const_value &v, unsigned bits) {
        return bits == 64 ? v.u64 : bits == 32 ? v.u32 : bits == 16 ? v.u16 : bits == 8 ? v.u8 : v.b ? 1u : 0u;
    }
    static nir_const_value from_u64(uint64_t v, unsigned bits) {
        nir_const_value r;
        std::memset(&r, 0, sizeof r);
        if (bits == 64) r.u64 = v; else if (bits == 32) r.u32 = static_cast<uint32_t>(v);
        else if (bits == 16) r.u16 = static_cast<uint16_t>(v); else if (bits == 8) r.u8 = static_cast<uint8_t>(v); else r.b = v & 1;
        return r;
    }
    uint64_t usrc(const nir_src &s, uint32_t lane, uint32_t c = 0) const { return as_u64(src(s, lane, c), s.ssa->bit_size); }

    void exec_list(const struct exec_list *l, Mask &m) {
        foreach_list_typed(nir_cf_node, node, node, l) {
            if (!error.empty() || !any(m)) return;
            switch (node->type) {
                case nir_cf_node_block: exec_block(nir_cf_node_as_block(node), m); break;
                case nir_cf_node_if: {
                    nir_if *nif = nir_cf_node_as_if(node);
                    Mask t = m, e = m;
                    for (uint32_t i = 0; i < lanes_; ++i) {
                        if (!m[i]) continue;
                        const bool c = usrc(nif->condition, i) != 0;
                        t[i] = c;
                        e[i] = !c;
                    }
                    if (any(t)) exec_list(&nif->then_list, t);
                    if (any(e)) exec_list(&nif->else_list, e);
                    for (uint32_t i = 0; i < lanes_; ++i) m[i] = t[i] | e[i];
                    break;
                }
                case nir_cf_node_loop: {
                    nir_loop *loop = nir_cf_node_as_loop(node);
                    if (nir_loop_has_continue_construct(loop)) { fail("loop with a continue construct"); return; }
                    loops_.push_back({Mask(lanes_, 0), Mask(lanes_, 0)});
                    Mask alive = m;
                    for (uint32_t n = 0; any(alive) && error.empty(); ++n) {
                        if (n > 100000u) { fail("endless loop"); break; }
                        exec_list(&loop->body, alive);
                        for (uint32_t i = 0; i < lanes_; ++i) { alive[i] |= loops_.back().cont[i]; loops_.back().cont[i] = 0; }
                    }
                    m = loops_.back().brk;
                    loops_.pop_back();
                    break;
                }
                default: fail("control flow node"); return;
            }
        }
    }

    void exec_block(nir_block *b, Mask &m) {
        std::vector<std::pair<uint32_t, Value>> phis;
        nir_foreach_phi(phi, b) {
            Value v = defs_[phi->def.index];
            v.resize(size_t(lanes_) * phi->def.num_components);
            nir_foreach_phi_src(ps, phi) {
                for (uint32_t i = 0; i < lanes_; ++i) {
                    if (!m[i] || came_from_[i] != ps->pred) continue;
                    for (uint32_t c = 0; c < phi->def.num_components; ++c) v[i * phi->def.num_components + c] = src(ps->src, i, c);
                }
            }
            phis.emplace_back(phi->def.index, std::move(v));
        }
        for (auto &[i, v] : phis) defs_[i] = std::move(v);
        for (uint32_t i = 0; i < lanes_; ++i) if (m[i]) came_from_[i] = b;
        nir_foreach_instr(instr, b) {
            if (!error.empty()) return;
            switch (instr->type) {
                case nir_instr_type_phi: break;
                case nir_instr_type_alu: exec_alu(nir_instr_as_alu(instr), m); break;
                case nir_instr_type_intrinsic: exec_intrinsic(nir_instr_as_intrinsic(instr), m); break;
                case nir_instr_type_tex: exec_tex(nir_instr_as_tex(instr), m); break;
                case nir_instr_type_load_const: {
                    nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                    Value &d = def(lc->def);
                    for (uint32_t i = 0; i < lanes_; ++i)
                        for (uint32_t c = 0; c < lc->def.num_components; ++c) d[i * lc->def.num_components + c] = lc->value[c];
                    break;
                }
                case nir_instr_type_undef: {
                    Value &d = def(nir_instr_as_undef(instr)->def);
                    std::memset(d.data(), 0xa5, d.size() * sizeof d[0]);
                    break;
                }
                case nir_instr_type_jump: {
                    const nir_jump_type t = nir_instr_as_jump(instr)->type;
                    for (uint32_t i = 0; i < lanes_; ++i) {
                        if (!m[i]) continue;
                        if (t == nir_jump_break) loops_.back().brk[i] = 1;
                        else if (t == nir_jump_continue) loops_.back().cont[i] = 1;
                        m[i] = 0;
                    }
                    break;
                }
                default: fail("instruction type " + std::to_string(instr->type)); return;
            }
        }
    }

    Value &def(const nir_def &d) {
        Value &v = defs_[d.index];
        v.resize(size_t(lanes_) * d.num_components);
        return v;
    }

    static float off_by(float r, uint32_t bits, int most) {
        if (!std::isfinite(r) || r == 0.0f) return r;
        const int n = static_cast<int>((bits * 2654435761u) >> 20) % (2 * most + 1) - most;
        int32_t i;
        std::memcpy(&i, &r, 4);
        i += n;
        std::memcpy(&r, &i, 4);
        return r;
    }

    // A conversion to an integer of up to 32 bits cuts off the fraction and saturates; Mesa's evaluation gives 0 out of range.
    static bool to_int(nir_op op, const nir_const_value &a, unsigned src_bits, nir_const_value &r) {
        const double x = src_bits == 16 ? _mesa_half_to_float(a.u16) : a.f32;
        auto in = [&](double lo, double hi) { return static_cast<int64_t>(x != x ? 0.0 : std::fmin(std::fmax(std::trunc(x), lo), hi)); };
        switch (op) {
            case nir_op_f2i8: r.i8 = static_cast<int8_t>(in(-128, 127)); return true;
            case nir_op_f2u8: r.u8 = static_cast<uint8_t>(in(0, 255)); return true;
            case nir_op_f2i16: r.i16 = static_cast<int16_t>(in(-32768, 32767)); return true;
            case nir_op_f2u16: r.u16 = static_cast<uint16_t>(in(0, 65535)); return true;
            case nir_op_f2i32: r.i32 = static_cast<int32_t>(in(-2147483648.0, 2147483647.0)); return true;
            case nir_op_f2u32: r.u32 = static_cast<uint32_t>(in(0, 4294967295.0)); return true;
            default: return false;
        }
    }

    // The instructions whose result on the hardware is not the nearest value.
    bool hardware_alu(nir_op op, const nir_const_value &a, unsigned src_bits, nir_const_value &r) const {
        if (src_bits != 32) return false;
        const float x = std::fpclassify(a.f32) == FP_SUBNORMAL ? std::copysign(0.0f, a.f32) : a.f32;
        float y;
        switch (op) {
            case nir_op_frcp: y = off_by(1.0f / x, a.u32, 1); break;
            case nir_op_frsq: y = off_by(static_cast<float>(1.0 / std::sqrt(static_cast<double>(x))), a.u32, 1); break;
            case nir_op_fsqrt: y = off_by(std::sqrt(x), a.u32, 1); break;
            case nir_op_fexp2: y = off_by(static_cast<float>(std::exp2(static_cast<double>(x))), a.u32, 2); break;
            case nir_op_flog2: y = off_by(static_cast<float>(std::log2(static_cast<double>(x))), a.u32, 2); break;
            case nir_op_fsin:
            case nir_op_fcos: {
                const float t = x * 0.15915494f + 0.5f, w = 6.2831853f * (t - std::floor(t)) - 3.14159265f;
                y = (op == nir_op_fsin ? std::sin(w) : std::cos(w)) + 0x1p-22f * static_cast<float>(static_cast<int>(a.u32 % 5u) - 2);
                break;
            }
            case nir_op_f2f16: r.u16 = _mesa_float_to_float16_rtz(a.f32); return true;
            default: return false;
        }
        if (std::fpclassify(y) == FP_SUBNORMAL) y = std::copysign(0.0f, y);
        r.f32 = y;
        return true;
    }

    void exec_alu(const nir_alu_instr *alu, const Mask &m) {
        const nir_op_info &info = nir_op_infos[alu->op];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0u : alu->def.bit_size;
        for (unsigned i = 0; i < info.num_inputs; ++i)
            if (!bits && !nir_alu_type_get_type_size(info.input_types[i])) bits = alu->src[i].src.ssa->bit_size;
        if (!bits) bits = 32;
        const unsigned mode = hardware ? static_cast<unsigned>(FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32) : 0u;
        Value &d = def(alu->def);
        const uint32_t nc = alu->def.num_components;
        nir_const_value in[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS], *ps[NIR_ALU_MAX_INPUTS], out[NIR_MAX_VEC_COMPONENTS];
        for (unsigned i = 0; i < info.num_inputs; ++i) ps[i] = in[i];
        for (uint32_t l = 0; l < lanes_; ++l) {
            if (!m[l]) continue;
            for (unsigned i = 0; i < info.num_inputs; ++i)
                for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c) in[i][c] = src(alu->src[i].src, l, alu->src[i].swizzle[c]);
            std::memset(out, 0, sizeof out);
            const unsigned src_bits = alu->src[0].src.ssa->bit_size;
            bool done = info.num_inputs == 1;
            for (uint32_t c = 0; done && c < nc; ++c) done = to_int(alu->op, in[0][c], src_bits, out[c]) || (hardware && hardware_alu(alu->op, in[0][c], src_bits, out[c]));
            if (!done) nir_eval_const_opcode(alu->op, out, nullptr, nc, bits, ps, mode);
            for (uint32_t c = 0; c < nc; ++c) d[l * nc + c] = out[c];
        }
    }

    // buffer N of a descriptor, or of an address
    uint8_t *buffer_at(uint64_t slot, uint64_t off, uint32_t size) {
        if (slot >= 32 || off + size > buffers[slot].size()) {
            fail("access outside buffer " + std::to_string(slot) + " at " + std::to_string(off));
            return nullptr;
        }
        return &buffers[slot][off];
    }
    uint8_t *shared_at(uint64_t off, uint32_t size) {
        if (off + size <= shared_.size()) return &shared_[off];
        fail("access outside threadgroup memory");
        return nullptr;
    }
    uint8_t *va_at(uint64_t va, uint32_t size) { return buffer_at(va / kVaStep - 1, va % kVaStep, size); }

    static uint64_t alu2(nir_op op, unsigned bits, uint64_t a, uint64_t b) {
        nir_const_value x = from_u64(a, bits), y = from_u64(b, bits), r, *s[2] = {&x, &y};
        std::memset(&r, 0, sizeof r);
        nir_eval_const_opcode(op, &r, nullptr, 1, bits, s, 0);
        return as_u64(r, bits);
    }

    static uint64_t identity(nir_op op, unsigned bits) {
        if (op == nir_op_fmul) return bits == 16 ? 0x3c00u : 0x3f800000u;
        if (op == nir_op_fmin) return bits == 16 ? 0x7c00u : 0x7f800000u;
        if (op == nir_op_fmax) return bits == 16 ? 0xfc00u : 0xff800000u;
        nir_const_value v = nir_alu_binop_identity(op, bits);
        return as_u64(v, bits);
    }

    template <class F> void per_component(const nir_intrinsic_instr *in, const Mask &m, F f) { fill(in->def, m, f); }
    template <class F> void fill(const nir_def &to, const Mask &m, F f) { // f(lane, component) -> bits
        Value &d = def(to);
        const uint32_t nc = to.num_components;
        Value r = d;
        for (uint32_t l = 0; l < lanes_; ++l)
            if (m[l]) for (uint32_t c = 0; c < nc; ++c) r[l * nc + c] = from_u64(f(l, c), to.bit_size);
        defs_[to.index] = std::move(r);
    }

    View view(uint64_t slot) {
        auto it = views.find(static_cast<uint32_t>(slot));
        if (it != views.end()) return it->second;
        fail("no texture in slot " + std::to_string(slot));
        static Texture nothing;
        return {&nothing, 0};
    }
    static uint64_t texel_bits(const Texture::Texel *t, uint32_t c, unsigned bits, bool is_float) {
        if (!t) return 0;
        return bits == 16 && is_float ? _mesa_float_to_half(std::bit_cast<float>((*t)[c])) : (*t)[c];
    }

    // Queries, fetches, and samples of a cube with a nearest sampler.
    void exec_tex(const nir_tex_instr *t, const Mask &m) {
        const int handle = nir_tex_instr_src_index(t, nir_tex_src_texture_handle), coord = nir_tex_instr_src_index(t, nir_tex_src_coord),
                  lod = nir_tex_instr_src_index(t, nir_tex_src_lod);
        const bool is_float = nir_alu_type_get_base_type(t->dest_type) == nir_type_float;
        if (handle < 0) { fail("texture without a handle"); return; }
        fill(t->def, m, [&](uint32_t l, uint32_t c) -> uint64_t {
            const View v = view(usrc(t->src[handle].src, l));
            const auto at = [&](uint32_t k) { return usrc(t->src[coord].src, l, k); };
            const uint64_t want = lod < 0 ? 0 : usrc(t->src[lod].src, l);
            if (t->op == nir_texop_txs) {
                const uint32_t level = v.level + static_cast<uint32_t>(want);
                const uint32_t layers = v.texture->dim == 4 ? v.texture->layers / 6 : v.texture->layers;
                return c == 0 ? v.texture->across(level) : c == 1 ? v.texture->down(level) : layers;
            }
            if (t->op == nir_texop_query_levels) return v.texture->levels.size() - v.level;
            if (written_.count(v.texture)) fail("read through the texture cache after a write");
            if (t->op == nir_texop_txf) {
                if (t->sampler_dim == GLSL_SAMPLER_DIM_CUBE || v.texture->dim == 4) fail("fetch from a cube");
                return texel_bits(v.texture->at(v.level + want, at(0), at(1), t->coord_components > 2 ? at(2) : 0), c, t->def.bit_size, is_float);
            }
            if (t->op != nir_texop_txl || t->sampler_dim != GLSL_SAMPLER_DIM_CUBE || v.texture->dim != 4) { fail("texture operation " + std::to_string(t->op)); return 0; }
            // Vulkan 1.3, "Cube Map Face Selection and Transformations"
            float r[3], level = std::bit_cast<float>(static_cast<uint32_t>(want));
            for (uint32_t k = 0; k < 3; ++k) r[k] = std::bit_cast<float>(static_cast<uint32_t>(at(k)));
            const float x = std::fabs(r[0]), y = std::fabs(r[1]), z = std::fabs(r[2]), major = std::max({x, y, z});
            uint32_t face;
            float sc, tc;
            if (z == major) { face = r[2] < 0 ? 5 : 4; sc = r[2] < 0 ? -r[0] : r[0]; tc = -r[1]; }
            else if (y == major) { face = r[1] < 0 ? 3 : 2; sc = r[0]; tc = r[1] < 0 ? -r[2] : r[2]; }
            else { face = r[0] < 0 ? 1 : 0; sc = r[0] < 0 ? r[2] : -r[2]; tc = -r[1]; }
            const uint32_t n = v.level + static_cast<uint32_t>(level);
            const auto texel = [&](float w, uint32_t size) { return static_cast<uint64_t>(std::clamp((w / major + 1) / 2 * float(size), 0.0f, float(size - 1))); };
            const uint64_t cube = t->is_array ? static_cast<uint64_t>(std::bit_cast<float>(static_cast<uint32_t>(at(3)))) : 0;
            return texel_bits(v.texture->at(n, texel(sc, v.texture->across(n)), texel(tc, v.texture->down(n)), cube * 6 + face), c, t->def.bit_size, is_float);
        });
    }

    Texture::Texel *image_at(const nir_intrinsic_instr *in, uint32_t l) {
        const View v = view(usrc(in->src[0], l));
        const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
        const bool has_layer = nir_intrinsic_image_array(in) || dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE;
        return v.texture->at(v.level, usrc(in->src[1], l, 0), dim == GLSL_SAMPLER_DIM_BUF ? 0 : usrc(in->src[1], l, 1), has_layer ? usrc(in->src[1], l, 2) : 0);
    }

    template <class F> void load(const nir_intrinsic_instr *in, const Mask &m, F where) {
        const uint32_t size = in->def.bit_size / 8;
        per_component(in, m, [&](uint32_t l, uint32_t c) {
            uint64_t v = 0;
            if (const uint8_t *p = where(l, c * size, size)) std::memcpy(&v, p, size);
            return v;
        });
    }
    template <class F> void store(const nir_intrinsic_instr *in, const Mask &m, F where) {
        const nir_src &val = in->src[0];
        const uint32_t size = val.ssa->bit_size / 8;
        for (uint32_t l = 0; l < lanes_; ++l)
            for (uint32_t c = 0; m[l] && c < val.ssa->num_components; ++c) {
                const uint64_t v = usrc(val, l, c);
                if (!(nir_intrinsic_write_mask(in) >> c & 1)) continue;
                if (uint8_t *p = where(l, c * size, size)) std::memcpy(p, &v, size);
            }
    }
    template <class F> void atomic(const nir_intrinsic_instr *in, const Mask &m, unsigned data, bool swap, F where) {
        const uint32_t size = in->def.bit_size / 8;
        per_component(in, m, [&](uint32_t l, uint32_t) {
            uint64_t old = 0;
            uint8_t *p = where(l, 0, size);
            if (!p) return old;
            std::memcpy(&old, p, size);
            uint64_t v = usrc(in->src[data], l);
            if (swap) v = old == v ? usrc(in->src[data + 1], l) : old;
            else if (nir_intrinsic_atomic_op(in) != nir_atomic_op_xchg) v = alu2(nir_atomic_op_to_alu(nir_intrinsic_atomic_op(in)), in->def.bit_size, old, v);
            std::memcpy(p, &v, size);
            return old;
        });
    }

    uint32_t local_id(uint32_t lane, uint32_t c) const {
        return c == 0 ? lane % here_[0] : c == 1 ? lane / here_[0] % here_[1] : lane / (here_[0] * here_[1]);
    }

    void exec_intrinsic(const nir_intrinsic_instr *in, const Mask &m) {
        const uint32_t sg = subgroup_size;
        auto first = [&](uint32_t l) { uint32_t k = l / sg * sg; while (!m[k]) ++k; return k; };
        auto lane_or_self = [&](uint32_t l, int64_t want) { // A lane that is off, or not there, has no defined value
            const uint64_t k = uint64_t(l / sg) * sg + static_cast<uint64_t>(want);
            return want >= 0 && want < int64_t(sg) && k < lanes_ && m[k] ? static_cast<uint32_t>(k) : UINT32_MAX;
        };
        auto pick = [&](auto want) {
            per_component(in, m, [&](uint32_t l, uint32_t c) {
                const uint32_t k = lane_or_self(l, want(l));
                return k == UINT32_MAX ? 0xdeadbeefdeadbeefull : usrc(in->src[0], k, c);
            });
        };
        auto fold = [&](uint32_t cluster, auto upto) {
            const nir_op op = static_cast<nir_op>(nir_intrinsic_reduction_op(in));
            per_component(in, m, [&](uint32_t l, uint32_t c) {
                const uint32_t n = cluster ? cluster : sg, base = l / n * n;
                uint64_t acc = identity(op, in->def.bit_size);
                for (uint32_t k = base; k < std::min(base + n, lanes_); ++k)
                    if (m[k] && upto(l, k)) acc = alu2(op, in->def.bit_size, acc, usrc(in->src[0], k, c));
                return acc;
            });
        };
        // Bytes: the passes of ir3_pipeline.cpp count some offsets in elements.
        const uint32_t shift = nir_intrinsic_has_offset_shift(in) ? nir_intrinsic_offset_shift(in) : 0;
        const auto offset = [&](uint32_t src, uint32_t l) { return usrc(in->src[src], l) << shift; };
        const auto address = [&](uint32_t src, uint32_t l) { return usrc(in->src[src], l) + ((usrc(in->src[src + 1], l) + uint64_t(int64_t(nir_intrinsic_base(in)))) << shift); };
        switch (in->intrinsic) {
            case nir_intrinsic_bindless_resource_ir3:
                per_component(in, m, [&](uint32_t l, uint32_t) { return usrc(in->src[0], l) + nir_intrinsic_desc_set(in) * kSetStep; });
                return;
            case nir_intrinsic_load_ubo:
                for (uint32_t l = 0; l < lanes_; ++l) if (m[l]) constant_buffers.insert(usrc(in->src[0], l));
                [[fallthrough]];
            case nir_intrinsic_load_ssbo:
                load(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return buffer_at(usrc(in->src[0], l) - uint64_t(set_of_buffers) * kSetStep, offset(1, l) + o, n); });
                return;
            case nir_intrinsic_store_ssbo:
                store(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return buffer_at(usrc(in->src[1], l), offset(2, l) + o, n); });
                return;
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
                atomic(in, m, 2, in->intrinsic == nir_intrinsic_ssbo_atomic_swap,
                       [&](uint32_t l, uint32_t o, uint32_t n) { return buffer_at(usrc(in->src[0], l), offset(1, l) + o, n); });
                return;
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
                load(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return va_at(usrc(in->src[0], l) + o, n); });
                return;
            case nir_intrinsic_store_global:
                store(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return va_at(usrc(in->src[1], l) + o, n); });
                return;
            case nir_intrinsic_load_global_offset:
                load(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return va_at(address(0, l) + o, n); });
                return;
            case nir_intrinsic_store_global_offset:
                store(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return va_at(address(1, l) + o, n); });
                return;
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
                atomic(in, m, 1, in->intrinsic == nir_intrinsic_global_atomic_swap,
                       [&](uint32_t l, uint32_t o, uint32_t n) { return va_at(usrc(in->src[0], l) + o, n); });
                return;
            case nir_intrinsic_ray_intersection_ir3: {
                std::vector<std::array<uint32_t, 5>> r(lanes_);
                for (uint32_t l = 0; l < lanes_; ++l) {
                    if (!m[l]) continue;
                    ++rays_tested;
                    const uint64_t base = usrc(in->src[0], l, 0) | usrc(in->src[0], l, 1) << 32;
                    const uint8_t *p = va_at(base + usrc(in->src[1], l) * 64, 64);
                    if (!p) return;
                    uint32_t words[16];
                    std::memcpy(words, p, sizeof words);
                    float ray[8];
                    for (uint32_t c = 0; c < 8; ++c) ray[c] = src(in->src[2], l, c).f32;
                    if (base % 64 || RayNode{words}.extra_primitives()) { fail("node of rays"); return; }
                    // The same leaf once more is right only in another instance, where the ray is another one
                    if (RayNode{words}.leaf()) leaves_again += !leaves_seen_.insert({group_[0], l, base + usrc(in->src[1], l) * 64, std::bit_cast<uint32_t>(ray[0]), std::bit_cast<uint32_t>(ray[5])}).second;
                    r[l] = ray_intersection({words}, ray, static_cast<uint32_t>(usrc(in->src[3], l)));
                }
                per_component(in, m, [&](uint32_t l, uint32_t c) { return r[l][c]; });
                return;
            }
            case nir_intrinsic_load_shared:
                load(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return shared_at(nir_intrinsic_base(in) + usrc(in->src[0], l) + o, n); });
                return;
            case nir_intrinsic_store_shared:
                store(in, m, [&](uint32_t l, uint32_t o, uint32_t n) { return shared_at(nir_intrinsic_base(in) + usrc(in->src[1], l) + o, n); });
                return;
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
                atomic(in, m, 1, in->intrinsic == nir_intrinsic_shared_atomic_swap,
                       [&](uint32_t l, uint32_t o, uint32_t n) { return shared_at(nir_intrinsic_base(in) + usrc(in->src[0], l) + o, n); });
                return;
            case nir_intrinsic_barrier: return;
            case nir_intrinsic_bindless_image_load: {
                const bool is_float = nir_alu_type_get_base_type(nir_intrinsic_dest_type(in)) == nir_type_float;
                per_component(in, m, [&](uint32_t l, uint32_t c) { return texel_bits(image_at(in, l), c, in->def.bit_size, is_float); });
                return;
            }
            case nir_intrinsic_bindless_image_store:
                for (uint32_t l = 0; l < lanes_; ++l) {
                    Texture::Texel *t = m[l] ? image_at(in, l) : nullptr;
                    if (!t) continue;
                    if (in->src[3].ssa->bit_size != 32) { fail("image store of less than 32 bits"); return; }
                    for (uint32_t c = 0; c < 4; ++c) (*t)[c] = static_cast<uint32_t>(usrc(in->src[3], l, c));
                    written_.insert(view(usrc(in->src[0], l)).texture);
                }
                return;
            case nir_intrinsic_load_vertex_id: per_component(in, m, [&](uint32_t l, uint32_t) { return l; }); return;
            case nir_intrinsic_load_vertex_id_zero_base: per_component(in, m, [&](uint32_t l, uint32_t) { return l; }); return;
            case nir_intrinsic_load_first_vertex: per_component(in, m, [](uint32_t, uint32_t) { return 0u; }); return;
            case nir_intrinsic_store_output: {
                std::vector<uint32_t> &o = outputs[nir_intrinsic_io_semantics(in).location];
                o.resize(4 * lanes_);
                for (uint32_t l = 0; l < lanes_; ++l)
                    if (m[l]) for (uint32_t c = 0; c < in->src[0].ssa->num_components; ++c)
                        if (nir_intrinsic_write_mask(in) >> c & 1) o[4 * l + nir_intrinsic_component(in) + c] = static_cast<uint32_t>(usrc(in->src[0], l, c));
                return;
            }
            case nir_intrinsic_load_workgroup_id: per_component(in, m, [&](uint32_t, uint32_t c) { return group_[c]; }); return;
            case nir_intrinsic_load_workgroup_size: per_component(in, m, [&](uint32_t, uint32_t c) { return workgroup_size[c]; }); return;
            case nir_intrinsic_load_num_workgroups: per_component(in, m, [&](uint32_t, uint32_t c) { return num_workgroups[c]; }); return;
            case nir_intrinsic_load_local_invocation_id: per_component(in, m, [&](uint32_t l, uint32_t c) { return local_id(l, c); }); return;
            case nir_intrinsic_load_base_workgroup_id: per_component(in, m, [&](uint32_t, uint32_t c) { return grid[c]; }); return;
            case nir_intrinsic_load_local_invocation_index:
                per_component(in, m, [&](uint32_t l, uint32_t) { return local_id(l, 0) + workgroup_size[0] * (local_id(l, 1) + workgroup_size[1] * local_id(l, 2)); });
                return;
            case nir_intrinsic_load_subgroup_invocation: per_component(in, m, [&](uint32_t l, uint32_t) { return l % sg; }); return;
            case nir_intrinsic_load_subgroup_id: per_component(in, m, [&](uint32_t l, uint32_t) { return l / sg; }); return;
            case nir_intrinsic_load_subgroup_size: per_component(in, m, [&](uint32_t, uint32_t) { return sg; }); return;
            case nir_intrinsic_load_num_subgroups: per_component(in, m, [&](uint32_t, uint32_t) { return (lanes_ + sg - 1) / sg; }); return;
            case nir_intrinsic_reduce:
                fold(nir_intrinsic_cluster_size(in), [](uint32_t, uint32_t) { return true; });
                return;
            case nir_intrinsic_inclusive_scan: fold(0, [](uint32_t l, uint32_t k) { return k <= l; }); return;
            case nir_intrinsic_exclusive_scan: fold(0, [](uint32_t l, uint32_t k) { return k < l; }); return;
            case nir_intrinsic_shuffle:
            case nir_intrinsic_read_invocation: pick([&](uint32_t l) { return int64_t(usrc(in->src[1], l)); }); return;
            case nir_intrinsic_read_first_invocation: pick([&](uint32_t l) { return int64_t(first(l) % sg); }); return;
            case nir_intrinsic_shuffle_xor: pick([&](uint32_t l) { return int64_t((l % sg) ^ usrc(in->src[1], l)); }); return;
            case nir_intrinsic_shuffle_up: pick([&](uint32_t l) { return int64_t(l % sg) - int64_t(usrc(in->src[1], l)); }); return;
            case nir_intrinsic_shuffle_down: pick([&](uint32_t l) { return int64_t(l % sg) + int64_t(usrc(in->src[1], l)); }); return;
            case nir_intrinsic_quad_broadcast: pick([&](uint32_t l) { return int64_t(l % sg / 4 * 4 + usrc(in->src[1], l)); }); return;
            case nir_intrinsic_quad_swap_horizontal: pick([&](uint32_t l) { return int64_t((l % sg) ^ 1); }); return;
            case nir_intrinsic_quad_swap_vertical: pick([&](uint32_t l) { return int64_t((l % sg) ^ 2); }); return;
            case nir_intrinsic_quad_swap_diagonal: pick([&](uint32_t l) { return int64_t((l % sg) ^ 3); }); return;
            case nir_intrinsic_elect: per_component(in, m, [&](uint32_t l, uint32_t) { return first(l) == l; }); return;
            case nir_intrinsic_vote_any:
            case nir_intrinsic_vote_all: {
                const bool all = in->intrinsic == nir_intrinsic_vote_all;
                per_component(in, m, [&](uint32_t l, uint32_t) {
                    for (uint32_t k = l / sg * sg; k < std::min(l / sg * sg + sg, lanes_); ++k)
                        if (m[k] && (usrc(in->src[0], k) != 0) != all) return !all;
                    return all;
                });
                return;
            }
            case nir_intrinsic_ballot:
                per_component(in, m, [&](uint32_t l, uint32_t c) {
                    uint64_t r = 0;
                    for (uint32_t b = 0; b < in->def.bit_size; ++b) {
                        const uint32_t k = l / sg * sg + c * in->def.bit_size + b;
                        if (k < lanes_ && k / sg == l / sg && m[k] && usrc(in->src[0], k)) r |= 1ull << b;
                    }
                    return r;
                });
                return;
            default: fail(std::string("intrinsic ") + nir_intrinsic_infos[in->intrinsic].name); return;
        }
    }
};

} // namespace nm::air::test

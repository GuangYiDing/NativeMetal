// SPDX-License-Identifier: BSD-2-Clause-Patent
// What the constructors of a module (the functions in the section air.static_init) make of the function constants. Metal's front
// end computes there whether an argument exists ("[[function_constant(x)]]" becomes a global __metal_implicit_fc_pred_<n>) and the
// numbers that depend on a constant ("[[buffer(n + 1)]]").
//
// A value that a constructor takes from a function constant without a value is not known. That is no loss: Metal requires every
// constant whose value a function uses, unless the shader asks is_function_constant_defined() first.
#pragma once

#include "air_to_nir/air_module.hpp"
#include "air_to_nir/air_to_nir_cabi.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>

namespace nm::air {

class StaticInit {
public:
    using FuncConstants = std::unordered_map<uint32_t, NmAirFuncConstValue>; // By index

    StaticInit(const AirModule &mod, const FuncConstants &constants) : mod_(mod), constants_(constants) {
        for (const AirFuncConstMeta &m : mod.func_constants) constant_of_[m.global_val_id] = m.index;
        for (const AirFunction &fn : mod.functions) {
            const bool constructor = fn.section == "air.static_init" || fn.name.rfind("_GLOBAL__sub_I_", 0) == 0;
            if (constructor && !fn.is_declaration && !fn.blocks.empty() && !run(fn)) forget_stores(fn);
        }
    }

    // The integer that a global holds. False if it is not known, or if there is no such global (UINT32_MAX).
    bool value(uint32_t global, uint64_t &out) const {
        const AirGlobalVar *g = mod_.lookup_global(global);
        if (!g || bits(g->value_type_id) == 0u || !is(g->value_type_id, TypeKind::Integer)) return false;
        const Number n = load(*g);
        if (n.known) out = n.bits;
        return n.known;
    }
    bool value(uint32_t global, uint32_t &out) const {
        uint64_t v = 0u;
        if (!value(global, v)) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

private:
    struct Number {
        bool known = false;
        uint64_t bits = 0u;
    };
    static Number number(uint64_t v, uint32_t width) { return {true, width < 64u ? v & ((uint64_t(1) << width) - 1u) : v}; }

    bool is(uint32_t type, TypeKind kind) const { return type < mod_.types.size() && mod_.types[type].kind == kind; }
    // The width of a scalar, 0 for everything else.
    uint32_t bits(uint32_t type) const {
        if (type >= mod_.types.size()) return 0u;
        const AirType &t = mod_.types[type];
        switch (t.kind) {
            case TypeKind::Integer: return t.bit_width <= 64u ? t.bit_width : 0u;
            case TypeKind::Half:
            case TypeKind::BFloat16: return 16u;
            case TypeKind::Float: return 32u;
            case TypeKind::Double: return 64u;
            default: return 0u;
        }
    }
    static int64_t sign_extend(uint64_t v, uint32_t width) {
        return width >= 64u ? static_cast<int64_t>(v) : static_cast<int64_t>(v << (64u - width)) >> (64u - width);
    }
    static float to_float(uint64_t v) {
        const uint32_t u = static_cast<uint32_t>(v);
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    static Number from_float(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        return {true, u};
    }

    Number constant(const AirFunction *fn, uint32_t id) const {
        const AirConstant *c = mod_.lookup_constant(fn, id);
        const uint32_t width = c ? bits(c->type_id) : 0u;
        if (width == 0u) return {};
        if (c->kind == ValueKind::ConstNull) return {true, 0u};
        return c->kind == ValueKind::ConstInt || c->kind == ValueKind::ConstFloat ? number(c->int_val, width) : Number{};
    }
    Number load(const AirGlobalVar &g) const {
        if (const auto it = stored_.find(g.value_id); it != stored_.end()) return it->second;
        if (const auto it = constant_of_.find(g.value_id); it != constant_of_.end()) {
            const auto v = constants_.find(it->second);
            const uint32_t width = bits(g.value_type_id), size = (width + 7u) / 8u;
            if (v == constants_.end() || width == 0u || v->second.size < size) return {};
            uint64_t raw = 0u;
            std::memcpy(&raw, v->second.data, size);
            return width == 1u ? Number{true, raw != 0u} : number(raw, width);
        }
        return g.init_val_id != 0u ? constant(nullptr, g.init_val_id - 1u) : Number{};
    }
    // The global that a pointer is, seen through casts.
    const AirGlobalVar *global(const AirFunction &fn, uint32_t id) const {
        for (int depth = 0; depth < 4; ++depth) {
            if (const AirGlobalVar *g = mod_.lookup_global(id)) return g;
            const AirConstant *c = mod_.lookup_constant(&fn, id);
            if (!c || c->kind != ValueKind::ConstExprCast || c->elems.empty()) return nullptr;
            id = c->elems[0];
        }
        return nullptr;
    }

    // The opcodes are LLVM's numbers in bitcode.
    Number binary(uint32_t op, uint32_t type, Number a, Number b) const {
        const uint32_t w = bits(type);
        if (w == 0u) return {};
        if (is(type, TypeKind::Integer)) {
            // One side can be enough
            if (op == 10u && ((a.known && a.bits == 0u) || (b.known && b.bits == 0u))) return {true, 0u};
            const uint64_t ones = number(~uint64_t(0), w).bits;
            if (op == 11u && ((a.known && a.bits == ones) || (b.known && b.bits == ones))) return {true, ones};
        }
        if (!a.known || !b.known) return {};
        if (is(type, TypeKind::Float)) {
            const float x = to_float(a.bits), y = to_float(b.bits);
            switch (op) {
                case 0: return from_float(x + y);
                case 1: return from_float(x - y);
                case 2: return from_float(x * y);
                case 4: return from_float(x / y);
                default: return {};
            }
        }
        if (!is(type, TypeKind::Integer)) return {};
        const int64_t x = sign_extend(a.bits, w), y = sign_extend(b.bits, w);
        switch (op) {
            case 0: return number(a.bits + b.bits, w);
            case 1: return number(a.bits - b.bits, w);
            case 2: return number(a.bits * b.bits, w);
            case 3: return b.bits ? number(a.bits / b.bits, w) : Number{};
            case 4: return y == 0 ? Number{} : number(y == -1 ? 0u - a.bits : static_cast<uint64_t>(x / y), w);
            case 5: return b.bits ? number(a.bits % b.bits, w) : Number{};
            case 6: return y == 0 ? Number{} : number(y == -1 ? 0u : static_cast<uint64_t>(x % y), w);
            case 7: return b.bits < w ? number(a.bits << b.bits, w) : Number{};
            case 8: return b.bits < w ? number(a.bits >> b.bits, w) : Number{};
            case 9: return b.bits < w ? number(static_cast<uint64_t>(x >> b.bits), w) : Number{};
            case 10: return number(a.bits & b.bits, w);
            case 11: return number(a.bits | b.bits, w);
            case 12: return number(a.bits ^ b.bits, w);
            default: return {};
        }
    }
    Number cast(uint32_t op, uint32_t from, uint32_t to, Number a) const {
        const uint32_t wf = bits(from), wt = bits(to);
        if (!a.known || wf == 0u || wt == 0u) return {};
        const bool to_f = is(to, TypeKind::Float), from_f = is(from, TypeKind::Float);
        switch (op) {
            case 0: // trunc
            case 1: return number(a.bits, wt); // zext
            case 2: return number(static_cast<uint64_t>(sign_extend(a.bits, wf)), wt);
            case 3: // fptoui
            case 4: { // fptosi
                const float f = from_f ? to_float(a.bits) : -1.0f;
                if (!(f >= 0.0f && f < 2147483648.0f)) return {};
                return number(static_cast<uint64_t>(f), wt);
            }
            case 5: return to_f ? from_float(static_cast<float>(a.bits)) : Number{};
            case 6: return to_f ? from_float(static_cast<float>(sign_extend(a.bits, wf))) : Number{};
            case 11: return wf == wt ? a : Number{}; // bitcast
            default: return {};
        }
    }
    Number compare(uint32_t predicate, uint32_t type, Number a, Number b) const {
        const uint32_t w = bits(type);
        if (!a.known || !b.known || w == 0u) return {};
        if (is(type, TypeKind::Float) && predicate <= 15u) { // Its bits say which outcomes count: equal, greater, less, unordered
            const float x = to_float(a.bits), y = to_float(b.bits);
            const uint32_t outcome = x == y ? 1u : x > y ? 2u : x < y ? 4u : 8u;
            return {true, (predicate & outcome) != 0u};
        }
        if (!is(type, TypeKind::Integer)) return {};
        const int64_t x = sign_extend(a.bits, w), y = sign_extend(b.bits, w);
        switch (predicate) {
            case 32: return {true, a.bits == b.bits};
            case 33: return {true, a.bits != b.bits};
            case 34: return {true, a.bits > b.bits};
            case 35: return {true, a.bits >= b.bits};
            case 36: return {true, a.bits < b.bits};
            case 37: return {true, a.bits <= b.bits};
            case 38: return {true, x > y};
            case 39: return {true, x >= y};
            case 40: return {true, x < y};
            case 41: return {true, x <= y};
            default: return {};
        }
    }

    // Follows the constructor from its first block to the return. False if it takes a branch whose condition is not known.
    bool run(const AirFunction &fn) {
        std::unordered_map<uint32_t, Number> values;
        std::unordered_map<uint32_t, uint32_t> types;
        auto get = [&](uint32_t id) {
            const auto it = values.find(id);
            return it != values.end() ? it->second : constant(&fn, id);
        };
        auto type_of = [&](uint32_t id) {
            if (const auto it = types.find(id); it != types.end()) return it->second;
            const AirConstant *c = mod_.lookup_constant(&fn, id);
            return c ? c->type_id : UINT32_MAX;
        };
        uint32_t block = 0u, before = UINT32_MAX;
        for (uint32_t steps = 0u; steps < 4096u && block < fn.blocks.size(); ++steps) {
            uint32_t next = UINT32_MAX;
            std::unordered_map<uint32_t, Number> phis; // All of a block read the values from before the block
            for (const AirInst &in : fn.blocks[block].insts) {
                const std::vector<uint32_t> &o = in.operands;
                if (in.kind != InstKind::Phi && !phis.empty()) {
                    for (const auto &p : phis) values[p.first] = p.second;
                    phis.clear();
                }
                Number r;
                switch (in.kind) {
                    case InstKind::BinOp:
                        if (o.size() >= 2u) r = binary(in.opcode, in.type_id, get(o[0]), get(o[1]));
                        break;
                    case InstKind::Cast:
                        if (!o.empty()) r = cast(in.opcode, type_of(o[0]), in.type_id, get(o[0]));
                        break;
                    case InstKind::Cmp:
                        if (o.size() >= 2u) {
                            const uint32_t t = type_of(o[0]);
                            r = compare(in.opcode, t != UINT32_MAX ? t : type_of(o[1]), get(o[0]), get(o[1]));
                        }
                        break;
                    case InstKind::Select:
                        if (o.size() >= 3u) {
                            const Number c = get(o[0]), yes = get(o[1]), no = get(o[2]);
                            if (c.known) r = c.bits & 1u ? yes : no;
                            else if (yes.known && no.known && yes.bits == no.bits) r = yes;
                        }
                        break;
                    case InstKind::Load:
                        if (!o.empty() && !in.is_volatile) {
                            const AirGlobalVar *g = global(fn, o[0]);
                            if (g && bits(g->value_type_id) == bits(in.type_id)) r = load(*g);
                        }
                        break;
                    case InstKind::Store:
                        if (o.size() >= 2u) {
                            const AirGlobalVar *g = global(fn, o[0]);
                            const uint32_t t = type_of(o[1]);
                            if (g) stored_[g->value_id] = t == UINT32_MAX || bits(t) == bits(g->value_type_id) ? get(o[1]) : Number{};
                        }
                        continue;
                    case InstKind::Call: {
                        const AirFunction *f = mod_.lookup_function(in.callee_val_id);
                        if (!f || o.empty()) break;
                        if (f->name.rfind("air.is_function_constant_defined", 0) == 0) {
                            const AirGlobalVar *g = global(fn, o[0]);
                            const auto it = g ? constant_of_.find(g->value_id) : constant_of_.end();
                            if (it != constant_of_.end()) r = {true, constants_.count(it->second) != 0u};
                        } else if (f->name.rfind("air.normalize_function_constant_predicate", 0) == 0) {
                            const Number a = get(o[0]);
                            if (a.known) r = {true, a.bits != 0u};
                        }
                        break;
                    }
                    case InstKind::Phi:
                        for (const AirPhiIncoming &p : in.phi)
                            if (p.bb_idx == before) r = get(p.val_id);
                        phis[in.value_id] = r;
                        types[in.value_id] = in.type_id;
                        continue;
                    case InstKind::Br:
                        if (in.br_is_cond) {
                            const Number c = get(in.br_cond_val);
                            if (!c.known) return false;
                            next = c.bits & 1u ? in.br_true_bb : in.br_false_bb;
                        } else {
                            next = in.br_true_bb;
                        }
                        break;
                    case InstKind::Ret: return true;
                    case InstKind::Switch: return false;
                    default: break;
                }
                values[in.value_id] = r;
                types[in.value_id] = in.type_id;
            }
            before = block;
            block = next;
        }
        return false;
    }
    void forget_stores(const AirFunction &fn) {
        for (const AirBasicBlock &b : fn.blocks)
            for (const AirInst &in : b.insts)
                if (in.kind == InstKind::Store && !in.operands.empty())
                    if (const AirGlobalVar *g = global(fn, in.operands[0])) stored_[g->value_id] = Number{};
    }

    const AirModule &mod_;
    const FuncConstants &constants_;
    std::unordered_map<uint32_t, uint32_t> constant_of_; // Global of a function constant -> its index
    std::unordered_map<uint32_t, Number> stored_;        // What the constructors have stored
};

} // namespace nm::air

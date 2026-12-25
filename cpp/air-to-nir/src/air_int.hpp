// SPDX-License-Identifier: BSD-2-Clause-Patent
// LLVM integers of any width in NIR. LLVM makes widths such as i2, i33 or i65 when it turns a loop into a closed formula; NIR only
// has 1, 8, 16, 32 and 64 bits. A value lives in the next larger NIR width, one of 65 to 128 bits in a vector of two 64-bit words
// (low word first), always with zeros above its own width: whatever may leave something there ends with wrap(), and an operation
// that looks at the sign starts with sign(). `w` is the width of the LLVM type; vectors work lane by lane up to 64 bits.
#pragma once

#include "air_to_nir_internal.hpp"

namespace nm::air::ints {

inline uint32_t container(uint32_t w) { return w == 1 ? 1u : w <= 8 ? 8u : w <= 16 ? 16u : w <= 32 ? 32u : 64u; }

inline uint64_t mask(uint32_t w) { return w >= 64 ? ~uint64_t(0) : (uint64_t(1) << w) - 1; }

inline nir_def *wrap(nir_builder *b, nir_def *v, uint32_t w) {
    if (w > 64) return w == 128 ? v : nir_vec2(b, nir_channel(b, v, 0), nir_iand_imm(b, nir_channel(b, v, 1), mask(w - 64)));
    return w >= v->bit_size ? v : nir_iand_imm(b, v, mask(w));
}

// The value sign-extended to its container.
inline nir_def *sign(nir_builder *b, nir_def *v, uint32_t w) {
    if (w > 64) return w == 128 ? v : nir_vec2(b, nir_channel(b, v, 0), sign(b, nir_channel(b, v, 1), w - 64));
    if (w >= v->bit_size) return v;
    const int up = static_cast<int>(v->bit_size - w);
    return nir_ishr_imm(b, nir_ishl_imm(b, v, up), up);
}

inline nir_def *resize_unsigned(nir_builder *b, nir_def *v, uint32_t bits) {
    if (v->bit_size == bits) return v;
    if (bits == 1) return nir_ine_imm(b, nir_iand_imm(b, v, 1), 0);
    return v->bit_size == 1 ? nir_b2iN(b, v, bits) : nir_u2uN(b, v, bits);
}

inline nir_def *trunc(nir_builder *b, nir_def *v, uint32_t from, uint32_t to) {
    if (from > 64 && to <= 64) v = nir_channel(b, v, 0);
    return to > 64 ? wrap(b, v, to) : wrap(b, resize_unsigned(b, v, container(to)), to);
}

inline nir_def *zext(nir_builder *b, nir_def *v, uint32_t from, uint32_t to) {
    if (from > 64) return v;
    return to > 64 ? nir_vec2(b, resize_unsigned(b, v, 64), nir_imm_int64(b, 0)) : resize_unsigned(b, v, container(to));
}

inline nir_def *sext(nir_builder *b, nir_def *v, uint32_t from, uint32_t to) {
    if (from > 64) return wrap(b, sign(b, v, from), to);
    const uint32_t bits = container(to);
    nir_def *s = v->bit_size == 1 ? nir_ineg(b, nir_b2iN(b, v, bits)) : nir_i2iN(b, sign(b, v, from), bits);
    return wrap(b, to > 64 ? nir_vec2(b, s, nir_ishr_imm(b, s, 63)) : s, to);
}

inline nir_def *shift_amount(nir_builder *b, nir_def *s) { return resize_unsigned(b, s, 32); }

// The numbers of LLVM bitcode, with a division and a remainder for each signedness and three kinds of shift.
enum class Op : uint32_t { Add, Sub, Mul, UDiv, SDiv, URem, SRem, Shl, LShr, AShr, And, Or, Xor };

inline nir_def *wide_binop(nir_builder *b, Op op, nir_def *x, nir_def *y, uint32_t w) {
    if (op == Op::AShr) x = sign(b, x, w);
    nir_def *xl = nir_channel(b, x, 0), *xh = nir_channel(b, x, 1), *yl = nir_channel(b, y, 0), *yh = nir_channel(b, y, 1);
    nir_def *lo = nullptr, *hi = nullptr;
    switch (op) {
        case Op::Add:
            lo = nir_iadd(b, xl, yl);
            hi = nir_iadd(b, nir_iadd(b, xh, yh), nir_b2i64(b, nir_ult(b, lo, xl)));
            break;
        case Op::Sub:
            lo = nir_isub(b, xl, yl);
            hi = nir_isub(b, nir_isub(b, xh, yh), nir_b2i64(b, nir_ult(b, xl, yl)));
            break;
        case Op::Mul:
            lo = nir_imul(b, xl, yl);
            hi = nir_iadd(b, nir_umul_high(b, xl, yl), nir_iadd(b, nir_imul(b, xl, yh), nir_imul(b, xh, yl)));
            break;
        case Op::And: case Op::Or: case Op::Xor: {
            const nir_op o = op == Op::And ? nir_op_iand : op == Op::Or ? nir_op_ior : nir_op_ixor;
            return nir_build_alu2(b, o, x, y);
        }
        case Op::Shl: case Op::LShr: case Op::AShr: {
            nir_def *n = nir_iand_imm(b, shift_amount(b, yl), 127), *far = nir_uge_imm(b, n, 64), *s = nir_iand_imm(b, n, 63);
            nir_def *rest = nir_isub_imm(b, 63, s); // The bits that cross: shifted by one and then by 63 - s, so that s = 0 is right
            if (op == Op::Shl) {
                nir_def *l = nir_ishl(b, xl, s), *h = nir_ior(b, nir_ishl(b, xh, s), nir_ushr(b, nir_ushr_imm(b, xl, 1), rest));
                lo = nir_bcsel(b, far, nir_imm_int64(b, 0), l);
                hi = nir_bcsel(b, far, l, h);
            } else {
                nir_def *h = op == Op::LShr ? nir_ushr(b, xh, s) : nir_ishr(b, xh, s);
                nir_def *l = nir_ior(b, nir_ushr(b, xl, s), nir_ishl(b, nir_ishl_imm(b, xh, 1), rest));
                lo = nir_bcsel(b, far, h, l);
                hi = nir_bcsel(b, far, op == Op::LShr ? nir_imm_int64(b, 0) : nir_ishr_imm(b, xh, 63), h);
            }
            break;
        }
        default: return nullptr; // Division of more than 64 bits
    }
    return wrap(b, nir_vec2(b, lo, hi), w);
}

// Null when it is not supported.
inline nir_def *binop(nir_builder *b, Op op, nir_def *x, nir_def *y, uint32_t w) {
    if (w > 64) return wide_binop(b, op, x, y, w);
    if (w == 1) {
        switch (op) {
            case Op::Add: case Op::Sub: case Op::Xor: return nir_ixor(b, x, y);
            case Op::Mul: case Op::And: return nir_iand(b, x, y);
            case Op::Or: return nir_ior(b, x, y);
            case Op::URem: case Op::SRem: return nir_iand(b, x, nir_inot(b, y)); // 0 for the only divisor there is
            default: return x; // A shift by one bit and a division by zero are undefined
        }
    }
    switch (op) {
        case Op::Add: return wrap(b, nir_iadd(b, x, y), w);
        case Op::Sub: return wrap(b, nir_isub(b, x, y), w);
        case Op::Mul: return wrap(b, nir_imul(b, x, y), w);
        case Op::UDiv: return nir_udiv(b, x, y);
        case Op::SDiv: return wrap(b, nir_idiv(b, sign(b, x, w), sign(b, y, w)), w);
        case Op::URem: return nir_umod(b, x, y);
        case Op::SRem: return wrap(b, nir_irem(b, sign(b, x, w), sign(b, y, w)), w);
        case Op::Shl: return wrap(b, nir_ishl(b, x, shift_amount(b, y)), w);
        case Op::LShr: return nir_ushr(b, x, shift_amount(b, y));
        case Op::AShr: return wrap(b, nir_ishr(b, sign(b, x, w), shift_amount(b, y)), w);
        case Op::And: return nir_iand(b, x, y);
        case Op::Or: return nir_ior(b, x, y);
        case Op::Xor: return nir_ixor(b, x, y);
    }
    return nullptr;
}

// LLVM's icmp predicates: 32 eq, 33 ne, 34 to 37 unsigned > >= < <=, 38 to 41 the same signed.
inline nir_def *compare(nir_builder *b, uint32_t predicate, nir_def *x, nir_def *y, uint32_t w) {
    if (predicate == 32 || predicate == 33) {
        nir_def *eq = w > 64 ? nir_ball_iequal(b, x, y) : predicate == 32 ? nir_ieq(b, x, y) : nir_ine(b, x, y);
        return w > 64 && predicate == 33 ? nir_inot(b, eq) : eq;
    }
    if (predicate < 32 || predicate > 41) return nullptr;
    const bool is_signed = predicate >= 38;
    const uint32_t kind = predicate - (is_signed ? 38 : 34);
    if (kind == 0 || kind == 3) std::swap(x, y); // x > y is y < x, x <= y is y >= x
    const bool strict = kind == 0 || kind == 2;
    if (w == 1) { // The one bit is 1 unsigned and -1 signed
        if (is_signed) std::swap(x, y);
        return strict ? nir_iand(b, nir_inot(b, x), y) : nir_ior(b, x, nir_inot(b, y));
    }
    if (is_signed) {
        x = sign(b, x, w);
        y = sign(b, y, w);
    }
    if (w > 64) {
        nir_def *xh = nir_channel(b, x, 1), *yh = nir_channel(b, y, 1);
        nir_def *less = nir_ior(b, is_signed ? nir_ilt(b, xh, yh) : nir_ult(b, xh, yh),
                                nir_iand(b, nir_ieq(b, xh, yh), nir_ult(b, nir_channel(b, x, 0), nir_channel(b, y, 0))));
        return strict ? less : nir_inot(b, less);
    }
    if (is_signed) return strict ? nir_ilt(b, x, y) : nir_ige(b, x, y);
    return strict ? nir_ult(b, x, y) : nir_uge(b, x, y);
}

// The same bits as `lanes` integers of `w` bits. Null above 64 bits in all, except between whole NIR widths.
inline nir_def *bitcast(nir_builder *b, nir_def *v, uint32_t from, uint32_t lanes, uint32_t w) {
    const uint32_t total = lanes * w;
    if (from > 64 && w > 64) return v;
    if (from == container(from) && w == container(w) && from != 1 && w != 1) return nir_bitcast_vector(b, v, w); // i128 is two words of 64
    if (total == 128 && from == 128 && w != 1 && w == container(w)) return nir_bitcast_vector(b, v, w);
    if (total == 128 && w == 128 && from != 1 && from == container(from)) return nir_bitcast_vector(b, v, 64);
    if (total > 64) return nullptr;
    const uint32_t bits = total > 32 ? 64 : 32;
    nir_def *all = nullptr;
    for (uint32_t i = 0; i < v->num_components; ++i) {
        nir_def *lane = nir_ishl_imm(b, resize_unsigned(b, nir_channel(b, v, i), bits), static_cast<int>(i * from));
        all = all ? nir_ior(b, all, lane) : lane;
    }
    nir_def *out[NIR_MAX_VEC_COMPONENTS];
    for (uint32_t i = 0; i < lanes; ++i) out[i] = trunc(b, nir_ushr_imm(b, all, static_cast<int>(i * w)), bits, w);
    return nir_vec(b, out, lanes);
}

inline nir_def *low_word(nir_builder *b, nir_def *v) { return v->bit_size == 64 ? nir_unpack_64_2x32_split_x(b, v) : resize_unsigned(b, v, 32); }

// Leading and trailing zeros (w for zero), set bits, and the bits in reverse order.
inline nir_def *clz(nir_builder *b, nir_def *v, uint32_t w) {
    nir_def *n = nir_isub_imm(b, 31, nir_ufind_msb(b, low_word(b, v)));
    if (v->bit_size == 64) {
        nir_def *hi = nir_unpack_64_2x32_split_y(b, v);
        n = nir_bcsel(b, nir_ieq_imm(b, hi, 0), nir_iadd_imm(b, n, 32), nir_isub_imm(b, 31, nir_ufind_msb(b, hi)));
    }
    return trunc(b, nir_iadd_imm(b, n, static_cast<int64_t>(w) - (v->bit_size == 64 ? 64 : 32)), 32, w);
}
inline nir_def *ctz(nir_builder *b, nir_def *v, uint32_t w) {
    nir_def *lo = low_word(b, v), *none = nir_imm_int(b, static_cast<int>(w));
    if (v->bit_size == 64) {
        nir_def *hi = nir_unpack_64_2x32_split_y(b, v);
        none = nir_bcsel(b, nir_ieq_imm(b, hi, 0), none, nir_iadd_imm(b, nir_find_lsb(b, hi), 32));
    }
    return trunc(b, nir_bcsel(b, nir_ieq_imm(b, lo, 0), none, nir_find_lsb(b, lo)), 32, w);
}
inline nir_def *popcount(nir_builder *b, nir_def *v, uint32_t w) {
    nir_def *n = nir_bit_count(b, low_word(b, v));
    if (v->bit_size == 64) n = nir_iadd(b, n, nir_bit_count(b, nir_unpack_64_2x32_split_y(b, v)));
    return trunc(b, n, 32, w);
}
inline nir_def *reverse(nir_builder *b, nir_def *v, uint32_t w) {
    nir_def *r = nir_bitfield_reverse(b, low_word(b, v));
    if (v->bit_size == 64) r = nir_pack_64_2x32_split(b, nir_bitfield_reverse(b, nir_unpack_64_2x32_split_y(b, v)), r);
    return resize_unsigned(b, nir_ushr_imm(b, r, static_cast<int>(r->bit_size - w)), v->bit_size);
}
inline nir_def *reverse_bytes(nir_builder *b, nir_def *v, uint32_t w) { // w: 16, 32, 48, 64
    auto swap32 = [&](nir_def *x) {
        nir_def *odd = nir_iand_imm(b, nir_ushr_imm(b, x, 8), 0x00ff00ff), *even = nir_ishl_imm(b, nir_iand_imm(b, x, 0x00ff00ff), 8);
        x = nir_ior(b, odd, even);
        return nir_ior(b, nir_ushr_imm(b, x, 16), nir_ishl_imm(b, x, 16));
    };
    nir_def *r = swap32(low_word(b, v));
    if (v->bit_size == 64) r = nir_pack_64_2x32_split(b, swap32(nir_unpack_64_2x32_split_y(b, v)), r);
    return resize_unsigned(b, nir_ushr_imm(b, r, static_cast<int>(r->bit_size - w)), v->bit_size);
}

// x:y shifted left by n mod w, the upper half (left), or shifted right, the lower half.
inline nir_def *funnel(nir_builder *b, bool left, nir_def *x, nir_def *y, nir_def *n, uint32_t w) {
    if (w == 1) return left ? x : y;
    n = resize_unsigned(b, (w & (w - 1)) == 0 ? nir_iand_imm(b, n, w - 1) : nir_umod_imm(b, n, w), 32);
    nir_def *back = nir_isub_imm(b, w, n);
    nir_def *r = wrap(b, nir_ior(b, nir_ishl(b, x, left ? n : back), nir_ushr(b, y, left ? back : n)), w);
    return nir_bcsel(b, nir_ieq_imm(b, n, 0), left ? x : y, r);
}

inline nir_def *min_max(nir_builder *b, bool max, bool is_signed, nir_def *x, nir_def *y, uint32_t w) {
    if (w == 1) return max == is_signed ? nir_iand(b, x, y) : nir_ior(b, x, y);
    if (!is_signed) return max ? nir_umax(b, x, y) : nir_umin(b, x, y);
    x = sign(b, x, w);
    y = sign(b, y, w);
    return wrap(b, max ? nir_imax(b, x, y) : nir_imin(b, x, y), w);
}

inline nir_def *add_sub_sat(nir_builder *b, bool sub, bool is_signed, nir_def *x, nir_def *y, uint32_t w) {
    if (w == 1) return sub ? nir_iand(b, x, nir_inot(b, y)) : nir_ior(b, x, y);
    if (!is_signed && sub) return nir_isub(b, nir_umax(b, x, y), y);
    if (w == x->bit_size) {
        if (!is_signed) { // x + min(y, what is left up to the largest value)
            return nir_iadd(b, x, nir_umin(b, y, nir_inot(b, x)));
        }
        nir_def *r = sub ? nir_isub(b, x, y) : nir_iadd(b, x, y), *high = nir_imm_intN_t(b, w - 1, 32);
        nir_def *over = nir_iand(b, nir_ixor(b, x, r), sub ? nir_ixor(b, x, y) : nir_ixor(b, y, r)); // Sign bit: the result has the wrong sign
        nir_def *end = nir_ixor(b, nir_ishr(b, x, high), nir_imm_intN_t(b, mask(w - 1), w));
        return nir_bcsel(b, nir_ilt_imm(b, over, 0), end, r);
    }
    if (!is_signed) return nir_umin_imm(b, nir_iadd(b, x, y), mask(w));
    x = sign(b, x, w);
    y = sign(b, y, w);
    const int64_t most = static_cast<int64_t>(mask(w - 1));
    nir_def *r = sub ? nir_isub(b, x, y) : nir_iadd(b, x, y);
    return wrap(b, nir_imax_imm(b, nir_imin_imm(b, r, most), -most - 1), w);
}

inline nir_def *shl_sat(nir_builder *b, bool is_signed, nir_def *x, nir_def *n, uint32_t w) {
    if (w == 1) return x;
    n = shift_amount(b, n);
    if (is_signed) x = sign(b, x, w);
    nir_def *r = wrap(b, nir_ishl(b, x, n), w);
    if (!is_signed) return nir_bcsel(b, nir_ieq(b, nir_ushr(b, r, n), x), r, nir_imm_intN_t(b, mask(w), x->bit_size));
    nir_def *end = nir_bcsel(b, nir_ilt_imm(b, x, 0), nir_imm_intN_t(b, uint64_t(1) << (w - 1), x->bit_size), nir_imm_intN_t(b, mask(w - 1), x->bit_size));
    return nir_bcsel(b, nir_ieq(b, nir_ishr(b, sign(b, r, w), n), x), r, end);
}

// llvm.{s,u}{add,sub,mul}.with.overflow: the wrapped result, and whether it wrapped.
inline nir_def *with_overflow(nir_builder *b, Op op, bool is_signed, nir_def *x, nir_def *y, uint32_t w, nir_def **over) {
    nir_def *r = binop(b, op, x, y, w);
    if (op != Op::Mul) {
        if (!is_signed) *over = op == Op::Add ? compare(b, 36, r, x, w) : compare(b, 36, x, y, w);
        else if (w == 1) *over = op == Op::Add ? nir_iand(b, x, y) : nir_iand(b, nir_inot(b, x), y);
        else {
            nir_def *wrong = nir_iand(b, nir_ixor(b, x, r), op == Op::Sub ? nir_ixor(b, x, y) : nir_ixor(b, y, r));
            *over = nir_ilt_imm(b, sign(b, wrong, w), 0);
        }
        return r;
    }
    if (w == 1) {
        *over = is_signed ? nir_iand(b, x, y) : nir_imm_zero(b, x->num_components, 1);
        return r;
    }
    if (w <= 32) { // The whole product
        const uint32_t bits = w <= 16 ? 32 : 64;
        nir_def *p = nir_imul(b, is_signed ? nir_i2iN(b, sign(b, x, w), bits) : nir_u2uN(b, x, bits),
                                 is_signed ? nir_i2iN(b, sign(b, y, w), bits) : nir_u2uN(b, y, bits));
        *over = is_signed ? nir_ine(b, p, sign(b, p, w)) : nir_ine_imm(b, nir_ushr_imm(b, p, static_cast<int>(w)), 0);
        return r;
    }
    if (is_signed) {
        x = sign(b, x, w);
        y = sign(b, y, w);
        nir_def *lo = nir_imul(b, x, y), *s = sign(b, lo, w);
        *over = nir_ior(b, nir_ine(b, lo, s), nir_ine(b, nir_imul_high(b, x, y), nir_ishr_imm(b, s, 63)));
    } else {
        nir_def *lo = nir_imul(b, x, y);
        *over = nir_ior(b, nir_ine(b, lo, wrap(b, lo, w)), nir_ine_imm(b, nir_umul_high(b, x, y), 0));
    }
    return r;
}

// ---- Metal's integer functions, of 8, 16, 32 and 64 bits

inline nir_def *resize(nir_builder *b, bool is_signed, nir_def *v, uint32_t bits) {
    return v->bit_size == bits ? v : is_signed ? nir_i2iN(b, v, bits) : nir_u2uN(b, v, bits);
}

inline nir_def *mul_high(nir_builder *b, bool is_signed, nir_def *x, nir_def *y) {
    const uint32_t w = x->bit_size;
    if (w >= 32) return is_signed ? nir_imul_high(b, x, y) : nir_umul_high(b, x, y);
    return nir_u2uN(b, nir_ushr_imm(b, nir_imul(b, resize(b, is_signed, x, 32), resize(b, is_signed, y, 32)), w), w);
}

// (x + y) >> 1, or (x + y + 1) >> 1, without losing the carry.
inline nir_def *half_add(nir_builder *b, bool is_signed, bool up, nir_def *x, nir_def *y) {
    const uint32_t w = x->bit_size;
    if (w < 32) {
        nir_def *sum = nir_iadd(b, resize(b, is_signed, x, 32), resize(b, is_signed, y, 32));
        return nir_u2uN(b, nir_ushr_imm(b, up ? nir_iadd_imm(b, sum, 1) : sum, 1), w);
    }
    nir_def *differ = nir_ixor(b, x, y), *half = is_signed ? nir_ishr_imm(b, differ, 1) : nir_ushr_imm(b, differ, 1);
    return up ? nir_isub(b, nir_ior(b, x, y), half) : nir_iadd(b, nir_iand(b, x, y), half);
}

inline nir_def *mad_sat(nir_builder *b, bool is_signed, nir_def *x, nir_def *y, nir_def *z) {
    const uint32_t w = x->bit_size;
    const int64_t most = static_cast<int64_t>(mask(w - 1));
    if (w < 64) {
        const uint32_t bits = w == 32 ? 64 : 32;
        nir_def *r = nir_iadd(b, nir_imul(b, resize(b, is_signed, x, bits), resize(b, is_signed, y, bits)), resize(b, is_signed, z, bits));
        return nir_u2uN(b, is_signed ? nir_imax_imm(b, nir_imin_imm(b, r, most), -most - 1) : nir_umin_imm(b, r, mask(w)), w);
    }
    nir_def *lo = nir_iadd(b, nir_imul(b, x, y), z), *hi = nir_iadd(b, mul_high(b, is_signed, x, y), nir_b2i64(b, nir_ult(b, lo, z)));
    if (!is_signed) return nir_bcsel(b, nir_ieq_imm(b, hi, 0), lo, nir_imm_int64(b, -1));
    hi = nir_iadd(b, hi, nir_ishr_imm(b, z, 63));
    return nir_bcsel(b, nir_ieq(b, hi, nir_ishr_imm(b, lo, 63)), lo, nir_ixor(b, nir_ishr_imm(b, hi, 63), nir_imm_int64(b, most)));
}

// `count` bits from bit `offset` on; both are 32-bit values, offset + count is at most the width.
inline nir_def *extract_bits(nir_builder *b, bool is_signed, nir_def *v, nir_def *offset, nir_def *count) {
    const uint32_t w = v->bit_size, bits = w == 64 ? 64 : 32;
    nir_def *x = nir_ishl(b, resize(b, is_signed, v, bits), nir_isub_imm(b, bits, nir_iadd(b, offset, count))), *n = nir_isub_imm(b, bits, count);
    x = nir_bcsel(b, nir_ieq_imm(b, count, 0), nir_imm_intN_t(b, 0, bits), is_signed ? nir_ishr(b, x, n) : nir_ushr(b, x, n));
    return resize(b, is_signed, x, w);
}

inline nir_def *insert_bits(nir_builder *b, nir_def *base, nir_def *v, nir_def *offset, nir_def *count) {
    const uint32_t w = base->bit_size;
    if (w < 64) return resize(b, false, nir_bitfield_insert(b, resize(b, false, base, 32), resize(b, false, v, 32), offset, count), w);
    nir_def *m = nir_ishl(b, nir_ushr(b, nir_imm_int64(b, -1), nir_isub_imm(b, 64, count)), offset);
    nir_def *r = nir_ior(b, nir_iand(b, nir_ishl(b, v, offset), m), nir_iand(b, base, nir_inot(b, m)));
    return nir_bcsel(b, nir_ieq_imm(b, count, 0), base, r);
}

// air.<function>.<s|u>.<type>(a[0], ...), or null if it is none of these.
inline nir_def *metal_function(nir_builder *b, const std::string &name, nir_def *const a[4]) {
    if (name.compare(0, 4, "air.") != 0) return nullptr;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || (name.compare(dot, 3, ".s.") != 0 && name.compare(dot, 3, ".u.") != 0)) return nullptr;
    const std::string f = name.substr(4, dot - 4);
    const bool is_signed = name[dot + 1] == 's';
    uint32_t n = 0;
    while (n < 4 && a[n]) ++n;
    if (n < 2 || a[0]->bit_size < 8) return nullptr;
    const uint32_t w = a[0]->bit_size;
    if (f == "add_sat" || f == "sub_sat") return add_sub_sat(b, f == "sub_sat", is_signed, a[0], a[1], w);
    if (f == "hadd" || f == "rhadd") return half_add(b, is_signed, f == "rhadd", a[0], a[1]);
    if (f == "mul_hi") return mul_high(b, is_signed, a[0], a[1]);
    if (n < 3) return nullptr;
    if (f == "mad_hi") return nir_iadd(b, mul_high(b, is_signed, a[0], a[1]), a[2]);
    if (f == "mad_sat") return mad_sat(b, is_signed, a[0], a[1], a[2]);
    if (f == "min3" || f == "max3") return min_max(b, f == "max3", is_signed, min_max(b, f == "max3", is_signed, a[0], a[1], w), a[2], w);
    if (f == "median3") {
        nir_def *low = min_max(b, false, is_signed, a[0], a[1], w), *high = min_max(b, true, is_signed, a[0], a[1], w);
        return min_max(b, true, is_signed, low, min_max(b, false, is_signed, high, a[2], w), w);
    }
    if (f == "extract_bits") return extract_bits(b, is_signed, a[0], shift_amount(b, a[1]), shift_amount(b, a[2]));
    if (f == "insert_bits" && n == 4) return insert_bits(b, a[0], a[1], shift_amount(b, a[2]), shift_amount(b, a[3]));
    return nullptr;
}

} // namespace nm::air::ints

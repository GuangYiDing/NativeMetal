// SPDX-License-Identifier: BSD-2-Clause-Patent
// bfloat in NIR. The hardware has no such type: a value is kept as its 16 bits, which are the upper half of a float. Arithmetic widens
// it, works in float and rounds back; a float has more than twice the digits, so that the two roundings of + - * / equal one.
#pragma once

#include "air_to_nir_internal.hpp"

namespace nm::air::bfloat {

inline nir_def *to_float(nir_builder *b, nir_def *v) { return nir_ishl_imm(b, nir_u2u32(b, v), 16); }

// To the nearest, ties to even. Only integer operations: a subnormal stays one, and fast math cannot remove the test for NaN.
inline nir_def *from_float(nir_builder *b, nir_def *f) {
    nir_def *odd = nir_ubitfield_extract_imm(b, f, 16, 1), *high = nir_ushr_imm(b, f, 16);
    nir_def *rounded = nir_ushr_imm(b, nir_iadd(b, f, nir_iadd_imm(b, odd, 0x7fff)), 16);
    nir_def *is_nan = nir_ugt_imm(b, nir_iand_imm(b, f, 0x7fffffff), 0x7f800000);
    return nir_u2u16(b, nir_bcsel(b, is_nan, nir_ior_imm(b, high, 0x40), rounded));
}

// An integer of more than 16 bits may be rounded to exactly the middle of two bfloats: then the float next to it, on the side where the
// integer is, decides. x is sign-extended to its container.
inline nir_def *from_int(nir_builder *b, nir_def *x, bool is_signed) {
    if (x->bit_size == 1) x = is_signed ? nir_ineg(b, nir_b2i32(b, x)) : nir_b2i32(b, x);
    nir_def *f = is_signed ? nir_i2f32(b, x) : nir_u2f32(b, x);
    if (x->bit_size < 32) return from_float(b, f);
    nir_def *back = is_signed ? nir_f2iN(b, f, x->bit_size) : nir_f2uN(b, f, x->bit_size);
    nir_def *farther = is_signed ? nir_ixor(b, nir_ilt(b, back, x), nir_ilt_imm(b, x, 0)) : nir_ult(b, back, x); // From zero
    nir_def *middle = nir_iand(b, nir_ieq_imm(b, nir_iand_imm(b, f, 0xffff), 0x8000), nir_ine(b, back, x));
    return from_float(b, nir_bcsel(b, middle, nir_iadd(b, f, nir_bcsel(b, farther, nir_imm_int(b, 1), nir_imm_int(b, -1))), f));
}

} // namespace nm::air::bfloat

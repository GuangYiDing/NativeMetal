// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's precise math functions for a GPU whose rcp, rsq, sqrt, exp2 and log2 miss the nearest value by one or two units in the last
// place (ulp), whose sin and cos are only good on a small range, and whose mad rounds twice. The limits are those of the Metal Shading
// Language specification, "Relative error as ULP". 32-bit denormals count as zero, as on the hardware. All functions work lane by lane.
//
// The polynomials of log, asin, atan, sinh, tanh, asinh, acosh, atanh, exp, sin and cos are those of the single precision functions
// of the Cephes library (S. L. Moshier, https://www.netlib.org/cephes).
#pragma once

#include "air_to_nir_internal.hpp"

#include <cmath>
#include <initializer_list>
#include <limits>

namespace nm::air {

// While it lives the builder's instructions keep NaN, infinity, signed zero and the order of operations.
class StrictMath {
public:
    explicit StrictMath(nir_builder *b) : b_(b), saved_(b->fp_math_ctrl) { b->fp_math_ctrl = nir_fp_no_fast_math; }
    ~StrictMath() { b_->fp_math_ctrl = saved_; }
    StrictMath(const StrictMath &) = delete;
    StrictMath &operator=(const StrictMath &) = delete;

    // ---- Correctly rounded or exact, 16 and 32 bits

    nir_def *fma(nir_def *x, nir_def *y, nir_def *z) {
        if (x->bit_size == 16) { // The product is exact in 32 bits, the sum is rounded to odd and then once more
            return nir_f2f16_rtne(b_, odd_sum(mul(wide(x), wide(y)), wide(z)));
        }
        nir_def *ex = exponent(x), *ey = exponent(y), *ez = exponent(z);
        nir_def *e = add_i(ex, ey, -127); // The exponent of the product
        // x and y in [1, 2) and z in proportion to them: below 2^-60 only its sign matters, from 2^40 on it is the result
        nir_def *over = nir_isub(b_, ez, e), *d = clamp_i(over, -60, 40);
        nir_def *a = with_exponent(x, i(127)), *b = with_exponent(y, i(127)), *c = with_exponent(z, nir_iadd_imm(b_, d, 127));
        c = sel(nir_ieq_imm(b_, ez, 0), f(0), c);
        const Pair p = two_prod(a, b), t = two_sum(c, p.lo), v = two_sum(p.hi, t.hi);
        nir_def *r = add(v.hi, odd_sum(t.lo, v.lo));
        r = sel(nir_feq(b_, r, f(0)), f(0), scale_exponent(r, nir_iadd_imm(b_, e, -127)));
        nir_def *special = nir_ior(b_, nir_ior(b_, zero_or_special(ex), zero_or_special(ey)), nir_ieq_imm(b_, ez, 255));
        return sel(special, add(mul(x, y), z), sel(nir_ige_imm(b_, over, 40), z, r));
    }

    nir_def *div(nir_def *x, nir_def *y) {
        if (x->bit_size == 16) return nir_f2f16_rtne(b_, div(wide(x), wide(y)));
        nir_def *ex = exponent(x), *ey = exponent(y);
        nir_def *a = mantissa(x), *b = mantissa(y);
        nir_def *less = nir_ult(b_, a, b);
        a = nir_ishl(b_, a, nir_b2i32(b_, less)); // The quotient of the mantissas is in [1, 2)
        nir_def *rb = nir_frcp(b_, nir_u2f32(b_, b));
        nir_def *q = nir_umin(b_, nir_f2u32(b_, mul(mul(nir_u2f32(b_, a), rb), f(0x1p23))), i(0xffffff));
        // What is left of a * 2^23, modulo 2^32: it is small
        nir_def *r = nir_isub(b_, nir_ishl_imm(b_, a, 23), nir_umul24(b_, q, b));
        nir_def *k = nir_f2i32(b_, nir_fround_even(b_, mul(nir_i2f32(b_, r), rb)));
        q = nir_iadd(b_, q, k);
        r = nir_ishl_imm(b_, nir_isub(b_, r, nir_imul(b_, k, b)), 1);
        q = nir_iadd(b_, q, nir_isub(b_, nir_b2i32(b_, nir_ilt(b_, b, r)), nir_b2i32(b_, nir_ilt(b_, r, nir_ineg(b_, b))))); // A tie cannot happen
        nir_def *e = nir_isub(b_, add_i(ex, nir_ineg(b_, ey), 127), nir_b2i32(b_, less));
        nir_def *v = nir_ior(b_, assemble(e, q), sign_bit(nir_ixor(b_, x, y)));
        nir_def *y_special = zero_or_special(ey), *y_near = sel(y_special, y, with_exponent(y, i(127))); // 1 / y may not become 0 here
        return sel(nir_ior(b_, zero_or_special(ex), y_special), mul(x, nir_frcp(b_, y_near)), v);
    }

    nir_def *sqrt(nir_def *x) {
        if (x->bit_size == 16) return nir_f2f16_rtne(b_, sqrt(wide(x)));
        nir_def *e = nir_iadd_imm(b_, nir_ushr_imm(b_, x, 23), -127), *h = nir_ishr_imm(b_, e, 1);
        nir_def *m = nir_isub(b_, x, nir_ishl_imm(b_, h, 24)); // In [1, 4)
        nir_def *n = nir_ishl(b_, mantissa(x), nir_iadd_imm(b_, nir_iand_imm(b_, e, 1), 23)); // m * 2^46, modulo 2^32
        nir_def *s = nir_iadd_imm(b_, nir_fsqrt(b_, m), 0x800000 - 0x3f800000);
        nir_def *r = nir_isub(b_, n, nir_umul24(b_, s, s));
        for (int step = 0; step < 2; ++step) { // Right when (s - 1/2)^2 < n < (s + 1/2)^2
            nir_def *up = nir_ilt(b_, s, r), *down = nir_ige(b_, nir_ineg(b_, s), r);
            nir_def *t = nir_iadd(b_, s, nir_isub(b_, nir_b2i32(b_, up), nir_b2i32(b_, down)));
            if (step == 0) r = nir_iadd(b_, r, nir_imul(b_, nir_isub(b_, s, t), nir_iadd(b_, s, t))); // n - t^2
            s = t;
        }
        nir_def *v = assemble(nir_iadd_imm(b_, h, 127), s);
        return sel(nir_ior(b_, zero_or_special(exponent(x)), nir_ilt_imm(b_, x, 0)), nir_fsqrt(b_, x), v);
    }

    nir_def *fmod(nir_def *x, nir_def *y) {
        if (x->bit_size == 16) return nir_f2f16_rtne(b_, fmod(wide(x), wide(y)));
        nir_def *ex = exponent(x), *ey = exponent(y), *n = mantissa(y);
        nir_variable *rest = local(x), *steps = local(x);
        set(rest, mantissa(x));
        set(steps, nir_isub(b_, ex, ey));
        nir_loop *loop = nir_push_loop(b_);
        {
            nir_def *k = nir_load_var(b_, steps), *more = nir_ige_imm(b_, k, 1), *r = nir_load_var(b_, rest);
            nir_break_if(b_, nir_inot(b_, any(more)));
            set(rest, sel(more, nir_ishl_imm(b_, less_modulus(r, n), 1), r));
            set(steps, nir_iadd_imm(b_, k, -1));
        }
        nir_pop_loop(b_, loop);
        nir_def *r = nir_u2f32(b_, less_modulus(nir_load_var(b_, rest), n)); // Times 2^(ey - 150)
        r = nir_ior(b_, sel(nir_ieq_imm(b_, r, 0), f(0), scale_exponent(r, nir_iadd_imm(b_, ey, -150))), sign_bit(x));
        r = sel(nir_ilt(b_, abs_bits(x), abs_bits(y)), x, r);
        nir_def *bad = nir_ior(b_, nir_ior(b_, nir_ieq_imm(b_, ex, 255), nir_ieq_imm(b_, ey, 0)), is_nan(y));
        return sel(bad, nan(), r);
    }

    nir_def *round(nir_def *x) { // Halfway cases away from zero
        const bool half = x->bit_size == 16;
        nir_def *almost_half = nir_imm_intN_t(b_, half ? 0x37ff : 0x3effffff, x->bit_size); // The largest value below 0.5
        nir_def *sign = nir_iand_imm(b_, x, half ? 0x8000u : 0x80000000u);
        return nir_ftrunc(b_, add(x, nir_ior(b_, almost_half, sign)));
    }

    nir_def *fract(nir_def *x) { // Below 1, also for a tiny negative x
        nir_def *r = sub(x, nir_ffloor(b_, x)), *one = nir_imm_floatN_t(b_, 1.0, x->bit_size);
        return sel(nir_fge(b_, r, one), nir_imm_intN_t(b_, x->bit_size == 16 ? 0x3bff : 0x3f7fffff, x->bit_size), r);
    }

    nir_def *ldexp(nir_def *x, nir_def *n) {
        if (x->bit_size == 16) return nir_f2f16_rtne(b_, ldexp(wide(x), n));
        n = clamp_i(n->bit_size == 32 ? n : nir_i2i32(b_, n), -300, 300);
        return sel(zero_or_special(exponent(x)), x, scale_exponent(x, n));
    }

    // x = result * 2^e, result in [0.5, 1).
    nir_def *frexp(nir_def *x, nir_def **e) {
        if (x->bit_size == 16) return nir_f2f16(b_, frexp(wide(x), e));
        nir_def *bits = normalized(x, e);
        nir_def *none = nir_ior(b_, nir_ieq_imm(b_, abs_bits(x), 0), nir_ieq_imm(b_, exponent(x), 255));
        *e = sel(none, i(0), nir_iadd_imm(b_, *e, 1));
        return sel(none, x, nir_ior(b_, nir_ior_imm(b_, bits, 0x3f000000), sign_bit(x)));
    }

    nir_def *ilogb(nir_def *x) { // 0 and NaN give INT_MIN, infinity INT_MAX, like the C library of macOS
        if (x->bit_size == 16) return ilogb(wide(x));
        nir_def *e = nullptr;
        normalized(x, &e);
        nir_def *a = abs_bits(x);
        e = sel(nir_ieq_imm(b_, a, 0), i(std::numeric_limits<int>::min()), e);
        e = sel(nir_ieq_imm(b_, a, 0x7f800000), i(std::numeric_limits<int>::max()), e);
        return sel(is_nan(x), i(std::numeric_limits<int>::min()), e);
    }

    nir_def *nextafter(nir_def *x, nir_def *y) { // On the bits, so that denormal numbers count
        const uint32_t w = x->bit_size;
        nir_def *zero = nir_imm_intN_t(b_, 0, w), *top = nir_imm_intN_t(b_, int64_t(1) << (w - 1), w);
        const auto ordered = [&](nir_def *v) { return sel(nir_ilt(b_, v, zero), nir_isub(b_, top, v), v); }; // Integers in the order of the numbers
        nir_def *ox = ordered(x), *oy = ordered(y);
        nir_def *away = nir_ieq(b_, nir_ilt(b_, ox, oy), nir_ige(b_, x, zero));
        nir_def *r = nir_iadd(b_, x, sel(away, nir_imm_intN_t(b_, 1, w), nir_imm_intN_t(b_, -1, w)));
        r = sel(nir_ieq(b_, ox, zero), nir_ior_imm(b_, nir_iand(b_, y, top), 1), r);
        r = sel(nir_ieq(b_, ox, oy), y, r);
        return sel(nir_ior(b_, nir_fneu(b_, x, x), nir_fneu(b_, y, y)), add(x, y), r);
    }

    // ---- Exponential functions, of 32-bit values from here on

    nir_def *exp(nir_def *x) { return exp_scaled(x, 0); }

    nir_def *exp10(nir_def *x) {
        nir_def *c = nir_fclamp(b_, x, f(-50), f(45));
        nir_def *n = nir_fround_even(b_, mul(c, f(3.32192809488736)));
        nir_def *r = sub(sub(c, mul(n, f(0x1.344p-2))), mul(n, f(4.60503898119521e-6))); // log10(2) in two parts
        return sel(is_nan(x), x, scale(exp_small(mul(r, f(2.30258509299405))), nir_f2i32(b_, n)));
    }

    nir_def *cosh(nir_def *x) {
        nir_def *h = exp_scaled(abs(x), -1);
        return add(h, mul(f(0.25), nir_frcp(b_, h)));
    }

    nir_def *sinh(nir_def *x) {
        nir_def *a = abs(x), *h = exp_scaled(a, -1);
        nir_def *big = copysign(sub(h, mul(f(0.25), nir_frcp(b_, h))), x);
        return sel(nir_flt(b_, a, f(1)), odd_series(x, {2.03721912945E-4, 8.33028376239E-3, 1.66667160211E-1}), big);
    }

    nir_def *tanh(nir_def *x) {
        nir_def *a = abs(x);
        nir_def *big = sub(f(1), mul(f(2), nir_frcp(b_, add(exp_scaled(add(a, a), 0), f(1)))));
        nir_def *small = odd_series(x, {-5.70498872745E-3, 2.06390887954E-2, -5.37397155531E-2, 1.33314422036E-1, -3.33332819422E-1});
        return sel(nir_flt(b_, a, f(0.625)), small, copysign(big, x));
    }

    // ---- Logarithms

    nir_def *asinh(nir_def *x) {
        nir_def *a = abs(x), *far = nir_flt(b_, f(1500), a);
        nir_def *big = log_normal(sel(far, a, add(a, nir_fsqrt(b_, add(mul(a, a), f(1))))));
        big = finite_or(a, add(big, sel(far, f(kLn2), f(0))));
        nir_def *small = odd_series(x, {2.0122003309E-2, -4.2699340972E-2, 7.4847586088E-2, -1.6666288134E-1});
        return sel(nir_flt(b_, a, f(0.5)), small, copysign(big, x));
    }

    nir_def *acosh(nir_def *x) {
        nir_def *z = sub(x, f(1)), *far = nir_flt(b_, f(1500), x);
        nir_def *big = log_normal(sel(far, x, add(x, nir_fsqrt(b_, mul(z, add(x, f(1)))))));
        big = finite_or(x, add(big, sel(far, f(kLn2), f(0))));
        nir_def *small = mul(series(z, {1.7596881071E-3, -7.5272886713E-3, 2.6454905019E-2, -1.1784741703E-1, 1.4142135263E0}), nir_fsqrt(b_, z));
        return sel(nir_flt(b_, x, f(1)), nan(), sel(nir_flt(b_, z, f(0.5)), small, big));
    }

    nir_def *atanh(nir_def *x) {
        nir_def *a = abs(x);
        nir_def *big = mul(f(0.5), log_normal(mul(add(f(1), a), nir_frcp(b_, sub(f(1), a)))));
        big = sel(nir_flt(b_, a, f(1)), big, sel(nir_feq(b_, a, f(1)), f(INFINITY), nan()));
        nir_def *small = odd_series(x, {1.81740078349E-1, 8.24370301058E-2, 1.46691431730E-1, 1.99782164500E-1, 3.33337300303E-1});
        return sel(nir_flt(b_, a, f(0.5)), small, copysign(big, x));
    }

    // ---- Powers

    nir_def *powr(nir_def *x, nir_def *y) { return sel(nir_flt(b_, x, f(0)), nan(), power(x, y)); }

    nir_def *pow(nir_def *x, nir_def *y) {
        nir_def *r = power(x, y), *half = mul(y, f(0.5));
        nir_def *whole = nir_feq(b_, y, nir_ftrunc(b_, y)), *odd = nir_iand(b_, whole, nir_fneu(b_, half, nir_ftrunc(b_, half)));
        r = sel(nir_iand(b_, nir_iand(b_, nir_flt(b_, x, f(0)), nir_flt(b_, f(-INFINITY), x)), nir_inot(b_, whole)), nan(), r);
        r = nir_ixor(b_, r, sel(odd, sign_bit(x), i(0)));
        nir_def *minus_one = nir_iand(b_, nir_feq(b_, x, f(-1)), nir_feq(b_, abs(y), f(INFINITY)));
        return sel(nir_ior(b_, nir_ior(b_, nir_feq(b_, x, f(1)), nir_feq(b_, y, f(0))), minus_one), f(1), r);
    }

    nir_def *rsqrt(nir_def *x) {
        nir_def *h = nir_ishr_imm(b_, nir_iadd_imm(b_, nir_ushr_imm(b_, x, 23), -127), 1);
        nir_def *m = nir_isub(b_, x, nir_ishl_imm(b_, h, 24)), *y = nir_frsq(b_, m); // m in [1, 4)
        const Pair yy = two_prod(y, y), p = two_prod(m, yy.hi);
        nir_def *left = sub(sub(sub(f(1), p.hi), p.lo), mul(m, yy.lo));
        y = nir_isub(b_, add(y, mul(mul(y, f(0.5)), left)), nir_ishl_imm(b_, h, 23));
        return sel(nir_ior(b_, zero_or_special(exponent(x)), nir_ilt_imm(b_, x, 0)), nir_frsq(b_, x), y);
    }

    // ---- Inverse trigonometric functions

    nir_def *asin(nir_def *x) {
        nir_def *a = abs(x), *big = nir_flt(b_, f(0.5), a), *r = asin_core(a, big);
        return copysign(sel(big, add(sub(f(kPi / 2), add(r, r)), f(kPi2Low)), r), x);
    }

    nir_def *acos(nir_def *x) {
        nir_def *a = abs(x), *big = nir_flt(b_, f(0.5), a), *r = asin_core(a, big), *twice = add(r, r);
        nir_def *outer = sel(nir_flt(b_, x, f(0)), add(sub(f(kPi), twice), f(2 * kPi2Low)), twice);
        nir_def *inner = add(sub(f(kPi / 2), copysign(r, x)), f(kPi2Low));
        return sel(big, outer, inner);
    }

    nir_def *atan(nir_def *x) {
        nir_def *a = abs(x), *big = nir_flt(b_, f(2.414213562373095), a), *middle = nir_flt(b_, f(0.4142135623730950), a);
        nir_def *t = mul(sel(big, f(-1), sub(a, f(1))), nir_frcp(b_, sel(big, a, add(a, f(1)))));
        t = atan_core(sel(middle, t, a));
        t = add(sel(big, f(kPi / 2), sel(middle, f(kPi / 4), f(0))), add(t, sel(big, f(kPi2Low), sel(middle, f(kPi2Low / 2), f(0)))));
        return copysign(t, x);
    }

    nir_def *atan2(nir_def *y, nir_def *x) {
        nir_def *ax = abs(x), *ay = abs(y), *steep = nir_flt(b_, ax, ay);
        nir_def *n = sel(steep, ax, ay), *d = sel(steep, ay, ax);
        nir_def *by = sel(nir_flt(b_, f(0x1p60), d), f(0x1p-64), sel(nir_flt(b_, d, f(0x1p-60)), f(0x1p64), f(1))); // Keeps the sum and 1 / d in range
        nir_def *endless = nir_feq(b_, d, f(INFINITY)), *both = nir_feq(b_, n, f(INFINITY));
        n = sel(both, f(1), sel(endless, f(0), mul(n, by)));
        d = sel(nir_ior(b_, endless, nir_feq(b_, d, f(0))), f(1), mul(d, by));
        nir_def *middle = nir_flt(b_, mul(d, f(0.4142135623730950)), n);
        nir_def *r = atan_core(mul(sel(middle, sub(n, d), n), nir_frcp(b_, sel(middle, add(n, d), d))));
        r = add(sel(middle, f(kPi / 4), f(0)), add(r, sel(middle, f(kPi2Low / 2), f(0))));
        r = sel(steep, add(sub(f(kPi / 2), r), f(kPi2Low)), r);
        r = sel(nir_ilt_imm(b_, x, 0), add(sub(f(kPi), r), f(2 * kPi2Low)), r);
        return sel(nir_ior(b_, is_nan(x), is_nan(y)), nan(), copysign(r, y));
    }

    // ---- Trigonometric functions

    enum class Trig { Sin, Cos, Tan };

    struct Pair { nir_def *hi, *lo; };
    struct Angle { nir_def *x, *quadrant; Pair r; }; // x (or x * pi) = quadrant * pi/2 + r

    // of_pi: x counts in units of pi. small: |x| is known to be below 2^17.
    Angle angle(nir_def *x, bool of_pi, bool small) { return of_pi ? reduce_pi(x) : reduce(x, small); }

private:
    static constexpr double kPi = 3.14159265358979323846, kLn2 = 0.693147180559945309417, kLog2e = 1.44269504088896340736;
    static constexpr double kPi2Low = kPi / 2 - double(float(kPi / 2));

    nir_builder *b_;
    unsigned saved_;

    nir_def *f(double v) { return nir_imm_float(b_, static_cast<float>(v)); }
    nir_def *i(int64_t v) { return nir_imm_int(b_, static_cast<int>(v)); }
    nir_def *nan() { return i(0x7fc00000); }
    nir_def *add(nir_def *a, nir_def *b) { return nir_fadd(b_, a, b); }
    nir_def *sub(nir_def *a, nir_def *b) { return nir_fsub(b_, a, b); }
    nir_def *mul(nir_def *a, nir_def *b) { return nir_fmul(b_, a, b); }
    nir_def *abs(nir_def *x) { return nir_fabs(b_, x); }
    nir_def *sel(nir_def *c, nir_def *yes, nir_def *no) { return nir_bcsel(b_, c, yes, no); }
    nir_def *wide(nir_def *half) { return nir_f2f32(b_, half); }
    nir_def *abs_bits(nir_def *x) { return nir_iand_imm(b_, x, 0x7fffffff); }
    nir_def *sign_bit(nir_def *x) { return nir_iand_imm(b_, x, 0x80000000u); }
    nir_def *copysign(nir_def *positive, nir_def *x) { return nir_ior(b_, positive, sign_bit(x)); }
    nir_def *is_nan(nir_def *x) { return nir_fneu(b_, x, x); }
    nir_def *add_i(nir_def *a, nir_def *b, int c) { return nir_iadd_imm(b_, nir_iadd(b_, a, b), c); }
    nir_def *clamp_i(nir_def *x, int low, int high) { return nir_imin_imm(b_, nir_imax_imm(b_, x, low), high); }
    nir_def *finite_or(nir_def *x, nir_def *v) { return sel(nir_flt(b_, x, f(INFINITY)), v, x); } // x itself if it is infinite or NaN

    nir_def *any(nir_def *c) {
        nir_def *r = nir_channel(b_, c, 0);
        for (unsigned n = 1; n < c->num_components; ++n) r = nir_ior(b_, r, nir_channel(b_, c, n));
        return r;
    }
    nir_variable *local(nir_def *like) { return nir_local_variable_create(b_->impl, glsl_vector_type(GLSL_TYPE_UINT, like->num_components), "math"); }
    void set(nir_variable *v, nir_def *value) { nir_store_var(b_, v, value, nir_component_mask(value->num_components)); }

    // ---- The parts of a number

    nir_def *exponent(nir_def *x) { return nir_iand_imm(b_, nir_ushr_imm(b_, x, 23), 255); }
    nir_def *mantissa(nir_def *x) { return nir_ior_imm(b_, nir_iand_imm(b_, x, 0x7fffff), 0x800000); }
    nir_def *with_exponent(nir_def *x, nir_def *e) { return nir_ior(b_, nir_iand_imm(b_, x, 0x807fffffu), nir_ishl_imm(b_, e, 23)); }
    nir_def *zero_or_special(nir_def *e) { return nir_uge_imm(b_, nir_iadd_imm(b_, e, -1), 254); } // Exponent 0 or 255

    // mantissa * 2^(e - 150), 2^23 <= mantissa <= 2^24; zero below the normal numbers, infinity above.
    nir_def *assemble(nir_def *e, nir_def *mantissa) {
        nir_def *v = nir_iadd(b_, nir_ishl_imm(b_, nir_iadd_imm(b_, e, -1), 23), mantissa);
        return sel(nir_ilt_imm(b_, e, 1), i(0), sel(nir_ige_imm(b_, e, 255), i(0x7f800000), v));
    }
    // x * 2^n for a normal x, with the same ends.
    nir_def *scale_exponent(nir_def *x, nir_def *n) {
        nir_def *e = nir_iadd(b_, exponent(x), n), *v = nir_iadd(b_, x, nir_ishl_imm(b_, n, 23));
        return sel(nir_ilt_imm(b_, e, 1), sign_bit(x), sel(nir_ige_imm(b_, e, 255), nir_ior_imm(b_, sign_bit(x), 0x7f800000), v));
    }
    // The fraction bits and the exponent of x, also of a denormal: |x| = 1.fraction * 2^e.
    nir_def *normalized(nir_def *x, nir_def **e) {
        nir_def *a = abs_bits(x), *tiny = nir_ult_imm(b_, a, 0x800000);
        nir_def *up = nir_isub_imm(b_, 31 - 8, nir_ufind_msb(b_, nir_ior_imm(b_, a, 1)));
        *e = sel(tiny, nir_isub_imm(b_, -126, up), nir_iadd_imm(b_, nir_ushr_imm(b_, a, 23), -127));
        return nir_iand_imm(b_, sel(tiny, nir_ishl(b_, a, up), a), 0x7fffff);
    }
    nir_def *less_modulus(nir_def *r, nir_def *n) { return sel(nir_uge(b_, r, n), nir_isub(b_, r, n), r); }

    // ---- Sums and products of two words

    Pair two_sum(nir_def *a, nir_def *b) {
        nir_def *s = add(a, b), *t = sub(s, a);
        return {s, add(sub(a, sub(s, t)), sub(b, t))};
    }
    Pair quick_two_sum(nir_def *a, nir_def *b) { // |a| >= |b|
        nir_def *s = add(a, b);
        return {s, sub(b, sub(s, a))};
    }
    Pair two_prod(nir_def *a, nir_def *b) { // With 12-bit halves, whose products are exact
        nir_def *p = mul(a, b), *ah = nir_iand_imm(b_, a, 0xfffff000u), *bh = nir_iand_imm(b_, b, 0xfffff000u), *al = sub(a, ah), *bl = sub(b, bh);
        return {p, add(add(add(sub(mul(ah, bh), p), mul(ah, bl)), mul(al, bh)), mul(al, bl))};
    }
    // a + b rounded to odd: rounding the result again, to fewer bits, gives what rounding a + b once gives (Boldo and Melquiond 2008).
    nir_def *odd_sum(nir_def *a, nir_def *b) {
        const Pair s = two_sum(a, b);
        nir_def *away = nir_ige_imm(b_, nir_ixor(b_, s.hi, s.lo), 0); // The rest has the sign of the sum
        nir_def *even = nir_ieq_imm(b_, nir_iand_imm(b_, s.hi, 1), 0), *inexact = nir_flt(b_, f(0), abs(s.lo)); // Not for infinity and NaN
        return sel(nir_iand(b_, even, inexact), nir_iadd(b_, s.hi, sel(away, i(1), i(-1))), s.hi);
    }

    // ---- Series

    nir_def *series(nir_def *x, std::initializer_list<double> c) { // Highest power first
        nir_def *r = nullptr;
        for (double v : c) r = r ? nir_fmad(b_, r, x, f(v)) : f(v);
        return r;
    }
    nir_def *odd_series(nir_def *x, std::initializer_list<double> c) { // x + x^3 * (...)
        nir_def *z = mul(x, x);
        return add(mul(mul(series(z, c), z), x), x);
    }

    nir_def *exp_small(nir_def *r) { // |r| <= ln(2) / 2
        nir_def *p = series(r, {1.9875691500E-4, 1.3981999507E-3, 8.3334519073E-3, 4.1665795894E-2, 1.6666665459E-1, 5.0000001201E-1});
        return add(add(mul(mul(r, r), p), r), f(1));
    }
    nir_def *power_of_two(nir_def *n) { return nir_ishl_imm(b_, nir_iadd_imm(b_, n, 127), 23); }
    nir_def *scale(nir_def *v, nir_def *n) { // v * 2^n in two steps: 2^n itself may be out of range
        nir_def *half = nir_ishr_imm(b_, n, 1);
        return mul(mul(v, power_of_two(half)), power_of_two(nir_isub(b_, n, half)));
    }
    nir_def *exp_scaled(nir_def *x, int extra) { // e^x * 2^extra
        nir_def *c = nir_fclamp(b_, x, f(-110), f(100));
        nir_def *n = nir_fround_even(b_, mul(c, f(kLog2e)));
        nir_def *r = add(sub(c, mul(n, f(0.693359375))), mul(n, f(2.12194440054691e-4))); // ln(2) in two parts
        return sel(is_nan(x), x, scale(exp_small(r), nir_iadd_imm(b_, nir_f2i32(b_, n), extra)));
    }
    nir_def *log_normal(nir_def *x) { // x is positive and normal
        nir_def *e = nir_ishr_imm(b_, nir_iadd_imm(b_, x, -0x3f3504f3), 23), *m = nir_isub(b_, x, nir_ishl_imm(b_, e, 23)), *n = nir_i2f32(b_, e);
        nir_def *r = sub(m, f(1)), *z = mul(r, r);
        nir_def *y = mul(mul(series(r, {7.0376836292E-2, -1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1, 1.4249322787E-1, -1.6668057665E-1,
                                        2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1}), r), z);
        y = sub(sub(y, mul(n, f(2.12194440054691e-4))), mul(z, f(0.5)));
        return add(add(r, y), mul(n, f(0.693359375)));
    }
    // |x|^y, with the logarithm in two words: y * log2(x) can be as large as 128.
    nir_def *power(nir_def *x, nir_def *y) {
        nir_def *e = nir_ishr_imm(b_, nir_iadd_imm(b_, abs_bits(x), -0x3f3504f3), 23); // The mantissa m is in [sqrt(1/2), sqrt(2))
        nir_def *m = nir_isub(b_, abs_bits(x), nir_ishl_imm(b_, e, 23)), *above = nir_flt(b_, f(1), m);
        // ln(m) = 2 s + 2/3 s^3 + ..., s = u / v = (m - 1) / (m + 1)
        nir_def *u = sub(m, f(1));
        const Pair v = quick_two_sum(sel(above, m, f(1)), sel(above, f(1), m));
        nir_def *rv = nir_frcp(b_, v.hi), *s = mul(u, rv);
        const Pair sv = two_prod(s, v.hi);
        nir_def *s_lo = mul(sub(sub(sub(u, sv.hi), sv.lo), mul(s, v.lo)), rv);
        nir_def *z = mul(s, s), *rest = mul(mul(s, z), series(z, {2.0 / 9, 2.0 / 7, 2.0 / 5, 2.0 / 3}));
        const Pair ln = quick_two_sum(add(s, s), add(add(s_lo, s_lo), rest));
        const Pair p = two_prod(ln.hi, f(kLog2e)), l = two_sum(nir_i2f32(b_, e), p.hi);
        nir_def *low = add(p.lo, add(mul(ln.hi, f(kLog2e - double(float(kLog2e)))), mul(ln.lo, f(kLog2e))));
        const Pair log2 = quick_two_sum(l.hi, add(l.lo, low));
        nir_def *lx = sel(nir_ieq_imm(b_, exponent(x), 0), f(-INFINITY), sel(nir_ieq_imm(b_, exponent(x), 255), abs(x), log2.hi));
        nir_def *whole = mul(y, lx);
        const Pair yl = two_prod(y, log2.hi);
        nir_def *n = nir_fround_even(b_, yl.hi), *r = add(sub(yl.hi, n), add(yl.lo, mul(y, log2.lo)));
        r = scale(exp_small(mul(r, f(kLn2))), clamp_i(nir_f2i32(b_, n), -250, 250));
        r = sel(nir_flt(b_, whole, f(-151)), f(0), sel(nir_flt(b_, f(129), whole), f(INFINITY), r));
        return sel(is_nan(whole), whole, r);
    }
    nir_def *asin_core(nir_def *a, nir_def *big) { // asin(a), or asin(sqrt((1 - a) / 2)) if big
        nir_def *z = sel(big, mul(f(0.5), sub(f(1), a)), mul(a, a)), *s = sel(big, nir_fsqrt(b_, z), a);
        return add(mul(mul(series(z, {4.2163199048E-2, 2.4181311049E-2, 4.5470025998E-2, 7.4953002686E-2, 1.6666752422E-1}), z), s), s);
    }
    nir_def *atan_core(nir_def *t) { return odd_series(t, {8.05374449538E-2, -1.38776856032E-1, 1.99777106478E-1, -3.33329491539E-1}); }

    // ---- Reduction of an angle

    Angle reduce_pi(nir_def *x) {
        nir_def *t = sub(x, mul(f(2), nir_fround_even(b_, mul(x, f(0.5))))); // Exact, in [-1, 1]
        nir_def *n = nir_fround_even(b_, add(t, t)), *r = sub(t, mul(n, f(0.5)));
        const Pair p = two_prod(r, f(kPi));
        return {x, nir_f2i32(b_, n), {p.hi, add(p.lo, mul(r, f(2 * kPi2Low)))}};
    }
    Angle reduce(nir_def *x, bool small) {
        nir_def *n = nir_fround_even(b_, mul(x, f(2 / kPi)));
        const Pair p = two_prod(n, f(kPi / 2)), t = two_sum(sub(x, p.hi), nir_fneg(b_, p.lo));
        const Pair q = two_prod(n, f(kPi2Low)), u = two_sum(t.hi, nir_fneg(b_, q.hi));
        constexpr double third = -1.7151245100E-15; // pi/2 minus the two parts before
        const Pair r = quick_two_sum(u.hi, sub(add(u.lo, sub(t.lo, q.lo)), mul(n, f(third))));
        const Angle close{x, nir_f2i32(b_, n), r};
        if (small) return close;
        nir_def *far = nir_uge_imm(b_, abs_bits(x), 0x48000000); // 2^17
        nir_if *nif = nir_push_if(b_, any(far));
        const Angle large = reduce_large(x);
        nir_def *hi = sel(far, large.r.hi, r.hi), *lo = sel(far, large.r.lo, r.lo), *quadrant = sel(far, large.quadrant, close.quadrant);
        nir_pop_if(b_, nif);
        return {x, nir_if_phi(b_, quadrant, close.quadrant), {nir_if_phi(b_, hi, r.hi), nir_if_phi(b_, lo, r.lo)}};
    }
    // |x| >= 2^17: the mantissa times those 96 bits of 2/pi that matter (Payne and Hanek 1983).
    Angle reduce_large(nir_def *x) {
        static constexpr uint32_t two_over_pi[] = {0, 0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041, 0xfe5163ab};
        // x = m * 2^(e - 150). The window starts at the bit whose product with 2^(e - 150) is 2: those above give multiples of 4
        nir_def *at = nir_iadd_imm(b_, exponent(x), 32 - 150 - 2), *word = nir_ushr_imm(b_, at, 5), *shift = nir_iand_imm(b_, at, 31);
        nir_def *t[4], *w[3];
        for (int k = 0; k < 4; ++k) {
            t[k] = i(two_over_pi[k]);
            for (int n = 1; n <= 4; ++n) t[k] = sel(nir_ieq_imm(b_, word, n), i(two_over_pi[k + n]), t[k]);
        }
        for (int k = 0; k < 3; ++k) w[k] = nir_ior(b_, nir_ishl(b_, t[k], shift), nir_ushr(b_, nir_ushr_imm(b_, t[k + 1], 1), nir_isub_imm(b_, 31, shift)));
        nir_def *m = mantissa(x), *carry = nir_umul_high(b_, m, w[2]), *lo = nir_iadd(b_, nir_imul(b_, m, w[1]), carry);
        nir_def *hi = nir_iadd(b_, nir_imul(b_, m, w[0]), nir_umul_high(b_, m, w[1]));
        hi = nir_iadd(b_, hi, nir_b2i32(b_, nir_ult(b_, lo, carry)));
        // hi:lo is |x| * 2/pi modulo 4, with two bits before the point
        nir_def *n = nir_ushr_imm(b_, nir_iadd_imm(b_, hi, 0x20000000), 30);
        hi = nir_isub(b_, hi, nir_ishl_imm(b_, n, 30));
        nir_def *negative = nir_ishr_imm(b_, hi, 31);
        lo = nir_ixor(b_, lo, negative);
        hi = nir_ixor(b_, hi, negative);
        const Pair s = quick_two_sum(mul(nir_u2f32(b_, nir_iand_imm(b_, hi, 0xffffff00u)), f(0x1p-30)),
                                     add(mul(nir_u2f32(b_, nir_iand_imm(b_, hi, 255)), f(0x1p-30)), mul(nir_u2f32(b_, lo), f(0x1p-62))));
        const Pair p = two_prod(s.hi, f(kPi / 2));
        const Pair r = quick_two_sum(p.hi, add(p.lo, add(mul(s.hi, f(kPi2Low)), mul(s.lo, f(kPi / 2)))));
        nir_def *flip = sign_bit(nir_ixor(b_, negative, x));
        return {x, sel(nir_ilt_imm(b_, x, 0), nir_ineg(b_, n), n), {nir_ixor(b_, r.hi, flip), nir_ixor(b_, r.lo, flip)}};
    }

public:
    nir_def *trig(Trig t, const Angle &a) {
        nir_def *z = mul(a.r.hi, a.r.hi);
        nir_def *s = add(add(mul(mul(series(z, {-1.9515295891E-4, 8.3321608736E-3, -1.6666654611E-1}), z), a.r.hi), a.r.lo), a.r.hi);
        nir_def *c = mul(mul(series(z, {2.443315711809948E-5, -1.388731625493765E-3, 4.166664568298827E-2}), z), z);
        const Pair one = quick_two_sum(f(1), mul(z, f(-0.5)));
        c = add(one.hi, add(one.lo, sub(c, mul(a.r.hi, a.r.lo))));
        nir_def *odd = nir_ine_imm(b_, nir_iand_imm(b_, a.quadrant, 1), 0), *r = nullptr;
        if (t == Trig::Tan) {
            r = nir_ixor(b_, mul(sel(odd, c, s), nir_frcp(b_, sel(odd, s, c))), sel(odd, i(0x80000000u), i(0)));
        } else if (t == Trig::Sin) {
            r = nir_ixor(b_, sel(odd, c, s), nir_ishl_imm(b_, nir_iand_imm(b_, a.quadrant, 2), 30));
        } else {
            r = nir_ixor(b_, sel(odd, s, c), nir_ishl_imm(b_, nir_iand_imm(b_, nir_iadd_imm(b_, a.quadrant, 1), 2), 30));
        }
        if (t != Trig::Cos) r = sel(nir_feq(b_, a.x, f(0)), a.x, r); // -0
        return sel(nir_ieq_imm(b_, exponent(a.x), 255), nan(), r);
    }
};

} // namespace nm::air

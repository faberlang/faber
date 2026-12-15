//! `f64` `sin` and `cos`.
//!
//! The argument is reduced to a quadrant `n` and an angle `r` (a double-double,
//! `|r| <= pi/4` up to a hair), then a polynomial gives `sin r` or `cos r`,
//! chosen and signed by `n`.
//!
//! Below `2^20` the reduction is Cody-Waite: `k = round(x * 2/pi)` and
//! `r = x - k pi/2` with `pi/2` in four parts, the first two of 33 bits so that
//! `k` times each is exact, and every cancellation carried as a double-double.
//! From `2^20` up (and for infinity) a guarded block does the Payne-Hanek
//! reduction on integers: the mantissa times a 256-bit window of the bits of
//! `2/pi` picked by the exponent, kept modulo 4 to 128 fraction bits, so even
//! an argument a hair from a multiple of `pi/2` keeps 60 correct bits. Lanes
//! with small arguments branch around that block.
//!
//! The constants come from `tools/circular.py`.

use crate::f64::{fast_two_sum, two_prod, two_sum};
use crate::ir::{Builder, Prog, Ty, V};
use crate::wide::horner;

/// `pi/2`, top 33 bits.
const PIO2_1: u64 = 0x3ff9_21fb_5440_0000;
/// `pi/2`, next 33 bits.
const PIO2_2: u64 = 0x3dd0_b461_1a60_0000;
/// `pi/2`, next 53 bits.
const PIO2_3: u64 = 0x3ba3_198a_2e03_7073;
/// `pi/2`, next 53 bits.
const PIO2_4: u64 = 0x3841_2902_4e08_8a68;
/// `2/pi`.
const TWO_OVER_PI: u64 = 0x3fe4_5f30_6dc9_c883;
/// `pi/2` as a double-double, high word.
const PIO2_HI: u64 = 0x3ff9_21fb_5444_2d18;
/// `pi/2` as a double-double, low word.
const PIO2_LO: u64 = 0x3c91_a626_3314_5c07;

/// `2/pi` as 64-bit words, most significant first (word `i` weighs
/// `2^(-64 (i + 1))`).
const TWO_OVER_PI_WORDS: [u64; 19] = [
    0xa2f9_836e_4e44_1529,
    0xfc27_57d1_f534_ddc0,
    0xdb62_9599_3c43_9041,
    0xfe51_63ab_debb_c561,
    0xb724_6e3a_424d_d2e0,
    0x0649_2eea_09d1_921c,
    0xfe1d_eb1c_b129_a73e,
    0xe882_35f5_2ebb_4484,
    0xe99c_7026_b45f_7e41,
    0x3991_d639_8353_39f4,
    0x9c84_5f8b_bdf9_283b,
    0x1ff8_97ff_de05_980f,
    0xef2f_118b_5a0a_6d1f,
    0x6d36_7ecf_27cb_09b7,
    0x4f46_3f66_9e5f_ea2d,
    0x7527_bac7_ebe5_f17b,
    0x3d07_39f7_8a52_92ea,
    0x6bfb_5fb1_1f8d_5d08,
    0x5603_3046_fc7b_6bab,
];

/// Arguments from here up take the Payne-Hanek path: the Cody-Waite products
/// `k` times a 33-bit part are exact for `k < 2^20`.
const SPLIT: f64 = 1_048_576.0;

fn word(index: usize) -> u64 {
    // Word 0 is the leading zero: the first word of `2/pi` weighs `2^-64`.
    if index == 0 {
        0
    } else {
        TWO_OVER_PI_WORDS[index - 1]
    }
}

/// The number of leading zero bits of a `u64` (64 for zero), as a `U32`.
fn leading_zeros(b: &mut Builder, x: V) -> V {
    let zero = b.u64(0);
    let mut count = b.u32(0);
    let mut y = x;
    for step in [32u32, 16, 8, 4, 2, 1] {
        let top = b.shr_by(y, 64 - step);
        let clear = b.eq(top, zero);
        let step_v = b.u32(step);
        let more = b.add(count, step_v);
        count = b.select(clear, more, count);
        let moved = b.shl_by(y, step);
        y = b.select(clear, moved, y);
    }
    // Only an all-zero word is still clear in its top bit.
    let all_zero = b.eq(y, zero);
    let one = b.u32(1);
    let plus = b.add(count, one);
    b.select(all_zero, plus, count)
}

/// `a + c` modulo 2^64 and the carry out, as a `U64` of 0 or 1.
fn add_carry(b: &mut Builder, a: V, c: V) -> (V, V) {
    let sum = b.add(a, c);
    let wrapped = b.lt(sum, a);
    let one = b.u64(1);
    let zero = b.u64(0);
    (sum, b.select(wrapped, one, zero))
}

/// The exact `f64` value of a `u64`, as a double-double `(hi, lo)`.
fn dd_of_u64(b: &mut Builder, value: V) -> (V, V) {
    let high = b.shr_by(value, 32);
    let high = b.convert(high, Ty::U32);
    let mask = b.u64(0xffff_ffff);
    let low = b.and(value, mask);
    let low = b.convert(low, Ty::U32);
    let high = b.convert(high, Ty::F64);
    let two32 = b.f64(4_294_967_296.0);
    let high = b.mul(high, two32);
    let low = b.convert(low, Ty::F64);
    two_sum(b, high, low)
}

/// The quadrant (an `i32`) and the angle (a double-double) of `|x| * 2/pi`,
/// for a finite `|x| >= 2^20` (the result is meaningless, but harmless, for
/// infinity).
fn reduce_large(b: &mut Builder, abs_x: V) -> (V, V, V) {
    let bits = b.bitcast(abs_x, Ty::U64);
    let exponent = b.shr_by(bits, 52);
    let exponent = b.convert(exponent, Ty::U32);
    let mantissa_mask = b.u64(0x000f_ffff_ffff_ffff);
    let hidden = b.u64(0x0010_0000_0000_0000);
    let fraction = b.and(bits, mantissa_mask);
    let m = b.or(fraction, hidden);
    // |x| = m 2^q, q = exponent - 1075. The bits of 2/pi from word `i0` down
    // are the ones that matter: `t = q + 62` makes the word index `t / 64` and
    // the left shift of the integer product `t % 64`.
    let offset = b.u32(1013);
    let t = b.sub(exponent, offset);
    let i0 = b.shr_by(t, 6);
    let sixty_three = b.u32(63);
    let u = b.and(t, sixty_three);
    let is_index: Vec<V> = (0..=16)
        .map(|k| {
            let k = b.u32(k);
            b.eq(i0, k)
        })
        .collect();
    // The four words of 2/pi from `i0`, chosen by a chain of selects.
    let words: Vec<V> = (0..4)
        .map(|j| {
            let mut acc = b.u64(word(16 + j));
            for (k, matches) in is_index.iter().enumerate().take(16) {
                let w = b.u64(word(k + j));
                acc = b.select(*matches, w, acc);
            }
            acc
        })
        .collect();
    // m times the words, a 53 + 256 bit product Y. Y's limb 0 and the limbs
    // from 4 up do not matter: the first changes the fraction by under 2^-127
    // and the others are multiples of 4.
    let (wa, wb, wc, wd) = (words[0], words[1], words[2], words[3]);
    let lo_a = b.mul_lo(m, wa);
    let lo_b = b.mul_lo(m, wb);
    let hi_b = b.mul_hi(m, wb);
    let lo_c = b.mul_lo(m, wc);
    let hi_c = b.mul_hi(m, wc);
    let hi_d = b.mul_hi(m, wd);
    let (limb1, carry_1) = add_carry(b, lo_c, hi_d);
    let (limb2, carry_2a) = add_carry(b, hi_c, lo_b);
    let (limb2, carry_2b) = add_carry(b, limb2, carry_1);
    let carry_2 = b.add(carry_2a, carry_2b);
    let limb3 = b.add(hi_b, lo_a);
    let limb3 = b.add(limb3, carry_2);
    // Y'' = (Y / 2^64) 2^u: the integer part is bits 190 and 191 and the
    // fraction the 190 bits below.
    let sixty_four = b.u32(64);
    let back = b.sub(sixty_four, u);
    let l0 = b.shl(limb1, u);
    let l1_hi = b.shl(limb2, u);
    let l1_lo = b.shr(limb1, back);
    let l1 = b.or(l1_hi, l1_lo);
    let l2_hi = b.shl(limb3, u);
    let l2_lo = b.shr(limb2, back);
    let l2 = b.or(l2_hi, l2_lo);
    let quadrant = b.shr_by(l2, 62);
    let top = b.shl_by(l2, 2);
    let next = b.shr_by(l1, 62);
    let frac_a = b.or(top, next);
    let mid = b.shl_by(l1, 2);
    let low_bits = b.shr_by(l0, 62);
    let frac_b = b.or(mid, low_bits);
    // A fraction of one half or more rounds up: the quadrant gains one and the
    // angle is negative, of magnitude `1 - fraction`.
    let half_bit = b.shr_by(frac_a, 63);
    let zero = b.u64(0);
    let one = b.u64(1);
    let up = b.ne(half_bit, zero);
    let neg_b = b.sub(zero, frac_b);
    let borrow_set = b.ne(frac_b, zero);
    let borrow = b.select(borrow_set, one, zero);
    let neg_a = b.sub(zero, frac_a);
    let neg_a = b.sub(neg_a, borrow);
    let g_a = b.select(up, neg_a, frac_a);
    let g_b = b.select(up, neg_b, frac_b);
    let bump = b.select(up, one, zero);
    let quadrant = b.add(quadrant, bump);
    let n = b.convert(quadrant, Ty::I32);
    // g = (g_a 2^64 + g_b) 2^-128 normalized: shift left until the top bit of
    // the first word is set.
    let a_zero = b.eq(g_a, zero);
    let na = b.select(a_zero, g_b, g_a);
    let nb = b.select(a_zero, zero, g_b);
    let sixty_four_v = b.u32(64);
    let zero_u = b.u32(0);
    let base = b.select(a_zero, sixty_four_v, zero_u);
    let lz = leading_zeros(b, na);
    let back = b.sub(sixty_four_v, lz);
    let sa_hi = b.shl(na, lz);
    let sa_lo = b.shr(nb, back);
    let sa = b.or(sa_hi, sa_lo);
    let sb = b.shl(nb, lz);
    let lz_total = b.add(base, lz);
    // g = (sa + sb 2^-64) 2^(-64 - lz_total), as a double-double.
    let (s, e) = dd_of_u64(b, sa);
    let (d_hi, _) = dd_of_u64(b, sb);
    let two_m64 = b.f64(1.0 / 18_446_744_073_709_551_616.0);
    let tail = b.mul(d_hi, two_m64);
    let (s2, e2) = two_sum(b, s, tail);
    let lo = b.add(e, e2);
    let (f_hi, f_lo) = fast_two_sum(b, s2, lo);
    // times pi/2, then the power of two.
    let pio2_hi = b.f64(f64::from_bits(PIO2_HI));
    let pio2_lo = b.f64(f64::from_bits(PIO2_LO));
    let (p, p_err) = two_prod(b, f_hi, pio2_hi);
    let cross = b.mul(f_lo, pio2_hi);
    let cross = b.fma(f_hi, pio2_lo, cross);
    let low = b.add(p_err, cross);
    let (r_hi, r_lo) = fast_two_sum(b, p, low);
    let bias = b.u32(959);
    let biased = b.sub(bias, lz_total);
    let biased = b.convert(biased, Ty::U64);
    let scale_bits = b.shl_by(biased, 52);
    let scale = b.bitcast(scale_bits, Ty::F64);
    let r_hi = b.mul(r_hi, scale);
    let r_lo = b.mul(r_lo, scale);
    // The rounded-up fraction made the angle negative.
    let r_hi_neg = b.neg(r_hi);
    let r_lo_neg = b.neg(r_lo);
    let r_hi = b.select(up, r_hi_neg, r_hi);
    let r_lo = b.select(up, r_lo_neg, r_lo);
    (n, r_hi, r_lo)
}

/// The Cody-Waite quadrant (as an `f64` integer `k`) and angle of `x` for
/// `|x| < 2^20`.
fn reduce_small(b: &mut Builder, x: V) -> (V, V, V) {
    let two_over_pi = b.f64(f64::from_bits(TWO_OVER_PI));
    let t = b.mul(x, two_over_pi);
    let k = b.round_even(t);
    let neg_k = b.neg(k);
    let p1 = b.f64(f64::from_bits(PIO2_1));
    let p2 = b.f64(f64::from_bits(PIO2_2));
    let p3 = b.f64(f64::from_bits(PIO2_3));
    let p4 = b.f64(f64::from_bits(PIO2_4));
    // x - k p1 is exact (k p1 has 53 bits and the difference is no finer than x).
    let r1 = b.fma(neg_k, p1, x);
    let q2 = b.mul(k, p2);
    let neg_q2 = b.neg(q2);
    let (h, e1) = two_sum(b, r1, neg_q2);
    let (q3, q3_err) = two_prod(b, k, p3);
    let neg_q3 = b.neg(q3);
    let (h2, e2) = two_sum(b, h, neg_q3);
    let q4 = b.mul(k, p4);
    let lo = b.add(e1, e2);
    let lo = b.sub(lo, q3_err);
    let lo = b.sub(lo, q4);
    let (r_hi, r_lo) = fast_two_sum(b, h2, lo);
    (k, r_hi, r_lo)
}

/// The coefficients of `S` in `sin r = r + r^3 S(r^2)`, lowest power first:
/// `(-1)^(j+1) / (2j + 3)!`. The truncation after `j = 9` is below `2^-70`.
fn sin_coefficients() -> Vec<f64> {
    let mut factorial = 6.0f64;
    let mut coefficients = Vec::new();
    for j in 0..10u32 {
        let sign = if j % 2 == 0 { -1.0 } else { 1.0 };
        coefficients.push(sign / factorial);
        let (a, c) = (f64::from(2 * j + 4), f64::from(2 * j + 5));
        factorial *= a * c;
    }
    coefficients
}

/// The coefficients of `Q` in `cos r = 1 - r^2/2 + r^4 Q(r^2)`, lowest power
/// first: `(-1)^j / (2j + 4)!`.
fn cos_coefficients() -> Vec<f64> {
    let mut factorial = 24.0f64;
    let mut coefficients = Vec::new();
    for j in 0..9u32 {
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        coefficients.push(sign / factorial);
        let (a, c) = (f64::from(2 * j + 5), f64::from(2 * j + 6));
        factorial *= a * c;
    }
    coefficients
}

/// `sin(x)` or `cos(x)`.
fn trig(outputs: &[bool]) -> Prog {
    let mut b = Builder::new(&[Ty::F64]);
    let x = b.input(0);
    let abs_x = b.abs(x);
    let (k, r_hi_fast, r_lo_fast) = reduce_small(&mut b, x);
    let n_fast = b.convert(k, Ty::I32);
    // Large arguments (and infinity) take the Payne-Hanek path; a NaN has no
    // large argument and falls through the fast path as NaN.
    let split = b.f64(SPLIT);
    let large = b.ge(abs_x, split);
    let zero_f = b.f64(0.0);
    let negative = b.lt(x, zero_f);
    let (n_slow, r_hi_slow, r_lo_slow) = b.guarded(large, |b| {
        let (n, r_hi, r_lo) = reduce_large(b, abs_x);
        // The reduction saw |x|: for a negative x the quadrant and angle negate.
        let zero_i = b.i32(0);
        let n_negated = b.sub(zero_i, n);
        let n = b.select(negative, n_negated, n);
        let r_hi_negated = b.neg(r_hi);
        let r_hi = b.select(negative, r_hi_negated, r_hi);
        let r_lo_negated = b.neg(r_lo);
        let r_lo = b.select(negative, r_lo_negated, r_lo);
        (n, r_hi, r_lo)
    });
    let n = b.select(large, n_slow, n_fast);
    let r_hi = b.select(large, r_hi_slow, r_hi_fast);
    let r_lo = b.select(large, r_lo_slow, r_lo_fast);
    let y = b.mul(r_hi, r_hi);
    let one = b.f64(1.0);
    let half = b.f64(0.5);
    // sin r = r_hi + (r_hi^3 S(y) + r_lo cos r).
    let s = horner(&mut b, y, &sin_coefficients());
    let r_cubed = b.mul(r_hi, y);
    let half_y = b.mul(half, y);
    let cos_approx = b.sub(one, half_y);
    let correction = b.mul(r_lo, cos_approx);
    let low = b.fma(r_cubed, s, correction);
    let sin_r = b.add(r_hi, low);
    // cos r = (1 - y/2) + (y^2 Q(y) - y_lo/2), `y` carrying the error of the
    // square and of the cross term `2 r_hi r_lo`.
    let neg_y = b.neg(y);
    let y_err = b.fma(r_hi, r_hi, neg_y);
    let cross = b.mul(r_hi, r_lo);
    let cross_twice = b.add(cross, cross);
    let y_lo = b.add(y_err, cross_twice);
    let q = horner(&mut b, y, &cos_coefficients());
    let y_squared = b.mul(y, y);
    let neg_half = b.f64(-0.5);
    let y_lo_half = b.mul(y_lo, neg_half);
    let tail = b.fma(y_squared, q, y_lo_half);
    let w = b.sub(one, half_y);
    let one_minus_w = b.sub(one, w);
    let rounding = b.sub(one_minus_w, half_y);
    let corr = b.add(rounding, tail);
    let cos_r = b.add(w, corr);
    // Quadrant: sin takes n, cos takes n + 1.
    let mut results = Vec::with_capacity(outputs.len());
    for &cosine in outputs {
        let n = if cosine {
            let one_i = b.i32(1);
            b.add(n, one_i)
        } else {
            n
        };
        let one_i = b.i32(1);
        let two_i = b.i32(2);
        let zero_i = b.i32(0);
        let odd_bits = b.and(n, one_i);
        let odd = b.ne(odd_bits, zero_i);
        let flip_bits = b.and(n, two_i);
        let flip = b.ne(flip_bits, zero_i);
        let magnitude = b.select(odd, cos_r, sin_r);
        let negated = b.neg(magnitude);
        let result = b.select(flip, negated, magnitude);
        // A zero has the sign of its argument (the polynomial adds the signs away).
        let result = if cosine {
            result
        } else {
            let is_zero = b.eq(x, zero_f);
            b.select(is_zero, x, result)
        };
        // The sine and cosine of an infinity are NaN.
        let inf = b.f64(f64::INFINITY);
        let is_inf = b.eq(abs_x, inf);
        let nan = b.f64(f64::NAN);
        let result = b.select(is_inf, nan, result);
        results.push(result);
    }
    b.finish(&results)
}

/// `sin(x)`.
pub fn sin() -> Prog {
    trig(&[false])
}

/// `cos(x)`.
pub fn cos() -> Prog {
    trig(&[true])
}

/// Compute sine and cosine with one shared range reduction.
pub fn sincos() -> Prog {
    trig(&[false, true])
}

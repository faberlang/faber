//! First-class complex number runtime helpers for CLIF-compiled binaries.
//!
//! Bit-exact mirror of `radix_types::complex_math` with zero external crate
//! dependencies.
//!
//! Each live `complex<T>` value is an immutable arena-allocated [`ComplexCell`]
//! holding `(re, im)` in `f64` carriers rounded to the component format, plus a
//! `narrow` display flag (`1` for non-`f64` formats, `0` for `f64`).

use super::{
    List, PARSE_STATUS, TAG_BITS, TAG_COMPLEX, display_fractus, list_new_from, list_ref,
    param_float, text_new,
};
use crate::arena::Arena;
use crate::packed_byte_list::{PackedByteList, packed_new_from, packed_ref};
use std::sync::atomic::Ordering;

/// Packed `FloatFormat::F64` (`signed=1, exp=11, mant=52`).
const F64_PACKED_FMT: i32 = (1 << 16) | (11 << 8) | 52;

/// Arena-allocated immutable complex value pair.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ComplexCell {
    pub(crate) re: f64,
    pub(crate) im: f64,
    pub(crate) narrow: u8,
}

pub(crate) fn alloc_complex(arena: *const Arena, re: f64, im: f64, packed_fmt: i32) -> *mut u8 {
    let re = param_float::round(re, packed_fmt);
    let im = param_float::round(im, packed_fmt);
    let narrow = u8::from(packed_fmt != F64_PACKED_FMT);
    let raw = unsafe { &*arena }.alloc_raw(
        std::mem::size_of::<ComplexCell>(),
        std::mem::align_of::<ComplexCell>(),
    );
    unsafe {
        raw.cast::<ComplexCell>()
            .write(ComplexCell { re, im, narrow })
    };
    raw
}

pub(crate) unsafe fn complex_ref<'a>(ptr: *const u8) -> &'a ComplexCell {
    unsafe { &*ptr.cast::<ComplexCell>() }
}

/// Clone a live `ComplexCell` into `arena`'s active arena without re-rounding.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`ComplexCell`].
pub(crate) unsafe fn clone_into(arena: *const Arena, handle: *const u8) -> *const u8 {
    let cell = unsafe { *complex_ref(handle) };
    unsafe { &*arena }.put(cell).cast::<u8>()
}

pub(crate) unsafe fn complex_eq(left: *const u8, right: *const u8) -> bool {
    let a = unsafe { complex_ref(left) };
    let b = unsafe { complex_ref(right) };
    a.re == b.re && a.im == b.im
}

fn format_component(value: f64, narrow: bool) -> String {
    if narrow {
        #[expect(clippy::cast_possible_truncation)]
        let narrowed = format!("{}", value as f32);
        let integral = narrowed
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '+');
        if integral {
            format!("{narrowed}.0")
        } else {
            narrowed
        }
    } else {
        display_fractus(value)
    }
}

pub(crate) unsafe fn complex_text(ptr: *const u8) -> String {
    let c = unsafe { complex_ref(ptr) };
    let narrow = c.narrow != 0;
    let re_s = format_component(c.re, narrow);
    if c.im.is_sign_negative() && !c.im.is_nan() {
        let im_s = format_component(c.im.abs(), narrow);
        format!("{re_s} - {im_s}i")
    } else {
        let im_s = format_component(c.im, narrow);
        format!("{re_s} + {im_s}i")
    }
}

fn packed_component_bytes(packed_fmt: i32) -> Option<usize> {
    let raw = packed_fmt.cast_unsigned();
    let signed = usize::from(((raw >> 16) & 1) as u8);
    let exp = usize::from(((raw >> 8) & 0xFF) as u8);
    let mant = usize::from((raw & 0xFF) as u8);
    let total = signed + exp + mant;
    if total == 0 || !total.is_multiple_of(8) {
        None
    } else {
        Some(total / 8)
    }
}

fn binary_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    if raw_exp == 0 {
        let norm = x * f64::from_bits((1023 + 64) << 52);
        let norm_exp = ((norm.to_bits() >> 52) & 0x7FF) as i32;
        norm_exp - 1023 - 64
    } else {
        raw_exp - 1023
    }
}

fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    const P512: f64 = f64::from_bits((1023 + 512) << 52);
    const N512: f64 = f64::from_bits((1023 - 512) << 52);
    while exp > 512 {
        x *= P512;
        exp -= 512;
    }
    while exp < -512 {
        x *= N512;
        exp += 512;
    }
    #[expect(clippy::cast_sign_loss)]
    let factor = f64::from_bits(((1023 + exp) as u64) << 52);
    x * factor
}

fn mul_trig_hyp(trig: f64, hyp: f64) -> f64 {
    if trig == 0.0 && hyp.is_infinite() {
        0.0_f64.copysign(trig * hyp.signum())
    } else {
        trig * hyp
    }
}

fn normalize_finite_pair(x: f64, y: f64) -> (f64, f64) {
    let m = x.abs().max(y.abs());
    if m == 0.0 {
        (x, y)
    } else {
        let e = binary_exp(m);
        (scale_pow2(x, -e), scale_pow2(y, -e))
    }
}

fn mul_trig_exp_scaled(trig: f64, x: f64, exp_bias: i32) -> f64 {
    if trig.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if trig == 0.0 {
        return 0.0_f64.copysign(trig);
    }
    if x == f64::NEG_INFINITY {
        return 0.0_f64.copysign(trig);
    }
    if !x.is_finite() || x > 1500.0 {
        return f64::INFINITY.copysign(trig);
    }
    if x <= 709.0 {
        let factor = scale_pow2(x.exp(), exp_bias);
        return trig * factor;
    }
    let et = binary_exp(trig.abs());
    let t_u = scale_pow2(trig, -et);
    let h = (x / 3.0).exp();
    let eh = binary_exp(h);
    let h_u = scale_pow2(h, -eh);
    scale_pow2(t_u * h_u * h_u * h_u, et + 3 * eh + exp_bias)
}

fn mul_trig_cosh(trig: f64, y: f64) -> f64 {
    if y.is_finite() && y.abs() > 709.0 {
        mul_trig_exp_scaled(trig, y.abs(), -1)
    } else {
        mul_trig_hyp(trig, y.cosh())
    }
}

fn mul_trig_sinh(trig: f64, y: f64) -> f64 {
    if y.is_finite() && y.abs() > 709.0 {
        let signed_trig = if y.is_sign_negative() { -trig } else { trig };
        mul_trig_exp_scaled(signed_trig, y.abs(), -1)
    } else {
        mul_trig_hyp(trig, y.sinh())
    }
}

fn scaled_mul_term(x: f64, y: f64) -> (f64, i32) {
    if x == 0.0 || y == 0.0 {
        (x * y, 0)
    } else {
        let ex = binary_exp(x.abs());
        let ey = binary_exp(y.abs());
        (scale_pow2(x, -ex) * scale_pow2(y, -ey), ex + ey)
    }
}

fn scaled_div_term(x: f64, denom: f64, shift: i32) -> (f64, i32) {
    if x == 0.0 {
        (x / denom, 0)
    } else {
        let ex = binary_exp(x.abs());
        (scale_pow2(x, -ex) / denom, ex + shift)
    }
}

fn scaled_ratio_div_term(x: f64, ratio_m: f64, ratio_e: i32, denom: f64, shift: i32) -> (f64, i32) {
    if x == 0.0 || ratio_m == 0.0 {
        ((x * ratio_m) / denom, 0)
    } else {
        let ex = binary_exp(x.abs());
        let m = (scale_pow2(x, -ex) * ratio_m) / denom;
        (m, ex + ratio_e + shift)
    }
}

fn scaled_denominator(major: f64, minor: f64) -> (i32, f64, f64, i32) {
    let eb = binary_exp(major.abs());
    let major_s = scale_pow2(major, -eb);
    if minor == 0.0 {
        return (eb, major_s, 0.0, 0);
    }
    let e_minor = binary_exp(minor.abs());
    let minor_u = scale_pow2(minor, -e_minor);
    let ratio_m = minor_u / major_s;
    let ratio_e = e_minor - eb;
    let denom = if ratio_e < -30 {
        major_s
    } else {
        let ratio = scale_pow2(ratio_m, ratio_e);
        major_s + scale_pow2(minor, -eb) * ratio
    };
    (eb, denom, ratio_m, ratio_e)
}

/// Extreme-range scaled Smith evaluation (Baudin–Smith); retain the exponent-separated
/// path when normalizing a pair or forming a ratio product would lose information.
fn robust_div_extreme(ar: f64, ai: f64, br: f64, bi: f64) -> Option<(f64, f64)> {
    let n = ar.abs().max(ai.abs());
    let d = br.abs().max(bi.abs());
    if n == 0.0
        || (n >= 2.0_f64.powi(-900)
            && n < 2.0_f64.powi(900)
            && d >= 2.0_f64.powi(-900)
            && d < 2.0_f64.powi(900))
    {
        return None;
    }
    let en = binary_exp(n);
    let (a, b) = (scale_pow2(ar, -en), scale_pow2(ai, -en));
    // A subnormal scaled component may have lost significant bits.
    if (ar != 0.0 && !a.is_normal()) || (ai != 0.0 && !b.is_normal()) {
        return None;
    }
    let real_major = br.abs() >= bi.abs();
    let (major, minor) = if real_major { (br, bi) } else { (bi, br) };
    let (ed, denom, rm, re) = scaled_denominator(major, minor);
    let r = scale_pow2(rm, re);
    if minor != 0.0 && !r.is_normal() {
        return None;
    }
    let (x, y) = if real_major {
        (b * r, a * r)
    } else {
        (a * r, b * r)
    };
    if (b != 0.0 && r != 0.0 && !(b * r).is_normal())
        || (a != 0.0 && r != 0.0 && !(a * r).is_normal())
    {
        return None;
    }
    let (nr, ni) = if real_major {
        (a + x, b - y)
    } else {
        (x + b, y - a)
    };
    let (qr, qi) = (nr / denom, ni / denom);
    // Do not discard a tiny intermediate before a subsequent up-scaling.
    if en > ed && ((nr != 0.0 && !qr.is_normal()) || (ni != 0.0 && !qi.is_normal())) {
        return None;
    }
    Some((scale_pow2(qr, en - ed), scale_pow2(qi, en - ed)))
}

fn combine_scaled(t1: (f64, i32), t2: (f64, i32)) -> f64 {
    let (m1, e1) = t1;
    let (m2, e2) = t2;
    if m1 == 0.0 && m2 == 0.0 {
        return m1 + m2;
    }
    if m1 == 0.0 {
        return scale_pow2(m2, e2);
    }
    if m2 == 0.0 {
        return scale_pow2(m1, e1);
    }
    let (big_m, big_e, small_m, small_e) = if e1 >= e2 {
        (m1, e1, m2, e2)
    } else {
        (m2, e2, m1, e1)
    };
    let diff = big_e - small_e;
    if diff > 60 {
        scale_pow2(big_m, big_e)
    } else {
        scale_pow2(big_m + scale_pow2(small_m, -diff), big_e)
    }
}

/// Construct a new complex value `(re, im)` rounded into `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_new(
    arena: *const Arena,
    re: f64,
    im: f64,
    packed_fmt: i32,
) -> *mut u8 {
    alloc_complex(arena, re, im, packed_fmt)
}

/// Read the real component `.re` of a complex handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_re(_arena: *const Arena, ptr: *const u8) -> f64 {
    unsafe { complex_ref(ptr) }.re
}

/// Read the imaginary component `.im` of a complex handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_im(_arena: *const Arena, ptr: *const u8) -> f64 {
    unsafe { complex_ref(ptr) }.im
}

/// Complex modulus `hypot(re, im)` rounded into `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_abs(
    _arena: *const Arena,
    ptr: *const u8,
    packed_fmt: i32,
) -> f64 {
    let c = unsafe { complex_ref(ptr) };
    param_float::round(c.re.hypot(c.im), packed_fmt)
}

/// Complex unary/elementary operation (`0`=neg, `1`=conj, `2`=exp, `3`=ln, `4`=sqrt, `5`=sin, `6`=cos).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_unary(
    arena: *const Arena,
    op: i32,
    ptr: *const u8,
    packed_fmt: i32,
) -> *mut u8 {
    let c = unsafe { complex_ref(ptr) };
    let (re, im) = (c.re, c.im);
    let (out_re, out_im) = match op {
        0 => (-re, -im),
        1 => (re, -im),
        2 => {
            if re.is_nan() {
                if im == 0.0 {
                    (f64::NAN, im)
                } else {
                    (f64::NAN, f64::NAN)
                }
            } else if im == 0.0 {
                (re.exp(), im)
            } else if re == f64::NEG_INFINITY {
                if im.is_finite() {
                    let (s, c) = im.sin_cos();
                    (0.0_f64.copysign(c), 0.0_f64.copysign(s))
                } else {
                    (0.0, 0.0)
                }
            } else if !im.is_finite() {
                if re == f64::INFINITY {
                    (f64::INFINITY, f64::NAN)
                } else {
                    (f64::NAN, f64::NAN)
                }
            } else {
                let (s, c) = im.sin_cos();
                (mul_trig_exp_scaled(c, re, 0), mul_trig_exp_scaled(s, re, 0))
            }
        }
        3 => {
            if re.is_nan() || im.is_nan() {
                (f64::NAN, f64::NAN)
            } else if re.is_infinite() || im.is_infinite() {
                (f64::INFINITY, im.atan2(re))
            } else if re == 0.0 && im == 0.0 {
                (f64::NEG_INFINITY, im.atan2(re))
            } else {
                let max_mag = re.abs().max(im.abs());
                let e = binary_exp(max_mag);
                let re_s = scale_pow2(re, -e);
                let im_s = scale_pow2(im, -e);
                let log_mag = re_s.hypot(im_s).ln() + f64::from(e) * std::f64::consts::LN_2;
                (log_mag, im.atan2(re))
            }
        }
        4 => {
            if re == 0.0 && im == 0.0 {
                (0.0, im)
            } else if re.is_nan() || im.is_nan() {
                (f64::NAN, f64::NAN)
            } else if im.is_infinite() {
                (f64::INFINITY, im)
            } else if re.is_infinite() {
                if re > 0.0 {
                    (
                        f64::INFINITY,
                        if im.is_sign_negative() { -0.0 } else { 0.0 },
                    )
                } else {
                    (
                        0.0,
                        if im.is_sign_negative() {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        },
                    )
                }
            } else {
                let max_mag = re.abs().max(im.abs());
                let half_exp = binary_exp(max_mag) / 2;
                let re_s = scale_pow2(re, -2 * half_exp);
                let im_s = scale_pow2(im, -2 * half_exp);
                let radius = re_s.hypot(im_s);
                if re >= 0.0 {
                    let t = (0.5 * (radius + re_s)).sqrt();
                    if t == 0.0 {
                        (0.0, im)
                    } else {
                        let out_re = scale_pow2(t, half_exp);
                        let out_im = if im == 0.0 {
                            im
                        } else {
                            let (m, e) = scaled_div_term(im, 2.0 * t, -half_exp);
                            scale_pow2(m, e)
                        };
                        (out_re, out_im)
                    }
                } else {
                    let t = (0.5 * (radius - re_s)).sqrt();
                    let signed_t = if im.is_sign_negative() { -t } else { t };
                    if t == 0.0 {
                        (0.0, scale_pow2(signed_t, half_exp))
                    } else {
                        let out_re = if im == 0.0 {
                            0.0
                        } else {
                            let (m, e) = scaled_div_term(im.abs(), 2.0 * t, -half_exp);
                            scale_pow2(m, e)
                        };
                        let out_im = scale_pow2(signed_t, half_exp);
                        (out_re, out_im)
                    }
                }
            }
        }
        5 => {
            let (s, c) = re.sin_cos();
            (mul_trig_cosh(s, im), mul_trig_sinh(c, im))
        }
        6 => {
            let (s, c) = re.sin_cos();
            (mul_trig_cosh(c, im), mul_trig_sinh(-s, im))
        }
        _ => (f64::NAN, f64::NAN),
    };
    alloc_complex(arena, out_re, out_im, packed_fmt)
}

/// Complex binary arithmetic (`0`=add, `1`=sub, `2`=mul, `3`=div via guarded Baudin–Smith scaling).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_binary(
    arena: *const Arena,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    packed_fmt: i32,
) -> *mut u8 {
    let a = unsafe { complex_ref(lhs) };
    let b = unsafe { complex_ref(rhs) };
    let (ar, ai) = (a.re, a.im);
    let (br, bi) = (b.re, b.im);
    let (out_re, out_im) = match op {
        0 => (ar + br, ai + bi),
        1 => (ar - br, ai - bi),
        2 => {
            if ar.is_finite() && ai.is_finite() && br.is_finite() && bi.is_finite() {
                let re = combine_scaled(scaled_mul_term(ar, br), scaled_mul_term(-ai, bi));
                let im = combine_scaled(scaled_mul_term(ar, bi), scaled_mul_term(ai, br));
                (re, im)
            } else if ar.is_nan()
                || ai.is_nan()
                || br.is_nan()
                || bi.is_nan()
                || (ar == 0.0 && ai == 0.0)
                || (br == 0.0 && bi == 0.0)
            {
                (f64::NAN, f64::NAN)
            } else {
                let a_inf = ar.is_infinite() || ai.is_infinite();
                let b_inf = br.is_infinite() || bi.is_infinite();
                let (a0, a1) = if a_inf {
                    (
                        if ar.is_infinite() {
                            1.0_f64.copysign(ar)
                        } else {
                            0.0_f64.copysign(ar)
                        },
                        if ai.is_infinite() {
                            1.0_f64.copysign(ai)
                        } else {
                            0.0_f64.copysign(ai)
                        },
                    )
                } else {
                    normalize_finite_pair(ar, ai)
                };
                let (b0, b1) = if b_inf {
                    (
                        if br.is_infinite() {
                            1.0_f64.copysign(br)
                        } else {
                            0.0_f64.copysign(br)
                        },
                        if bi.is_infinite() {
                            1.0_f64.copysign(bi)
                        } else {
                            0.0_f64.copysign(bi)
                        },
                    )
                } else {
                    normalize_finite_pair(br, bi)
                };
                let re_dir = a0 * b0 - a1 * b1;
                let im_dir = a0 * b1 + a1 * b0;
                let out_re = if re_dir == 0.0 {
                    0.0_f64.copysign(re_dir)
                } else {
                    f64::INFINITY.copysign(re_dir)
                };
                let out_im = if im_dir == 0.0 {
                    0.0_f64.copysign(im_dir)
                } else {
                    f64::INFINITY.copysign(im_dir)
                };
                (out_re, out_im)
            }
        }
        3 => {
            if br == 0.0 && bi == 0.0 {
                (ar / br, ai / br)
            } else if ar.is_finite() && ai.is_finite() && br.is_finite() && bi.is_finite() {
                if let Some(result) = robust_div_extreme(ar, ai, br, bi) {
                    result
                } else if br.abs() >= bi.abs() {
                    let (eb, denom, ratio_m, ratio_e) = scaled_denominator(br, bi);
                    let shift = -eb;
                    let re = combine_scaled(
                        scaled_div_term(ar, denom, shift),
                        scaled_ratio_div_term(ai, ratio_m, ratio_e, denom, shift),
                    );
                    let im = combine_scaled(
                        scaled_div_term(ai, denom, shift),
                        scaled_ratio_div_term(-ar, ratio_m, ratio_e, denom, shift),
                    );
                    (re, im)
                } else {
                    let (eb, denom, ratio_m, ratio_e) = scaled_denominator(bi, br);
                    let shift = -eb;
                    let re = combine_scaled(
                        scaled_ratio_div_term(ar, ratio_m, ratio_e, denom, shift),
                        scaled_div_term(ai, denom, shift),
                    );
                    let im = combine_scaled(
                        scaled_ratio_div_term(ai, ratio_m, ratio_e, denom, shift),
                        scaled_div_term(-ar, denom, shift),
                    );
                    (re, im)
                }
            } else if (br.is_infinite() || bi.is_infinite()) && ar.is_finite() && ai.is_finite() {
                let (ar_s, ai_s) = normalize_finite_pair(ar, ai);
                let cr = if br.is_infinite() {
                    1.0_f64.copysign(br)
                } else {
                    0.0_f64.copysign(br)
                };
                let ci = if bi.is_infinite() {
                    1.0_f64.copysign(bi)
                } else {
                    0.0_f64.copysign(bi)
                };
                (0.0 * (ar_s * cr + ai_s * ci), 0.0 * (ai_s * cr - ar_s * ci))
            } else if (ar.is_infinite() || ai.is_infinite()) && br.is_finite() && bi.is_finite() {
                let (br_s, bi_s) = normalize_finite_pair(br, bi);
                let ar_s = if ar.is_infinite() {
                    1.0_f64.copysign(ar)
                } else {
                    0.0_f64.copysign(ar)
                };
                let ai_s = if ai.is_infinite() {
                    1.0_f64.copysign(ai)
                } else {
                    0.0_f64.copysign(ai)
                };
                let re_dir = ar_s * br_s + ai_s * bi_s;
                let im_dir = ai_s * br_s - ar_s * bi_s;
                let out_re = if re_dir == 0.0 {
                    0.0_f64.copysign(re_dir)
                } else {
                    f64::INFINITY.copysign(re_dir)
                };
                let out_im = if im_dir == 0.0 {
                    0.0_f64.copysign(im_dir)
                } else {
                    f64::INFINITY.copysign(im_dir)
                };
                (out_re, out_im)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        _ => (f64::NAN, f64::NAN),
    };
    alloc_complex(arena, out_re, out_im, packed_fmt)
}

/// Complex equality/fuzzy comparison (`0`=eq, `1`=ne, `2`=approx_eq, `3`=approx_ne).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_cmp(
    _arena: *const Arena,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
) -> i8 {
    let a = unsafe { complex_ref(lhs) };
    let b = unsafe { complex_ref(rhs) };
    let result = match op {
        0 => a.re == b.re && a.im == b.im,
        1 => !(a.re == b.re && a.im == b.im),
        2 | 3 => {
            let approx = if a.re.is_nan() || a.im.is_nan() || b.re.is_nan() || b.im.is_nan() {
                false
            } else if a.re == b.re && a.im == b.im {
                true
            } else if !a.re.is_finite()
                || !a.im.is_finite()
                || !b.re.is_finite()
                || !b.im.is_finite()
            {
                false
            } else {
                let max_mag = a.re.abs().max(a.im.abs()).max(b.re.abs()).max(b.im.abs());
                let (a0, a1, b0, b1) = if max_mag > 1e300 {
                    (a.re * 0.25, a.im * 0.25, b.re * 0.25, b.im * 0.25)
                } else {
                    (a.re, a.im, b.re, b.im)
                };
                let dist = (a0 - b0).hypot(a1 - b1);
                let scale = a0.hypot(a1).max(b0.hypot(b1));
                dist <= 1e-9 * scale
            };
            if op == 2 { approx } else { !approx }
        }
        _ => false,
    };
    i8::from(result)
}

/// Render a complex handle as a runtime text handle (`a + bi` / `a - bi`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_to_text(
    arena: *const Arena,
    ptr: *const u8,
) -> *const u8 {
    let s = unsafe { complex_text(ptr) };
    text_new(arena, s.as_bytes())
}

fn decode_component_from_bytes(chunk: &[u8], packed_fmt: i32, big_endian: bool) -> f64 {
    let mut raw: u64 = 0;
    if big_endian {
        for &byte in chunk {
            raw = (raw << 8) | u64::from(byte);
        }
    } else {
        for (i, &byte) in chunk.iter().enumerate() {
            raw |= u64::from(byte) << (i * 8);
        }
    }
    param_float::from_bits(raw.cast_signed(), packed_fmt)
}

fn encode_component_to_bytes(
    value: f64,
    packed_fmt: i32,
    comp_bytes: usize,
    big_endian: bool,
    out: &mut Vec<(i32, i64)>,
) {
    let raw = param_float::to_bits(value, packed_fmt).cast_unsigned();
    if big_endian {
        for i in (0..comp_bytes).rev() {
            out.push((TAG_BITS, ((raw >> (i * 8)) & 0xFF) as i64));
        }
    } else {
        for i in 0..comp_bytes {
            out.push((TAG_BITS, ((raw >> (i * 8)) & 0xFF) as i64));
        }
    }
}

fn extract_b8_list_bytes(list_ptr: *const List) -> Vec<u8> {
    let list: &List = unsafe { list_ref(list_ptr) };
    let mut bytes = Vec::with_capacity(list.items.len());
    for &(_, bits) in list.items.as_slice() {
        bytes.push((bits & 0xFF) as u8);
    }
    bytes
}

fn encode_component_to_raw_bytes(
    value: f64,
    packed_fmt: i32,
    comp_bytes: usize,
    big_endian: bool,
    out: &mut Vec<u8>,
) {
    let raw = param_float::to_bits(value, packed_fmt).cast_unsigned();
    if big_endian {
        for i in (0..comp_bytes).rev() {
            out.push(((raw >> (i * 8)) & 0xFF) as u8);
        }
    } else {
        for i in 0..comp_bytes {
            out.push(((raw >> (i * 8)) & 0xFF) as u8);
        }
    }
}

fn decode_complex_from_byte_slice(
    arena: *const Arena,
    bytes: &[u8],
    packed_fmt: i32,
    big_endian: i32,
) -> *mut u8 {
    let Some(comp_bytes) = packed_component_bytes(packed_fmt) else {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    };
    if bytes.len() != comp_bytes * 2 {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let be = big_endian != 0;
    let re = decode_component_from_bytes(&bytes[..comp_bytes], packed_fmt, be);
    let im = decode_component_from_bytes(&bytes[comp_bytes..], packed_fmt, be);
    PARSE_STATUS.store(0, Ordering::Relaxed);
    alloc_complex(arena, re, im, packed_fmt)
}

fn decode_complex_list_from_byte_slice(
    arena: *const Arena,
    bytes: &[u8],
    packed_fmt: i32,
    big_endian: i32,
) -> *mut List {
    let Some(comp_bytes) = packed_component_bytes(packed_fmt) else {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    };
    let pair_bytes = comp_bytes * 2;
    if !bytes.len().is_multiple_of(pair_bytes) {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let be = big_endian != 0;
    let mut items = Vec::with_capacity(bytes.len() / pair_bytes);
    for chunk in bytes.chunks_exact(pair_bytes) {
        let re = decode_component_from_bytes(&chunk[..comp_bytes], packed_fmt, be);
        let im = decode_component_from_bytes(&chunk[comp_bytes..], packed_fmt, be);
        let cell = alloc_complex(arena, re, im, packed_fmt);
        items.push((TAG_COMPLEX, cell as i64));
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    list_new_from(arena, &items)
}

/// Decode `list<b8>` into scalar `complex<T>` (`big_endian != 0` selects `be`).
/// Sets `PARSE_STATUS = 1` and returns null on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_from_bytes(
    arena: *const Arena,
    list_ptr: *const List,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut u8 {
    let bytes = extract_b8_list_bytes(list_ptr);
    decode_complex_from_byte_slice(arena, &bytes, packed_fmt, big_endian)
}

/// Decode a packed byte list into scalar `complex<T>` (`big_endian != 0` selects `be`).
/// Sets `PARSE_STATUS = 1` and returns null on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_from_packed_bytes(
    arena: *const Arena,
    list_ptr: *const PackedByteList,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut u8 {
    let bytes = unsafe { packed_ref(list_ptr) }.items.as_slice();
    decode_complex_from_byte_slice(arena, bytes, packed_fmt, big_endian)
}

/// Encode scalar `complex<T>` into `list<b8>` (`big_endian != 0` selects `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_to_bytes(
    arena: *const Arena,
    ptr: *const u8,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut List {
    let comp_bytes = packed_component_bytes(packed_fmt).unwrap_or(0);
    let c = unsafe { complex_ref(ptr) };
    let be = big_endian != 0;
    let mut out = Vec::with_capacity(comp_bytes * 2);
    encode_component_to_bytes(c.re, packed_fmt, comp_bytes, be, &mut out);
    encode_component_to_bytes(c.im, packed_fmt, comp_bytes, be, &mut out);
    list_new_from(arena, &out)
}

/// Encode scalar `complex<T>` into a packed byte list (`big_endian != 0` selects `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_to_packed_bytes(
    arena: *const Arena,
    ptr: *const u8,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut PackedByteList {
    let comp_bytes = packed_component_bytes(packed_fmt).unwrap_or(0);
    let c = unsafe { complex_ref(ptr) };
    let be = big_endian != 0;
    let mut out = Vec::with_capacity(comp_bytes * 2);
    encode_component_to_raw_bytes(c.re, packed_fmt, comp_bytes, be, &mut out);
    encode_component_to_raw_bytes(c.im, packed_fmt, comp_bytes, be, &mut out);
    packed_new_from(arena, &out)
}

/// Decode `list<b8>` into `list<complex<T>>` (`big_endian != 0` selects `be`).
/// Sets `PARSE_STATUS = 1` and returns null on byte length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_list_from_bytes(
    arena: *const Arena,
    list_ptr: *const List,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut List {
    let bytes = extract_b8_list_bytes(list_ptr);
    decode_complex_list_from_byte_slice(arena, &bytes, packed_fmt, big_endian)
}

/// Decode a packed byte list into `list<complex<T>>` (`big_endian != 0` selects `be`).
/// Sets `PARSE_STATUS = 1` and returns null on byte length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_list_from_packed_bytes(
    arena: *const Arena,
    list_ptr: *const PackedByteList,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut List {
    let bytes = unsafe { packed_ref(list_ptr) }.items.as_slice();
    decode_complex_list_from_byte_slice(arena, bytes, packed_fmt, big_endian)
}

/// Encode `list<complex<T>>` into `list<b8>` (`big_endian != 0` selects `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_list_to_bytes(
    arena: *const Arena,
    list_ptr: *const List,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut List {
    let comp_bytes = packed_component_bytes(packed_fmt).unwrap_or(0);
    let list: &List = unsafe { list_ref(list_ptr) };
    let be = big_endian != 0;
    let mut out = Vec::with_capacity(list.items.len() * comp_bytes * 2);
    for &(_, bits) in list.items.as_slice() {
        let c = unsafe { complex_ref(bits as *const u8) };
        encode_component_to_bytes(c.re, packed_fmt, comp_bytes, be, &mut out);
        encode_component_to_bytes(c.im, packed_fmt, comp_bytes, be, &mut out);
    }
    list_new_from(arena, &out)
}

/// Encode `list<complex<T>>` into a packed byte list (`big_endian != 0` selects `be`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_list_to_packed_bytes(
    arena: *const Arena,
    list_ptr: *const List,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut PackedByteList {
    let comp_bytes = packed_component_bytes(packed_fmt).unwrap_or(0);
    let list: &List = unsafe { list_ref(list_ptr) };
    let be = big_endian != 0;
    let mut out = Vec::with_capacity(list.items.len() * comp_bytes * 2);
    for &(_, bits) in list.items.as_slice() {
        let c = unsafe { complex_ref(bits as *const u8) };
        encode_component_to_raw_bytes(c.re, packed_fmt, comp_bytes, be, &mut out);
        encode_component_to_raw_bytes(c.im, packed_fmt, comp_bytes, be, &mut out);
    }
    packed_new_from(arena, &out)
}

/// Reattach the declared component format to complex values returned by a tensor bridge.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_complex_list_reformat(
    arena: *const Arena,
    list_ptr: *const List,
    packed_fmt: i32,
) -> *mut List {
    let list = unsafe { list_ref(list_ptr) };
    let items: Vec<_> = list
        .items
        .as_slice()
        .iter()
        .map(|&(_, bits)| {
            let cell = unsafe { complex_ref(bits as *const u8) };
            (
                TAG_COMPLEX,
                alloc_complex(arena, cell.re, cell.im, packed_fmt) as i64,
            )
        })
        .collect();
    list_new_from(arena, &items)
}

#[cfg(test)]
#[path = "complex_test.rs"]
mod complex_test;

//! The `d64` carrier library: PTX `.func` helpers, generated once per module.
//!
//! The meaning of each function is the matching function of
//! `radix_kir::decimal`, which the library is checked against. A decimal
//! crosses a call as 24 bytes, the memory layout of
//! [`radix_kir::types::DECIMAL128_BYTES`]: the 128-bit mantissa as two 64-bit
//! words (low, then high), the scale as a `u32` at byte 16 and the sticky `bad`
//! flag as a `u32` at byte 20. A function takes its decimals as
//! `.param .align 8 .b8 x[24]` and returns one the same way, so the module
//! stays on the PTX ABI.
//!
//! Nothing here faults: an operation whose exact result leaves the 128-bit
//! carrier, or a zero divisor, sets the flag, and the kernel tests it where a
//! value lands. The mantissa of a `bad` result is unspecified.
//!
//! Negation and integer widening are also emitted inline into kernels by the
//! same small emitters used to build their library `.func` wrappers.
//!
//! Division is Knuth's algorithm D over 32-bit limbs, one 64-bit divide per
//! quotient limb, and a division by 10^1 to 10^9 is a `mul.hi.u64` against the
//! reciprocal of the power. Every result is exact, so it is bit-identical to
//! the shift-and-subtract division it replaces.
//!
//! The 128-bit arithmetic is written on pairs of 64-bit registers by the small
//! assembler [`Asm`], which numbers registers and labels so each function body
//! reads as the operations it is.

use crate::kernel::KernelPrinter;
use crate::types::Class;
use std::fmt::Write;

/// Register allocation and instruction output shared by library and kernel
/// decimal emitters.
pub(crate) trait Emit {
    fn line(&mut self, text: impl AsRef<str>);
    fn rd(&mut self) -> String;
    fn r(&mut self) -> String;
    fn p(&mut self) -> String;
}

/// The kernel printer's register allocator as a decimal emitter.
pub(crate) struct KernelEmit<'p, 'k>(&'p mut KernelPrinter<'k>);

impl Emit for KernelEmit<'_, '_> {
    fn line(&mut self, text: impl AsRef<str>) {
        self.0.line(text);
    }

    fn rd(&mut self) -> String {
        self.0.reg(Class::Double)
    }

    fn r(&mut self) -> String {
        self.0.reg(Class::Word)
    }

    fn p(&mut self) -> String {
        self.0.reg(Class::Pred)
    }
}

fn emit_negate(e: &mut impl Emit, [lo, hi, scale, bad]: [String; 4]) -> [String; 4] {
    let (min_hi, is_min_hi, is_min_lo, is_min) = (e.rd(), e.p(), e.p(), e.p());
    e.line(format!("mov.u64 {min_hi}, 0x8000000000000000;"));
    e.line(format!("setp.eq.u64 {is_min_hi}, {hi}, {min_hi};"));
    e.line(format!("setp.eq.u64 {is_min_lo}, {lo}, 0;"));
    e.line(format!("and.pred {is_min}, {is_min_hi}, {is_min_lo};"));
    let flag = e.r();
    e.line(format!("selp.u32 {flag}, 1, 0, {is_min};"));
    let out_bad = e.r();
    e.line(format!("or.b32 {out_bad}, {bad}, {flag};"));
    let (out_lo, out_hi) = (e.rd(), e.rd());
    e.line(format!("sub.cc.u64 {out_lo}, 0, {lo};"));
    e.line(format!("subc.u64 {out_hi}, 0, {hi};"));
    [out_lo, out_hi, scale, out_bad]
}

fn emit_from_int(e: &mut impl Emit, [lo, hi]: [String; 2]) -> [String; 4] {
    let (factor_lo, factor_hi) = (e.rd(), e.rd());
    e.line(format!("mov.u64 {factor_lo}, 100000000;"));
    e.line(format!("mov.u64 {factor_hi}, 0;"));
    let (out_lo, out_hi, temp) = (e.rd(), e.rd(), e.rd());
    e.line(format!("mul.lo.u64 {out_lo}, {lo}, {factor_lo};"));
    e.line(format!("mul.hi.u64 {out_hi}, {lo}, {factor_lo};"));
    e.line(format!("mul.lo.u64 {temp}, {lo}, {factor_hi};"));
    e.line(format!("add.u64 {out_hi}, {out_hi}, {temp};"));
    e.line(format!("mul.lo.u64 {temp}, {hi}, {factor_lo};"));
    e.line(format!("add.u64 {out_hi}, {out_hi}, {temp};"));
    let (scale, bad) = (e.r(), e.r());
    e.line(format!("mov.u32 {scale}, 8;"));
    e.line(format!("mov.u32 {bad}, 0;"));
    [out_lo, out_hi, scale, bad]
}

impl Emit for Asm {
    fn line(&mut self, text: impl AsRef<str>) {
        Asm::line(self, text);
    }

    fn rd(&mut self) -> String {
        Asm::rd(self)
    }

    fn r(&mut self) -> String {
        Asm::r(self)
    }

    fn p(&mut self) -> String {
        Asm::p(self)
    }
}

/// Emit the shared signed decimal negation into a kernel's registers.
pub(crate) fn emit_kernel_negate(
    printer: &mut KernelPrinter<'_>,
    parts: [String; 4],
) -> [String; 4] {
    emit_negate(&mut KernelEmit(printer), parts)
}

/// Emit the shared integer-to-decimal conversion into a kernel's registers.
pub(crate) fn emit_kernel_from_int(
    printer: &mut KernelPrinter<'_>,
    parts: [String; 2],
) -> [String; 4] {
    emit_from_int(&mut KernelEmit(printer), parts)
}

/// The greatest power of ten the carrier holds.
const MAX_POWER: u32 = 38;

/// The table of 10^0 to 10^38 as (low, high) 64-bit words, in `.const`.
pub(crate) const POW10: &str = "kir_dec_pow10";

/// A 128-bit value: two 64-bit registers.
#[derive(Clone)]
struct W {
    lo: String,
    hi: String,
}

/// A decimal in registers.
#[derive(Clone)]
struct D {
    v: W,
    scale: String,
    bad: String,
}

/// One function body under construction.
struct Asm {
    name: &'static str,
    body: String,
    rd: u32,
    r: u32,
    p: u32,
    labels: u32,
}

impl Asm {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            body: String::new(),
            rd: 0,
            r: 0,
            p: 0,
            labels: 0,
        }
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.body.push_str("    ");
        self.body.push_str(text.as_ref());
        self.body.push('\n');
    }

    fn rd(&mut self) -> String {
        self.rd += 1;
        format!("%rd{}", self.rd)
    }

    fn r(&mut self) -> String {
        self.r += 1;
        format!("%r{}", self.r)
    }

    fn p(&mut self) -> String {
        self.p += 1;
        format!("%p{}", self.p)
    }

    fn label(&mut self) -> String {
        self.labels += 1;
        format!("${}_{}", self.name, self.labels)
    }

    fn place(&mut self, label: &str) {
        self.body.push_str(label);
        self.body.push_str(":\n");
    }

    fn w(&mut self) -> W {
        W {
            lo: self.rd(),
            hi: self.rd(),
        }
    }

    // ---- constants and moves --------------------------------------------

    fn imm64(&mut self, value: u64) -> String {
        let out = self.rd();
        self.line(format!("mov.u64 {out}, {value:#x};"));
        out
    }

    fn imm32(&mut self, value: u32) -> String {
        let out = self.r();
        self.line(format!("mov.u32 {out}, {value};"));
        out
    }

    fn w_of(&mut self, hi: u64, lo: u64) -> W {
        W {
            lo: self.imm64(lo),
            hi: self.imm64(hi),
        }
    }

    /// `dst = src`, two moves.
    fn set(&mut self, dst: &W, src: &W) {
        self.line(format!("mov.u64 {}, {};", dst.lo, src.lo));
        self.line(format!("mov.u64 {}, {};", dst.hi, src.hi));
    }

    fn copy(&mut self, src: &W) -> W {
        let out = self.w();
        self.set(&out, src);
        out
    }

    // ---- 128-bit arithmetic ---------------------------------------------

    fn add(&mut self, a: &W, b: &W) -> W {
        let out = self.w();
        self.line(format!("add.cc.u64 {}, {}, {};", out.lo, a.lo, b.lo));
        self.line(format!("addc.u64 {}, {}, {};", out.hi, a.hi, b.hi));
        out
    }

    fn sub(&mut self, a: &W, b: &W) -> W {
        let out = self.w();
        self.line(format!("sub.cc.u64 {}, {}, {};", out.lo, a.lo, b.lo));
        self.line(format!("subc.u64 {}, {}, {};", out.hi, a.hi, b.hi));
        out
    }

    /// `a + 1`.
    fn succ(&mut self, a: &W) -> W {
        let out = self.w();
        self.line(format!("add.cc.u64 {}, {}, 1;", out.lo, a.lo));
        self.line(format!("addc.u64 {}, {}, 0;", out.hi, a.hi));
        out
    }

    /// `-a` (two's complement, wrapping).
    fn negate(&mut self, a: &W) -> W {
        let out = self.w();
        self.line(format!("sub.cc.u64 {}, 0, {};", out.lo, a.lo));
        self.line(format!("subc.u64 {}, 0, {};", out.hi, a.hi));
        out
    }

    /// The low 128 bits of `a * b`.
    fn mul_low(&mut self, a: &W, b: &W) -> W {
        let out = self.w();
        self.line(format!("mul.lo.u64 {}, {}, {};", out.lo, a.lo, b.lo));
        self.line(format!("mul.hi.u64 {}, {}, {};", out.hi, a.lo, b.lo));
        let t = self.rd();
        self.line(format!("mul.lo.u64 {t}, {}, {};", a.lo, b.hi));
        self.line(format!("add.u64 {0}, {0}, {t};", out.hi));
        self.line(format!("mul.lo.u64 {t}, {}, {};", a.hi, b.lo));
        self.line(format!("add.u64 {0}, {0}, {t};", out.hi));
        out
    }

    /// Exact unsigned `128 x 128 -> 256` product as four little-endian 64-bit words.
    fn mul_128x128_to_256(&mut self, a: &W, b: &W) -> [String; 4] {
        let (w0, w1, w2, w3) = (self.rd(), self.rd(), self.rd(), self.rd());
        let (t0, t1) = (self.rd(), self.rd());
        self.line(format!("mul.lo.u64 {w0}, {}, {};", a.lo, b.lo));
        self.line(format!("mul.hi.u64 {w1}, {}, {};", a.lo, b.lo));
        self.line(format!("mul.lo.u64 {w2}, {}, {};", a.hi, b.hi));
        self.line(format!("mul.hi.u64 {w3}, {}, {};", a.hi, b.hi));
        self.line(format!("mul.lo.u64 {t0}, {}, {};", a.lo, b.hi));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", a.lo, b.hi));
        self.line(format!("add.cc.u64 {w1}, {w1}, {t0};"));
        self.line(format!("addc.cc.u64 {w2}, {w2}, {t1};"));
        self.line(format!("addc.u64 {w3}, {w3}, 0;"));
        self.line(format!("mul.lo.u64 {t0}, {}, {};", a.hi, b.lo));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", a.hi, b.lo));
        self.line(format!("add.cc.u64 {w1}, {w1}, {t0};"));
        self.line(format!("addc.cc.u64 {w2}, {w2}, {t1};"));
        self.line(format!("addc.u64 {w3}, {w3}, 0;"));
        [w0, w1, w2, w3]
    }

    /// Unsigned `256 x 128` product truncated to 256 bits, plus a predicate that
    /// holds iff the exact product is `>= 2^254` (so its integer square root
    /// exceeds `i128::MAX`).
    fn mul_256x128_to_254(&mut self, p: &[String; 4], f: &W) -> ([String; 4], String) {
        let (w0, w1, w2, w3) = (self.rd(), self.rd(), self.rd(), self.rd());
        let (w4, w5) = (self.imm64(0), self.imm64(0));
        let (t0, t1) = (self.rd(), self.rd());
        // `p * f.lo`: start with non-overlapping `p[0]*f.lo` and `p[2]*f.lo`.
        self.line(format!("mul.lo.u64 {w0}, {}, {};", p[0], f.lo));
        self.line(format!("mul.hi.u64 {w1}, {}, {};", p[0], f.lo));
        self.line(format!("mul.lo.u64 {w2}, {}, {};", p[2], f.lo));
        self.line(format!("mul.hi.u64 {w3}, {}, {};", p[2], f.lo));
        self.line(format!("mul.lo.u64 {t0}, {}, {};", p[1], f.lo));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", p[1], f.lo));
        self.line(format!("add.cc.u64 {w1}, {w1}, {t0};"));
        self.line(format!("addc.cc.u64 {w2}, {w2}, {t1};"));
        self.line(format!("addc.cc.u64 {w3}, {w3}, 0;"));
        self.line(format!("addc.u64 {w4}, {w4}, 0;"));
        self.line(format!("mul.lo.u64 {t0}, {}, {};", p[3], f.lo));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", p[3], f.lo));
        self.line(format!("add.cc.u64 {w3}, {w3}, {t0};"));
        self.line(format!("addc.u64 {w4}, {w4}, {t1};"));
        // Add `(p[0] + p[1]*B + p[2]*B^2) * f.hi * B`.
        self.line(format!("mul.lo.u64 {t0}, {}, {};", p[0], f.hi));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", p[0], f.hi));
        self.line(format!("add.cc.u64 {w1}, {w1}, {t0};"));
        self.line(format!("addc.cc.u64 {w2}, {w2}, {t1};"));
        self.line(format!("addc.cc.u64 {w3}, {w3}, 0;"));
        self.line(format!("addc.cc.u64 {w4}, {w4}, 0;"));
        self.line(format!("addc.u64 {w5}, {w5}, 0;"));
        self.line(format!("mul.lo.u64 {t0}, {}, {};", p[1], f.hi));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", p[1], f.hi));
        self.line(format!("add.cc.u64 {w2}, {w2}, {t0};"));
        self.line(format!("addc.cc.u64 {w3}, {w3}, {t1};"));
        self.line(format!("addc.cc.u64 {w4}, {w4}, 0;"));
        self.line(format!("addc.u64 {w5}, {w5}, 0;"));
        self.line(format!("mul.lo.u64 {t0}, {}, {};", p[2], f.hi));
        self.line(format!("mul.hi.u64 {t1}, {}, {};", p[2], f.hi));
        self.line(format!("add.cc.u64 {w3}, {w3}, {t0};"));
        self.line(format!("addc.cc.u64 {w4}, {w4}, {t1};"));
        self.line(format!("addc.u64 {w5}, {w5}, 0;"));
        // Overflow iff any bit at or above 254 is set (including `p[3]*f.hi*B^4`).
        let (top2, hi_any) = (self.rd(), self.rd());
        self.line(format!("shr.u64 {top2}, {w3}, 62;"));
        self.line(format!("or.b64 {hi_any}, {w4}, {w5};"));
        self.line(format!("or.b64 {hi_any}, {hi_any}, {top2};"));
        let (over_a, p3_nz, f1_nz) = (self.p(), self.p(), self.p());
        self.line(format!("setp.ne.u64 {over_a}, {hi_any}, 0;"));
        self.line(format!("setp.ne.u64 {p3_nz}, {}, 0;", p[3]));
        self.line(format!("setp.ne.u64 {f1_nz}, {}, 0;", f.hi));
        let over_b = self.and(&p3_nz, &f1_nz);
        let over_254 = self.or(&over_a, &over_b);
        ([w0, w1, w2, w3], over_254)
    }

    /// Unsigned 256-bit restoring square root, returning `(root, rem, extra)`
    /// where `(extra, rem)` holds the exact remainder `N - root^2`.
    fn isqrt_u256_rem(&mut self, low: &W, high: &W) -> (W, W, String) {
        let lo = self.copy(low);
        let hi = self.copy(high);
        let rem = self.w_of(0, 0);
        let root = self.w_of(0, 0);
        let extra = self.imm64(0);
        let count = self.imm32(128);
        let label = self.label();
        self.place(&label);
        let bits = self.rd();
        let carry = self.rd();
        self.line(format!("shr.u64 {bits}, {}, 62;", hi.hi));
        for (upper, lower) in [(&hi.hi, &hi.lo), (&hi.lo, &lo.hi), (&lo.hi, &lo.lo)] {
            self.line(format!("shr.u64 {carry}, {lower}, 62;"));
            self.line(format!("shl.b64 {upper}, {upper}, 2;"));
            self.line(format!("or.b64 {upper}, {upper}, {carry};"));
        }
        self.line(format!("shl.b64 {}, {}, 2;", lo.lo, lo.lo));
        self.line(format!("shr.u64 {carry}, {}, 62;", rem.hi));
        self.line(format!("shl.b64 {extra}, {extra}, 2;"));
        self.line(format!("or.b64 {extra}, {extra}, {carry};"));
        self.line(format!("shr.u64 {carry}, {}, 62;", rem.lo));
        self.line(format!("shl.b64 {}, {}, 2;", rem.hi, rem.hi));
        self.line(format!("or.b64 {}, {}, {carry};", rem.hi, rem.hi));
        self.line(format!("shl.b64 {}, {}, 2;", rem.lo, rem.lo));
        self.line(format!("or.b64 {}, {}, {bits};", rem.lo, rem.lo));
        let trial = self.w();
        let trial_extra = self.rd();
        self.line(format!("shr.u64 {trial_extra}, {}, 62;", root.hi));
        self.line(format!("shr.u64 {carry}, {}, 62;", root.lo));
        self.line(format!("shl.b64 {}, {}, 2;", trial.hi, root.hi));
        self.line(format!("or.b64 {}, {}, {carry};", trial.hi, trial.hi));
        self.line(format!("shl.b64 {}, {}, 2;", trial.lo, root.lo));
        self.line(format!("or.b64 {}, {}, 1;", trial.lo, trial.lo));
        let lower_below = self.ult(&rem, &trial);
        let extra_less = self.p();
        let extra_equal = self.p();
        self.line(format!("setp.lt.u64 {extra_less}, {extra}, {trial_extra};"));
        self.line(format!(
            "setp.eq.u64 {extra_equal}, {extra}, {trial_extra};"
        ));
        let same_below = self.and(&extra_equal, &lower_below);
        let below = self.or(&extra_less, &same_below);
        let difference = self.sub(&rem, &trial);
        let next_rem = self.pick(&below, &rem, &difference);
        self.set(&rem, &next_rem);
        let borrow = self.rd();
        self.line(format!("selp.u64 {borrow}, 1, 0, {lower_below};"));
        let new_extra = self.rd();
        self.line(format!("sub.u64 {new_extra}, {extra}, {trial_extra};"));
        self.line(format!("sub.u64 {new_extra}, {new_extra}, {borrow};"));
        self.line(format!("selp.u64 {extra}, {extra}, {new_extra}, {below};"));
        self.line(format!("shr.u64 {carry}, {}, 63;", root.lo));
        self.line(format!("shl.b64 {}, {}, 1;", root.hi, root.hi));
        self.line(format!("or.b64 {}, {}, {carry};", root.hi, root.hi));
        self.line(format!("shl.b64 {}, {}, 1;", root.lo, root.lo));
        let bit = self.rd();
        self.line(format!("selp.u64 {bit}, 0, 1, {below};"));
        self.line(format!("or.b64 {}, {}, {bit};", root.lo, root.lo));
        self.line(format!("sub.u32 {count}, {count}, 1;"));
        let again = self.nonzero32(&count);
        self.line(format!("@{again} bra {label};"));
        (root, rem, extra)
    }

    // ---- predicates -------------------------------------------------------

    fn is_negative(&mut self, a: &W) -> String {
        let p = self.p();
        self.line(format!("setp.lt.s64 {p}, {}, 0;", a.hi));
        p
    }

    fn is_zero(&mut self, a: &W) -> String {
        let (lo, hi, p) = (self.p(), self.p(), self.p());
        self.line(format!("setp.eq.u64 {lo}, {}, 0;", a.lo));
        self.line(format!("setp.eq.u64 {hi}, {}, 0;", a.hi));
        self.line(format!("and.pred {p}, {lo}, {hi};"));
        p
    }

    fn equal(&mut self, a: &W, b: &W) -> String {
        let (lo, hi, p) = (self.p(), self.p(), self.p());
        self.line(format!("setp.eq.u64 {lo}, {}, {};", a.lo, b.lo));
        self.line(format!("setp.eq.u64 {hi}, {}, {};", a.hi, b.hi));
        self.line(format!("and.pred {p}, {lo}, {hi};"));
        p
    }

    /// `a < b` with the high words compared as `hi_type` (`u64` or `s64`).
    fn less(&mut self, a: &W, b: &W, hi_type: &str) -> String {
        let (below, same, lower, tail, p) = (self.p(), self.p(), self.p(), self.p(), self.p());
        self.line(format!("setp.lt.{hi_type} {below}, {}, {};", a.hi, b.hi));
        self.line(format!("setp.eq.u64 {same}, {}, {};", a.hi, b.hi));
        self.line(format!("setp.lt.u64 {lower}, {}, {};", a.lo, b.lo));
        self.line(format!("and.pred {tail}, {same}, {lower};"));
        self.line(format!("or.pred {p}, {below}, {tail};"));
        p
    }

    fn ult(&mut self, a: &W, b: &W) -> String {
        self.less(a, b, "u64")
    }

    fn slt(&mut self, a: &W, b: &W) -> String {
        self.less(a, b, "s64")
    }

    fn and(&mut self, a: &str, b: &str) -> String {
        let p = self.p();
        self.line(format!("and.pred {p}, {a}, {b};"));
        p
    }

    fn or(&mut self, a: &str, b: &str) -> String {
        let p = self.p();
        self.line(format!("or.pred {p}, {a}, {b};"));
        p
    }

    fn not(&mut self, a: &str) -> String {
        let p = self.p();
        self.line(format!("not.pred {p}, {a};"));
        p
    }

    fn xor(&mut self, a: &str, b: &str) -> String {
        let p = self.p();
        self.line(format!("xor.pred {p}, {a}, {b};"));
        p
    }

    /// `1` where `p` holds, else `0`, as a 32-bit word.
    fn flag(&mut self, p: &str) -> String {
        let out = self.r();
        self.line(format!("selp.u32 {out}, 1, 0, {p};"));
        out
    }

    fn nonzero32(&mut self, a: &str) -> String {
        let p = self.p();
        self.line(format!("setp.ne.u32 {p}, {a}, 0;"));
        p
    }

    // ---- selection ----------------------------------------------------------

    fn pick(&mut self, p: &str, a: &W, b: &W) -> W {
        let out = self.w();
        self.line(format!("selp.b64 {}, {}, {}, {p};", out.lo, a.lo, b.lo));
        self.line(format!("selp.b64 {}, {}, {}, {p};", out.hi, a.hi, b.hi));
        out
    }

    fn pick32(&mut self, p: &str, a: &str, b: &str) -> String {
        let out = self.r();
        self.line(format!("selp.b32 {out}, {a}, {b}, {p};"));
        out
    }

    /// The magnitude of a signed value as an unsigned one, and whether it was
    /// negative. `i128::MIN` has the magnitude 2^127.
    fn magnitude(&mut self, a: &W) -> (W, String) {
        let negative = self.is_negative(a);
        let flipped = self.negate(a);
        (self.pick(&negative, &flipped, a), negative)
    }

    // ---- the carrier ----------------------------------------------------------

    /// 10^`k` for `k` in 0 to 38, from the `.const` table.
    fn pow10(&mut self, k: &str) -> W {
        let (base, addr) = (self.rd(), self.rd());
        self.line(format!("mov.u64 {base}, {POW10};"));
        self.line(format!("mad.wide.u32 {addr}, {k}, 16, {base};"));
        let out = self.w();
        self.line(format!("ld.const.u64 {}, [{addr}];", out.lo));
        self.line(format!("ld.const.u64 {}, [{addr}+8];", out.hi));
        out
    }

    /// The signed product and whether it left 128 bits. The value of an
    /// overflowing product is unspecified.
    fn mul_checked(&mut self, a: &W, b: &W) -> (W, String) {
        let (ma, na) = self.magnitude(a);
        let (mb, nb) = self.magnitude(b);
        let negative = self.xor(&na, &nb);
        let p00lo = self.rd();
        let p00hi = self.rd();
        let (p01lo, p01hi, p10lo, p10hi) = (self.rd(), self.rd(), self.rd(), self.rd());
        self.line(format!("mul.lo.u64 {p00lo}, {}, {};", ma.lo, mb.lo));
        self.line(format!("mul.hi.u64 {p00hi}, {}, {};", ma.lo, mb.lo));
        self.line(format!("mul.lo.u64 {p01lo}, {}, {};", ma.lo, mb.hi));
        self.line(format!("mul.hi.u64 {p01hi}, {}, {};", ma.lo, mb.hi));
        self.line(format!("mul.lo.u64 {p10lo}, {}, {};", ma.hi, mb.lo));
        self.line(format!("mul.hi.u64 {p10hi}, {}, {};", ma.hi, mb.lo));
        // The high word of the magnitude and what leaves it.
        let (sum1, sum2) = (self.rd(), self.rd());
        self.line(format!("add.u64 {sum1}, {p00hi}, {p01lo};"));
        self.line(format!("add.u64 {sum2}, {sum1}, {p10lo};"));
        let (c1, c2) = (self.p(), self.p());
        self.line(format!("setp.lt.u64 {c1}, {sum1}, {p00hi};"));
        self.line(format!("setp.lt.u64 {c2}, {sum2}, {sum1};"));
        let (ah, bh, t1, t2) = (self.p(), self.p(), self.p(), self.p());
        self.line(format!("setp.ne.u64 {ah}, {}, 0;", ma.hi));
        self.line(format!("setp.ne.u64 {bh}, {}, 0;", mb.hi));
        self.line(format!("setp.ne.u64 {t1}, {p01hi}, 0;"));
        self.line(format!("setp.ne.u64 {t2}, {p10hi}, 0;"));
        let both = self.and(&ah, &bh);
        let mut over = self.or(&both, &t1);
        over = self.or(&over, &t2);
        over = self.or(&over, &c1);
        over = self.or(&over, &c2);
        // The magnitude must fit a signed value: below 2^127, or exactly 2^127
        // when the product is negative.
        let top = self.imm64(1 << 63);
        let (below, at, low_zero) = (self.p(), self.p(), self.p());
        self.line(format!("setp.lt.u64 {below}, {sum2}, {top};"));
        self.line(format!("setp.eq.u64 {at}, {sum2}, {top};"));
        self.line(format!("setp.eq.u64 {low_zero}, {p00lo}, 0;"));
        let edge = self.and(&at, &low_zero);
        let edge = self.and(&edge, &negative);
        let fits = self.or(&below, &edge);
        let misfit = self.not(&fits);
        let over = self.or(&over, &misfit);
        let magnitude = W {
            lo: p00lo,
            hi: sum2,
        };
        let flipped = self.negate(&magnitude);
        (self.pick(&negative, &flipped, &magnitude), over)
    }

    /// `a` times 10^`k`, the scale raised by `k`. A factor past the carrier,
    /// or a product that leaves it, is `bad`; zero stays zero at any scale. A
    /// scale that leaves `u32` is `bad` too.
    fn mulk(&mut self, a: &D, k: &str) -> D {
        let scale = self.r();
        self.line(format!("add.u32 {scale}, {}, {k};", a.scale));
        let wrapped = self.p();
        self.line(format!("setp.lt.u32 {wrapped}, {scale}, {k};"));
        let big = self.p();
        self.line(format!("setp.gt.u32 {big}, {k}, {MAX_POWER};"));
        let kk = self.pick32(&big, "0", k);
        let factor = self.pow10(&kk);
        let (value, over) = self.mul_checked(&a.v, &factor);
        let zero = self.is_zero(&a.v);
        let nonzero = self.not(&zero);
        let unreachable = self.and(&big, &nonzero);
        let fail = self.or(&unreachable, &over);
        let fail = self.or(&fail, &wrapped);
        let failed = self.flag(&fail);
        let bad = self.r();
        self.line(format!("or.b32 {bad}, {}, {failed};", a.bad));
        D {
            v: value,
            scale,
            bad,
        }
    }

    /// The unsigned magnitude's last decimal digit using the reciprocal of ten.
    fn mod10(&mut self, a: &W) -> String {
        let reciprocal = self.imm64(0xCCCC_CCCC_CCCC_CCCD);
        let (ql, rl, qh, rh, t) = (self.rd(), self.rd(), self.rd(), self.rd(), self.rd());
        self.line(format!("mul.hi.u64 {ql}, {}, {reciprocal};", a.lo));
        self.line(format!("shr.u64 {ql}, {ql}, 3;"));
        self.line(format!("mul.lo.u64 {rl}, {ql}, 10;"));
        self.line(format!("sub.u64 {rl}, {}, {rl};", a.lo));
        self.line(format!("mul.hi.u64 {qh}, {}, {reciprocal};", a.hi));
        self.line(format!("shr.u64 {qh}, {qh}, 3;"));
        self.line(format!("mul.lo.u64 {rh}, {qh}, 10;"));
        self.line(format!("sub.u64 {rh}, {}, {rh};", a.hi));
        self.line(format!("mul.lo.u64 {t}, {rh}, 6;"));
        self.line(format!("add.u64 {t}, {t}, {rl};"));
        for subtract in [40u64, 20, 10] {
            let at_least = self.p();
            self.line(format!("setp.ge.u64 {at_least}, {t}, {subtract};"));
            let skip = self.label();
            self.line(format!("@!{at_least} bra {skip};"));
            self.line(format!("sub.u64 {t}, {t}, {subtract};"));
            self.place(&skip);
        }
        t
    }

    /// Strip trailing decimal zeros while the scale is above 8; a bad value
    /// and a scale up to 8 are returned as they are.
    fn normalize(&mut self, a: &D) -> D {
        let out = D {
            v: self.copy(&a.v),
            scale: self.r(),
            bad: self.r(),
        };
        self.line(format!("mov.u32 {}, {};", out.scale, a.scale));
        self.line(format!("mov.u32 {}, {};", out.bad, a.bad));
        let (is_bad, low) = (self.nonzero32(&a.bad), self.p());
        self.line(format!("setp.le.u32 {low}, {}, 8;", a.scale));
        let keep = self.or(&is_bad, &low);
        let (head, done, nonzero) = (self.label(), self.label(), self.label());
        let slow = self.label();
        self.line(format!("@{keep} bra {done};"));
        let zero = self.is_zero(&a.v);
        self.line(format!("@!{zero} bra {nonzero};"));
        self.line(format!("mov.u64 {}, 0;", out.v.lo));
        self.line(format!("mov.u64 {}, 0;", out.v.hi));
        self.line(format!("mov.u32 {}, 8;", out.scale));
        self.line(format!("bra {done};"));
        self.place(&nonzero);

        // Work with the magnitude for both the one-word ladder and reciprocal
        // residue test. The original signed value remains available to slow ÷10.
        let (magnitude, negative) = self.magnitude(&a.v);
        let hi_zero = self.p();
        let scale_small = self.p();
        let fast = self.p();
        self.line(format!("setp.eq.u64 {hi_zero}, {}, 0;", magnitude.hi));
        self.line(format!("setp.le.u32 {scale_small}, {}, 16;", a.scale));
        self.line(format!("and.pred {fast}, {hi_zero}, {scale_small};"));
        self.line(format!("@!{fast} bra {slow};"));
        for (digits, inverse, limit) in [
            (8u32, 0xC767_074B_22E9_0E21u64, 47_223_664_828_696u64),
            (4, 0xD288_CE70_3AFB_7E91, 29_514_790_517_935_282),
            (2, 0x8F5C_28F5_C28F_5C29, 737_869_762_948_382_064),
            (1, 0xCCCC_CCCC_CCCC_CCCD, 3_689_348_814_741_910_323),
        ] {
            let (enough_scale, low_bits_zero, eligible) = (self.p(), self.p(), self.p());
            self.line(format!(
                "setp.ge.u32 {enough_scale}, {}, {};",
                out.scale,
                8 + digits
            ));
            let masked = self.rd();
            self.line(format!(
                "and.b64 {masked}, {}, {:#x};",
                magnitude.lo,
                (1u64 << digits) - 1
            ));
            self.line(format!("setp.eq.u64 {low_bits_zero}, {masked}, 0;"));
            self.line(format!(
                "and.pred {eligible}, {enough_scale}, {low_bits_zero};"
            ));
            let skip = self.label();
            self.line(format!("@!{eligible} bra {skip};"));
            let (shifted, inverse_reg, quotient) = (self.rd(), self.imm64(inverse), self.rd());
            self.line(format!("shr.u64 {shifted}, {}, {digits};", magnitude.lo));
            self.line(format!("mul.lo.u64 {quotient}, {shifted}, {inverse_reg};"));
            let fits = self.p();
            self.line(format!("setp.le.u64 {fits}, {quotient}, {limit};"));
            self.line(format!("@!{fits} bra {skip};"));
            self.line(format!("mov.u64 {}, {quotient};", magnitude.lo));
            self.line(format!("sub.u32 {}, {}, {digits};", out.scale, out.scale));
            self.place(&skip);
        }
        let flipped = self.negate(&magnitude);
        let normalized = self.pick(&negative, &flipped, &magnitude);
        self.set(&out.v, &normalized);
        self.line(format!("bra {done};"));

        self.place(&slow);
        self.place(&head);
        let above = self.p();
        self.line(format!("setp.gt.u32 {above}, {}, 8;", out.scale));
        self.line(format!("@!{above} bra {done};"));
        let (loop_magnitude, _) = self.magnitude(&out.v);
        let residue_value = self.mod10(&loop_magnitude);
        let residue = self.p();
        self.line(format!("setp.ne.u64 {residue}, {residue_value}, 0;"));
        self.line(format!("@{residue} bra {done};"));
        // An exact division by ten: halve (arithmetic), then multiply by the
        // inverse of five modulo 2^128, which is exact for a multiple of five.
        let half = self.w();
        let carry = self.rd();
        self.line(format!("shr.u64 {}, {}, 1;", half.lo, out.v.lo));
        self.line(format!("shl.b64 {carry}, {}, 63;", out.v.hi));
        self.line(format!("or.b64 {0}, {0}, {carry};", half.lo));
        self.line(format!("shr.s64 {}, {}, 1;", half.hi, out.v.hi));
        let inverse = self.w_of(0xCCCC_CCCC_CCCC_CCCC, 0xCCCC_CCCC_CCCC_CCCD);
        let quotient = self.mul_low(&half, &inverse);
        self.set(&out.v, &quotient);
        self.line(format!("sub.u32 {0}, {0}, 1;", out.scale));
        self.line(format!("bra {head};"));
        self.place(&done);
        out
    }

    /// The four 32-bit limbs of `w`, low first, each in a 64-bit register held
    /// to 32 bits so a product of two limbs fits one 64-bit register.
    fn limbs(&mut self, w: &W) -> [String; 4] {
        let (l0, l1, l2, l3, t) = (self.rd(), self.rd(), self.rd(), self.rd(), self.rd());
        self.line(format!("and.b64 {l0}, {}, 0xffffffff;", w.lo));
        self.line(format!("shr.u64 {t}, {}, 32;", w.lo));
        self.line(format!("and.b64 {l1}, {t}, 0xffffffff;"));
        self.line(format!("and.b64 {l2}, {}, 0xffffffff;", w.hi));
        self.line(format!("shr.u64 {l3}, {}, 32;", w.hi));
        [l0, l1, l2, l3]
    }

    /// The 128-bit value of four 32-bit limbs, low first.
    fn pack(&mut self, limbs: &[String]) -> W {
        let out = self.w();
        let (low, high) = (self.rd(), self.rd());
        self.line(format!("shl.b64 {low}, {}, 32;", limbs[1]));
        self.line(format!("or.b64 {}, {}, {low};", out.lo, limbs[0]));
        self.line(format!("shl.b64 {high}, {}, 32;", limbs[3]));
        self.line(format!("or.b64 {}, {}, {high};", out.hi, limbs[2]));
        out
    }

    /// The unsigned quotient and remainder of `n / d` where the divisor fits
    /// one 32-bit limb: one 64-bit divide per quotient limb from the top.
    fn wordwise(&mut self, u: &[String; 4], v0: &str) -> (W, W) {
        let mut quotient = Vec::with_capacity(4);
        let remainder = self.imm64(0);
        for i in (0..4).rev() {
            let (cur, q, t) = (self.rd(), self.rd(), self.rd());
            self.line(format!("shl.b64 {cur}, {remainder}, 32;"));
            self.line(format!("or.b64 {cur}, {cur}, {};", u[i]));
            self.line(format!("div.u64 {q}, {cur}, {v0};"));
            self.line(format!("mul.lo.u64 {t}, {q}, {v0};"));
            self.line(format!("sub.u64 {remainder}, {cur}, {t};"));
            let limb = self.rd();
            self.line(format!("and.b64 {limb}, {q}, 0xffffffff;"));
            quotient.push(limb);
        }
        quotient.reverse();
        let high = self.imm64(0);
        (
            self.pack(&quotient),
            W {
                lo: remainder,
                hi: high,
            },
        )
    }

    /// The unsigned quotient and remainder of `n / d` by Knuth's algorithm D
    /// over 32-bit limbs, for a divisor of `vn` (2 to 4) limbs: the top limb is
    /// shifted to its high bit, each quotient limb is estimated from two
    /// dividend limbs with at most two corrections, and the un-shifted low
    /// limbs are the remainder.
    fn knuth(&mut self, n: &[String; 4], d: &[String; 4], vn: usize) -> (W, W) {
        let mut u = Vec::with_capacity(5);
        for limb in n {
            let out = self.rd();
            self.line(format!("mov.u64 {out}, {limb};"));
            u.push(out);
        }
        u.push(self.imm64(0));
        let mut v = Vec::with_capacity(4);
        for limb in d {
            let out = self.rd();
            self.line(format!("mov.u64 {out}, {limb};"));
            v.push(out);
        }
        // D1: normalise so the divisor's top limb has its high bit set. A shift
        // of 32 would be undefined, so a top limb already there is not shifted.
        let shift = self.r();
        self.line(format!("clz.b64 {shift}, {};", v[vn - 1]));
        self.line(format!("sub.u32 {shift}, {shift}, 32;"));
        let back = self.r();
        self.line(format!("sub.u32 {back}, 32, {shift};"));
        let unshifted = self.label();
        let none = self.p();
        self.line(format!("setp.eq.u32 {none}, {shift}, 0;"));
        self.line(format!("@{none} bra {unshifted};"));
        // Each limb stays 32 bits: the bits a shift moves above the word belong
        // to the next limb, where they are already put by the second half.
        for i in (1..vn).rev() {
            let (high, low) = (self.rd(), self.rd());
            self.line(format!("shl.b64 {high}, {}, {shift};", v[i]));
            self.line(format!("and.b64 {high}, {high}, 0xffffffff;"));
            self.line(format!("shr.u64 {low}, {}, {back};", v[i - 1]));
            self.line(format!("or.b64 {}, {high}, {low};", v[i]));
        }
        self.line(format!("shl.b64 {}, {}, {shift};", v[0], v[0]));
        self.line(format!("and.b64 {}, {}, 0xffffffff;", v[0], v[0]));
        let top = self.rd();
        self.line(format!("shr.u64 {top}, {}, {back};", u[3]));
        self.line(format!("mov.u64 {}, {top};", u[4]));
        for i in (1..4).rev() {
            let (high, low) = (self.rd(), self.rd());
            self.line(format!("shl.b64 {high}, {}, {shift};", u[i]));
            self.line(format!("and.b64 {high}, {high}, 0xffffffff;"));
            self.line(format!("shr.u64 {low}, {}, {back};", u[i - 1]));
            self.line(format!("or.b64 {}, {high}, {low};", u[i]));
        }
        self.line(format!("shl.b64 {}, {}, {shift};", u[0], u[0]));
        self.line(format!("and.b64 {}, {}, 0xffffffff;", u[0], u[0]));
        self.place(&unshifted);

        let mut quotient = Vec::with_capacity(4);
        for _ in 0..4 {
            quotient.push(self.imm64(0));
        }
        for j in (0..=(4 - vn)).rev() {
            // D3: the quotient limb from the top two limbs, then at most two
            // corrections (or an overflowing remainder, which settles it).
            let (num, qhat, t, rhat) = (self.rd(), self.rd(), self.rd(), self.rd());
            self.line(format!("shl.b64 {num}, {}, 32;", u[j + vn]));
            self.line(format!("or.b64 {num}, {num}, {};", u[j + vn - 1]));
            self.line(format!("div.u64 {qhat}, {num}, {};", v[vn - 1]));
            self.line(format!("mul.lo.u64 {t}, {qhat}, {};", v[vn - 1]));
            self.line(format!("sub.u64 {rhat}, {num}, {t};"));
            let settled = self.label();
            for round in 0..3 {
                let (fits, product, window) = (self.p(), self.rd(), self.rd());
                self.line(format!("setp.lt.u64 {fits}, {qhat}, 0x100000000;"));
                self.line(format!("mul.lo.u64 {product}, {qhat}, {};", v[vn - 2]));
                self.line(format!("shl.b64 {window}, {rhat}, 32;"));
                self.line(format!("or.b64 {window}, {window}, {};", u[j + vn - 2]));
                let enough = self.p();
                self.line(format!("setp.le.u64 {enough}, {product}, {window};"));
                let ok = self.and(&fits, &enough);
                self.line(format!("@{ok} bra {settled};"));
                if round == 2 {
                    break;
                }
                self.line(format!("sub.u64 {qhat}, {qhat}, 1;"));
                self.line(format!("add.u64 {rhat}, {rhat}, {};", v[vn - 1]));
                let over = self.p();
                self.line(format!("setp.ge.u64 {over}, {rhat}, 0x100000000;"));
                self.line(format!("@{over} bra {settled};"));
            }
            self.place(&settled);
            // D4: subtract `qhat` times the divisor from the window, one limb
            // at a time, the borrow a predicate so a wrapped difference keeps
            // its low limb.
            let carry = self.imm64(0);
            let borrow = self.imm64(0);
            for i in 0..vn {
                let (product, subtr, diff, down) = (self.rd(), self.rd(), self.rd(), self.p());
                self.line(format!("mul.lo.u64 {product}, {qhat}, {};", v[i]));
                self.line(format!("add.u64 {product}, {product}, {carry};"));
                self.line(format!("shr.u64 {carry}, {product}, 32;"));
                self.line(format!("and.b64 {subtr}, {product}, 0xffffffff;"));
                self.line(format!("add.u64 {subtr}, {subtr}, {borrow};"));
                self.line(format!("sub.u64 {diff}, {}, {subtr};", u[i + j]));
                self.line(format!("setp.lt.u64 {down}, {}, {subtr};", u[i + j]));
                self.line(format!("and.b64 {}, {diff}, 0xffffffff;", u[i + j]));
                self.line(format!("selp.u64 {borrow}, 1, 0, {down};"));
            }
            let (subtr, diff, down) = (self.rd(), self.rd(), self.p());
            self.line(format!("add.u64 {subtr}, {carry}, {borrow};"));
            self.line(format!("sub.u64 {diff}, {}, {subtr};", u[j + vn]));
            self.line(format!("setp.lt.u64 {down}, {}, {subtr};", u[j + vn]));
            self.line(format!("and.b64 {}, {diff}, 0xffffffff;", u[j + vn]));
            self.line(format!("selp.u64 {borrow}, 1, 0, {down};"));
            // D6: the estimate overshot by one; add the divisor back.
            let kept = self.label();
            let none = self.p();
            self.line(format!("setp.eq.u64 {none}, {borrow}, 0;"));
            self.line(format!("@{none} bra {kept};"));
            self.line(format!("sub.u64 {qhat}, {qhat}, 1;"));
            let back_carry = self.imm64(0);
            for i in 0..vn {
                let (sum, carry_out) = (self.rd(), self.rd());
                self.line(format!("add.u64 {sum}, {}, {};", u[i + j], v[i]));
                self.line(format!("add.u64 {sum}, {sum}, {back_carry};"));
                self.line(format!("and.b64 {}, {sum}, 0xffffffff;", u[i + j]));
                self.line(format!("shr.u64 {carry_out}, {sum}, 32;"));
                self.line(format!("mov.u64 {back_carry}, {carry_out};"));
            }
            let sum = self.rd();
            self.line(format!("add.u64 {sum}, {}, {back_carry};", u[j + vn]));
            self.line(format!("and.b64 {}, {sum}, 0xffffffff;", u[j + vn]));
            self.place(&kept);
            self.line(format!("and.b64 {}, {qhat}, 0xffffffff;", quotient[j]));
        }
        // The remainder is the un-normalised low limbs of the dividend.
        let mut rest = Vec::with_capacity(4);
        for _ in 0..4 {
            rest.push(self.rd());
        }
        for limb in rest.iter().skip(vn) {
            self.line(format!("mov.u64 {limb}, 0;"));
        }
        let plain = self.label();
        let none = self.p();
        self.line(format!("setp.eq.u32 {none}, {shift}, 0;"));
        self.line(format!("@{none} bra {plain};"));
        for i in 0..vn {
            let shifted = self.rd();
            self.line(format!("shr.u64 {shifted}, {}, {shift};", u[i]));
            if i + 1 < vn {
                let high = self.rd();
                self.line(format!("shl.b64 {high}, {}, {back};", u[i + 1]));
                self.line(format!("or.b64 {shifted}, {shifted}, {high};"));
            }
            self.line(format!("and.b64 {}, {shifted}, 0xffffffff;", rest[i]));
        }
        let start = self.label();
        self.line(format!("bra {start};"));
        self.place(&plain);
        for i in 0..vn {
            self.line(format!("mov.u64 {}, {};", rest[i], u[i]));
        }
        self.place(&start);
        (self.pack(&quotient), self.pack(&rest))
    }

    /// The unsigned quotient and remainder of `n / 10^k` for `k` at or below
    /// 38: none for 0, a reciprocal `mul.hi.u64` per limb for 1 to 9, and
    /// [`Asm::knuth`] against the power table above.
    fn udiv_pow10(&mut self, n: &W, k: &str) -> (W, W) {
        // floor(2^64 / 10^k) for k in 1 to 9, the divisors that fit one limb.
        const RECIPROCAL: [u64; 10] = [
            0,
            1_844_674_407_370_955_161,
            184_467_440_737_095_516,
            18_446_744_073_709_551,
            1_844_674_407_370_955,
            184_467_440_737_095,
            18_446_744_073_709,
            1_844_674_407_370,
            184_467_440_737,
            18_446_744_073,
        ];
        let quotient = self.w();
        let remainder = self.w();
        let done = self.label();
        let none = self.p();
        self.line(format!("setp.eq.u32 {none}, {k}, 0;"));
        let identity = self.label();
        self.line(format!("@{none} bra {identity};"));
        let mut small = Vec::new();
        for power in 1..=9u32 {
            let label = self.label();
            let at = self.p();
            self.line(format!("setp.eq.u32 {at}, {k}, {power};"));
            self.line(format!("@{at} bra {label};"));
            small.push((power, label));
        }
        let divisor = self.pow10(k);
        let (q, r) = self.udivmod(n, &divisor);
        self.set(&quotient, &q);
        self.set(&remainder, &r);
        self.line(format!("bra {done};"));
        self.place(&identity);
        self.set(&quotient, n);
        let zero = self.w_of(0, 0);
        self.set(&remainder, &zero);
        self.line(format!("bra {done};"));
        for (power, label) in small {
            self.place(&label);
            let (q, r) = self.small(n, 10u64.pow(power), RECIPROCAL[power as usize]);
            self.set(&quotient, &q);
            self.set(&remainder, &r);
            self.line(format!("bra {done};"));
        }
        self.place(&done);
        (quotient, remainder)
    }

    /// The unsigned quotient and remainder of `n / d` for a divisor below
    /// 2^32, four limbs from the top: `reciprocal` is floor(2^64 / d), so
    /// `mul.hi.u64` gives each quotient limb one low and one correction makes
    /// it exact.
    fn small(&mut self, n: &W, d: u64, reciprocal: u64) -> (W, W) {
        let words = self.limbs(n);
        let (divisor, inverse) = (self.imm64(d), self.imm64(reciprocal));
        let mut quotient = Vec::with_capacity(4);
        let remainder = self.imm64(0);
        for i in (0..4).rev() {
            let (cur, q, t) = (self.rd(), self.rd(), self.rd());
            self.line(format!("shl.b64 {cur}, {remainder}, 32;"));
            self.line(format!("or.b64 {cur}, {cur}, {};", words[i]));
            self.line(format!("mul.hi.u64 {q}, {cur}, {inverse};"));
            self.line(format!("mul.lo.u64 {t}, {q}, {divisor};"));
            self.line(format!("sub.u64 {remainder}, {cur}, {t};"));
            let over = self.p();
            let exact = self.label();
            self.line(format!("setp.ge.u64 {over}, {remainder}, {divisor};"));
            self.line(format!("@!{over} bra {exact};"));
            self.line(format!("add.u64 {q}, {q}, 1;"));
            self.line(format!("sub.u64 {remainder}, {remainder}, {divisor};"));
            self.place(&exact);
            let limb = self.rd();
            self.line(format!("and.b64 {limb}, {q}, 0xffffffff;"));
            quotient.push(limb);
        }
        quotient.reverse();
        let high = self.imm64(0);
        (
            self.pack(&quotient),
            W {
                lo: remainder,
                hi: high,
            },
        )
    }

    /// The unsigned quotient and remainder of `n / d`, by Knuth's algorithm D.
    /// A zero divisor gives a quotient and remainder of zero.
    fn udivmod(&mut self, n: &W, d: &W) -> (W, W) {
        let quotient = self.w();
        let remainder = self.w();
        let zero = self.w_of(0, 0);
        self.set(&quotient, &zero);
        self.set(&remainder, &zero);
        let done = self.label();
        // A divide by zero would fault, and `divide` has already flagged it.
        let div_zero = self.is_zero(d);
        self.line(format!("@{div_zero} bra {done};"));
        let u = self.limbs(n);
        let v = self.limbs(d);
        let under = self.label();
        let below = self.ult(n, d);
        self.line(format!("@{below} bra {under};"));
        let mut bodies = Vec::new();
        for vn in (2..=4).rev() {
            let at = self.p();
            self.line(format!("setp.ne.u64 {at}, {}, 0;", v[vn - 1]));
            let label = self.label();
            self.line(format!("@{at} bra {label};"));
            bodies.push((vn, label));
        }
        // Only the lowest limb is set: there is no second limb to estimate
        // from, so the divisor divides the dividend word by word.
        let one_limb = self.label();
        self.line(format!("bra {one_limb};"));
        self.place(&under);
        self.set(&remainder, n);
        self.line(format!("bra {done};"));
        self.place(&one_limb);
        let (q, r) = self.wordwise(&u, &v[0]);
        self.set(&quotient, &q);
        self.set(&remainder, &r);
        self.line(format!("bra {done};"));
        for (vn, label) in bodies {
            self.place(&label);
            let (q, r) = self.knuth(&u, &v, vn);
            self.set(&quotient, &q);
            self.set(&remainder, &r);
            self.line(format!("bra {done};"));
        }
        self.place(&done);
        (quotient, remainder)
    }

    /// The quotient of two magnitudes (`q`, remainder `r`, divisor `d`)
    /// rounded half-even, as a signed value, and whether it fits 128 bits.
    fn round_half_even(&mut self, negative: &str, q: &W, r: &W, d: &W) -> (W, String) {
        let rest = self.sub(d, r);
        let remainder = self.is_zero(r);
        let some = self.not(&remainder);
        let above = self.ult(&rest, r);
        let tie = self.equal(r, &rest);
        let (bit, odd) = (self.rd(), self.p());
        self.line(format!("and.b64 {bit}, {}, 1;", q.lo));
        self.line(format!("setp.ne.u64 {odd}, {bit}, 0;"));
        let tie_odd = self.and(&tie, &odd);
        let up = self.or(&above, &tie_odd);
        let round = self.and(&some, &up);
        let next = self.succ(q);
        let rounded = self.pick(&round, &next, q);
        let limit = self.w_of(1 << 63, 0);
        let past = self.ult(&limit, &rounded);
        let neg_fits = self.not(&past);
        let pos_fits = self.ult(&rounded, &limit);
        let positive = self.not(negative);
        let a = self.and(negative, &neg_fits);
        let b = self.and(&positive, &pos_fits);
        let fits = self.or(&a, &b);
        let flipped = self.negate(&rounded);
        (self.pick(negative, &flipped, &rounded), fits)
    }

    // ---- function frames ------------------------------------------------------

    fn load(&mut self, param: &str) -> D {
        let d = D {
            v: self.w(),
            scale: self.r(),
            bad: self.r(),
        };
        self.line(format!("ld.param.b64 {}, [{param}];", d.v.lo));
        self.line(format!("ld.param.b64 {}, [{param}+8];", d.v.hi));
        self.line(format!("ld.param.b32 {}, [{param}+16];", d.scale));
        self.line(format!("ld.param.b32 {}, [{param}+20];", d.bad));
        d
    }

    fn ret(&mut self, d: &D) {
        self.line(format!("st.param.b64 [ret], {};", d.v.lo));
        self.line(format!("st.param.b64 [ret+8], {};", d.v.hi));
        self.line(format!("st.param.b32 [ret+16], {};", d.scale));
        self.line(format!("st.param.b32 [ret+20], {};", d.bad));
        self.line("ret;");
    }

    /// `fail ? bad(0, scale) : ok`.
    fn or_bad(&mut self, fail: &str, scale: &str, ok: &D) -> D {
        let zero = self.w_of(0, 0);
        let one = self.imm32(1);
        D {
            v: self.pick(fail, &zero, &ok.v),
            scale: self.pick32(fail, scale, &ok.scale),
            bad: self.pick32(fail, &one, &ok.bad),
        }
    }

    fn finish(self, params: &[&str], returns: &str) -> String {
        let mut text = format!(".func (\n    {returns}\n) {}(\n", self.name);
        text.push_str(
            &params
                .iter()
                .map(|p| format!("    {p}"))
                .collect::<Vec<_>>()
                .join(",\n"),
        );
        text.push_str("\n)\n{\n");
        for (decl, prefix, count) in [
            (".b64", "%rd", self.rd),
            (".b32", "%r", self.r),
            (".pred", "%p", self.p),
        ] {
            if count > 0 {
                let _ = writeln!(text, "    .reg {decl} {prefix}<{}>;", count + 1);
            }
        }
        text.push_str(&self.body);
        text.push_str("}\n");
        text
    }
}

const DEC_PARAM: &str = ".param .align 8 .b8";

fn dec_param(name: &str) -> String {
    format!("{DEC_PARAM} {name}[24]")
}

fn dec_return() -> String {
    dec_param("ret")
}

/// `add` and `sub`: align both sides to the larger scale (exactly) and combine.
fn add_or_sub(subtract: bool) -> String {
    let name = if subtract {
        "kir_dec_sub"
    } else {
        "kir_dec_add"
    };
    let mut f = Asm::new(name);
    let (a, b) = (f.load("a"), f.load("b"));
    let larger = f.p();
    f.line(format!("setp.gt.u32 {larger}, {}, {};", a.scale, b.scale));
    let scale = f.pick32(&larger, &a.scale, &b.scale);
    let (ka, kb) = (f.r(), f.r());
    f.line(format!("sub.u32 {ka}, {scale}, {};", a.scale));
    f.line(format!("sub.u32 {kb}, {scale}, {};", b.scale));
    let (x, y) = (f.mulk(&a, &ka), f.mulk(&b, &kb));
    let result = if subtract {
        f.sub(&x.v, &y.v)
    } else {
        f.add(&x.v, &y.v)
    };
    // Signed overflow from the sign words.
    let (t1, t2, t3, overflow) = (f.rd(), f.rd(), f.rd(), f.p());
    if subtract {
        f.line(format!("xor.b64 {t1}, {}, {};", x.v.hi, y.v.hi));
        f.line(format!("xor.b64 {t2}, {}, {};", x.v.hi, result.hi));
    } else {
        f.line(format!("xor.b64 {t1}, {}, {};", x.v.hi, result.hi));
        f.line(format!("xor.b64 {t2}, {}, {};", y.v.hi, result.hi));
    }
    f.line(format!("and.b64 {t3}, {t1}, {t2};"));
    f.line(format!("setp.lt.s64 {overflow}, {t3}, 0;"));
    let carried = f.r();
    f.line(format!("or.b32 {carried}, {}, {};", a.bad, b.bad));
    f.line(format!("or.b32 {carried}, {carried}, {};", x.bad));
    f.line(format!("or.b32 {carried}, {carried}, {};", y.bad));
    let carried = f.nonzero32(&carried);
    let fail = f.or(&carried, &overflow);
    let clear = f.imm32(0);
    let ok = f.normalize(&D {
        v: result,
        scale: scale.clone(),
        bad: clear,
    });
    let out = f.or_bad(&fail, &scale, &ok);
    f.ret(&out);
    f.finish(&[&dec_param("a"), &dec_param("b")], &dec_return())
}

fn multiply() -> String {
    let mut f = Asm::new("kir_dec_mul");
    let (a, b) = (f.load("a"), f.load("b"));
    let scale = f.r();
    f.line(format!("add.u32 {scale}, {}, {};", a.scale, b.scale));
    let wrapped = f.p();
    f.line(format!("setp.lt.u32 {wrapped}, {scale}, {};", a.scale));
    let (value, over) = f.mul_checked(&a.v, &b.v);
    let carried = f.r();
    f.line(format!("or.b32 {carried}, {}, {};", a.bad, b.bad));
    let carried = f.nonzero32(&carried);
    let fail = f.or(&carried, &over);
    let fail = f.or(&fail, &wrapped);
    let clear = f.imm32(0);
    let ok = f.normalize(&D {
        v: value,
        scale: scale.clone(),
        bad: clear,
    });
    let out = f.or_bad(&fail, &scale, &ok);
    f.ret(&out);
    f.finish(&[&dec_param("a"), &dec_param("b")], &dec_return())
}

/// Integer square root of an unsigned 128-bit radicand.
fn integer_sqrt() -> String {
    let mut f = Asm::new("kir_dec_isqrt_u128");
    let a = f.load("a");
    let n = f.copy(&a.v);
    let rem = f.w_of(0, 0);
    let root = f.w_of(0, 0);
    let count = f.imm32(64);
    // Bring down two bits per iteration. The trial is 4 * root + 1;
    // subtracting it selects the next root bit without overflowing 128 bits.
    let loop_label = f.label();
    f.place(&loop_label);
    let bits = f.rd();
    f.line(format!("shr.u64 {bits}, {}, 62;", n.hi));
    let carry = f.rd();
    f.line(format!("shr.u64 {carry}, {}, 62;", n.lo));
    f.line(format!("shl.b64 {}, {}, 2;", n.hi, n.hi));
    f.line(format!("or.b64 {}, {}, {carry};", n.hi, n.hi));
    f.line(format!("shl.b64 {}, {}, 2;", n.lo, n.lo));
    f.line(format!("shr.u64 {carry}, {}, 62;", rem.lo));
    f.line(format!("shl.b64 {}, {}, 2;", rem.hi, rem.hi));
    f.line(format!("or.b64 {}, {}, {carry};", rem.hi, rem.hi));
    f.line(format!("shl.b64 {}, {}, 2;", rem.lo, rem.lo));
    f.line(format!("or.b64 {}, {}, {bits};", rem.lo, rem.lo));
    let trial = f.w();
    f.line(format!("shr.u64 {carry}, {}, 62;", root.lo));
    f.line(format!("shl.b64 {}, {}, 2;", trial.hi, root.hi));
    f.line(format!("or.b64 {}, {}, {carry};", trial.hi, trial.hi));
    f.line(format!("shl.b64 {}, {}, 2;", trial.lo, root.lo));
    f.line(format!("or.b64 {}, {}, 1;", trial.lo, trial.lo));
    let below = f.ult(&rem, &trial);
    let difference = f.sub(&rem, &trial);
    let next_rem = f.pick(&below, &rem, &difference);
    f.set(&rem, &next_rem);
    f.line(format!("shr.u64 {carry}, {}, 63;", root.lo));
    f.line(format!("shl.b64 {}, {}, 1;", root.hi, root.hi));
    f.line(format!("or.b64 {}, {}, {carry};", root.hi, root.hi));
    f.line(format!("shl.b64 {}, {}, 1;", root.lo, root.lo));
    let bit = f.rd();
    f.line(format!("selp.u64 {bit}, 0, 1, {below};"));
    f.line(format!("or.b64 {}, {}, {bit};", root.lo, root.lo));
    f.line(format!("sub.u32 {count}, {count}, 1;"));
    let again = f.nonzero32(&count);
    f.line(format!("@{again} bra {loop_label};"));
    let scale = f.imm32(0);
    let bad = f.imm32(0);
    f.ret(&D {
        v: root,
        scale,
        bad,
    });
    f.finish(&[&dec_param("a")], &dec_return())
}

/// Unsigned 256-bit restoring square root. The input is split into two
/// 128-bit words; the result is the floor root.
fn integer_sqrt_wide() -> String {
    let mut f = Asm::new("kir_dec_isqrt_u256");
    let low = f.load("low");
    let high = f.load("high");
    let (root, _, _) = f.isqrt_u256_rem(&low.v, &high.v);
    let scale = f.imm32(0);
    let bad = f.imm32(0);
    f.ret(&D {
        v: root,
        scale,
        bad,
    });
    f.finish(&[&dec_param("low"), &dec_param("high")], &dec_return())
}

/// Square root rounded half-even at the operand's own scale, matching
/// `radix_kir::decimal::sqrt`. Negative or already-bad inputs produce `bad`;
/// zero stays zero at any scale; nonzero inputs with `scale >= 77` or whose
/// rounded root leaves `i128` produce `bad`.
fn decimal_sqrt() -> String {
    let mut f = Asm::new("kir_dec_sqrt");
    let a = f.load("a");
    let fail_label = f.label();
    let zero_label = f.label();

    // Match oracle order: bad or negative -> bad(a.scale), then zero -> ok(0, a.scale),
    // and only then scale >= 77 -> bad(a.scale).
    let is_bad = f.nonzero32(&a.bad);
    let is_neg = f.is_negative(&a.v);
    let bad_or_neg = f.or(&is_bad, &is_neg);
    f.line(format!("@{bad_or_neg} bra {fail_label};"));

    let is_zero = f.is_zero(&a.v);
    f.line(format!("@{is_zero} bra {zero_label};"));

    let scale_too_big = f.p();
    f.line(format!("setp.ge.u32 {scale_too_big}, {}, 77;", a.scale));
    f.line(format!("@{scale_too_big} bra {fail_label};"));

    // Split `scale` (in 0..=76) into `k1 = min(scale, 38)` and `k2 = scale - k1`
    // so both `pow10` lookups stay within the 0..=38 table.
    let above_max = f.p();
    f.line(format!(
        "setp.gt.u32 {above_max}, {}, {MAX_POWER};",
        a.scale
    ));
    let max_power = f.imm32(MAX_POWER);
    let k1 = f.pick32(&above_max, &max_power, &a.scale);
    let k2 = f.r();
    f.line(format!("sub.u32 {k2}, {}, {k1};", a.scale));

    let f1 = f.pow10(&k1);
    let partial = f.mul_128x128_to_256(&a.v, &f1);
    let f2 = f.pow10(&k2);
    let (n, over_254) = f.mul_256x128_to_254(&partial, &f2);
    f.line(format!("@{over_254} bra {fail_label};"));

    let lo_in = W {
        lo: n[0].clone(),
        hi: n[1].clone(),
    };
    let hi_in = W {
        lo: n[2].clone(),
        hi: n[3].clone(),
    };
    let (root, rem, extra) = f.isqrt_u256_rem(&lo_in, &hi_in);

    // For integral N, sqrt(N) rounds up iff N > root^2 + root, i.e., rem > root.
    // There is no exact halfway tie because (root + 1/2)^2 is fractional.
    let rem_above = f.ult(&root, &rem);
    let extra_nz = f.p();
    f.line(format!("setp.ne.u64 {extra_nz}, {extra}, 0;"));
    let round_up = f.or(&extra_nz, &rem_above);
    let next = f.succ(&root);
    let rounded = f.pick(&round_up, &next, &root);

    // `root <= i128::MAX`, so `rounded` overflows `i128` iff bit 127 is set.
    let overflow = f.is_negative(&rounded);
    f.line(format!("@{overflow} bra {fail_label};"));

    let clear = f.imm32(0);
    f.ret(&D {
        v: rounded,
        scale: a.scale.clone(),
        bad: clear,
    });

    f.place(&zero_label);
    let zero_v = f.w_of(0, 0);
    let zero_bad = f.imm32(0);
    f.ret(&D {
        v: zero_v,
        scale: a.scale.clone(),
        bad: zero_bad,
    });

    f.place(&fail_label);
    let bad_v = f.w_of(0, 0);
    let one_bad = f.imm32(1);
    f.ret(&D {
        v: bad_v,
        scale: a.scale,
        bad: one_bad,
    });

    f.finish(&[&dec_param("a")], &dec_return())
}

/// `/`: the numerator scaled to the larger operand scale, the quotient rounded
/// half-even there; a zero divisor is `bad`.
fn divide() -> String {
    let mut f = Asm::new("kir_dec_div");
    let (a, b) = (f.load("a"), f.load("b"));
    let larger = f.p();
    f.line(format!("setp.gt.u32 {larger}, {}, {};", a.scale, b.scale));
    let scale = f.pick32(&larger, &a.scale, &b.scale);
    let zero = f.is_zero(&b.v);
    let (t, k) = (f.r(), f.r());
    f.line(format!("add.u32 {t}, {scale}, {};", b.scale));
    f.line(format!("sub.u32 {k}, {t}, {};", a.scale));
    // A lift that leaves `u32` saturates, and `mulk` flags it.
    let lifted = f.p();
    f.line(format!("setp.lt.u32 {lifted}, {t}, {scale};"));
    let k = f.pick32(&lifted, "4294967295", &k);
    let numerator = f.mulk(&a, &k);
    let carried = f.r();
    f.line(format!("or.b32 {carried}, {}, {};", a.bad, b.bad));
    f.line(format!("or.b32 {carried}, {carried}, {};", numerator.bad));
    let carried = f.nonzero32(&carried);
    let (n, n_negative) = f.magnitude(&numerator.v);
    let (d, d_negative) = f.magnitude(&b.v);
    let (q, r) = f.udivmod(&n, &d);
    let negative = f.xor(&n_negative, &d_negative);
    let (value, fits) = f.round_half_even(&negative, &q, &r, &d);
    let misfit = f.not(&fits);
    let fail = f.or(&carried, &misfit);
    let fail = f.or(&fail, &zero);
    let clear = f.imm32(0);
    let ok = f.normalize(&D {
        v: value,
        scale: scale.clone(),
        bad: clear,
    });
    let out = f.or_bad(&fail, &scale, &ok);
    f.ret(&out);
    f.finish(&[&dec_param("a"), &dec_param("b")], &dec_return())
}

fn negation() -> String {
    let mut f = Asm::new("kir_dec_neg");
    let a = f.load("a");
    let [lo, hi, scale, bad] = emit_negate(&mut f, [a.v.lo, a.v.hi, a.scale, a.bad]);
    f.ret(&D {
        v: W { lo, hi },
        scale,
        bad,
    });
    f.finish(&[&dec_param("a")], &dec_return())
}

/// An integer (an `i64`, or a `u64` zero-extended by the caller; the mantissa
/// words hold the integer) at scale 8.
fn from_integer() -> String {
    let mut f = Asm::new("kir_dec_from_int");
    let a = f.load("a");
    let [lo, hi, scale, bad] = emit_from_int(&mut f, [a.v.lo, a.v.hi]);
    f.ret(&D {
        v: W { lo, hi },
        scale,
        bad,
    });
    f.finish(&[&dec_param("a")], &dec_return())
}

/// The order of two decimals, -1, 0 or 1, aligned to the larger scale. The
/// operands' own bad flags are not read. An operand too large to align decides
/// by its sign.
fn compare() -> String {
    let mut f = Asm::new("kir_dec_cmp");
    let (mut a, mut b) = (f.load("a"), f.load("b"));
    let clear = f.imm32(0);
    a.bad = clear.clone();
    b.bad = clear;
    let larger = f.p();
    f.line(format!("setp.gt.u32 {larger}, {}, {};", a.scale, b.scale));
    let scale = f.pick32(&larger, &a.scale, &b.scale);
    let (ka, kb) = (f.r(), f.r());
    f.line(format!("sub.u32 {ka}, {scale}, {};", a.scale));
    f.line(format!("sub.u32 {kb}, {scale}, {};", b.scale));
    let (x, y) = (f.mulk(&a, &ka), f.mulk(&b, &kb));
    let (x_over, y_over) = (f.nonzero32(&x.bad), f.nonzero32(&y.bad));
    let (a_negative, b_negative) = (f.is_negative(&a.v), f.is_negative(&b.v));
    let minus = f.imm32(u32::MAX);
    let one = f.imm32(1);
    let zero = f.imm32(0);
    let x_decides = f.pick32(&a_negative, &minus, &one);
    let y_decides = f.pick32(&b_negative, &one, &minus);
    let less = f.slt(&x.v, &y.v);
    let greater = f.slt(&y.v, &x.v);
    let after = f.pick32(&greater, &one, &zero);
    let ordered = f.pick32(&less, &minus, &after);
    let second = f.pick32(&y_over, &y_decides, &ordered);
    let result = f.pick32(&x_over, &x_decides, &second);
    f.line(format!("st.param.b32 [ret], {result};"));
    f.line("ret;");
    f.finish(&[&dec_param("a"), &dec_param("b")], ".param .b32 ret")
}

/// The value rounded half-even to scale 8; `bad` when it leaves `i64`.
fn store() -> String {
    let mut f = Asm::new("kir_dec_store");
    let a = f.load("a");
    let value = f.w();
    let flag = f.r();
    let (down, join) = (f.label(), f.label());
    let above = f.p();
    f.line(format!("setp.gt.u32 {above}, {}, 8;", a.scale));
    f.line(format!("@{above} bra {down};"));
    // At or below scale 8: multiply up.
    let below = f.p();
    f.line(format!("setp.lt.u32 {below}, {}, 8;", a.scale));
    let (up, gap) = (f.r(), f.r());
    f.line(format!("sub.u32 {gap}, 8, {};", a.scale));
    let zero32 = f.imm32(0);
    f.line(format!("selp.b32 {up}, {gap}, {zero32}, {below};"));
    let scaled = f.mulk(&a, &up);
    f.set(&value, &scaled.v);
    f.line(format!("mov.u32 {flag}, {};", scaled.bad));
    f.line(format!("bra {join};"));
    // Above scale 8: divide by 10^(scale - 8), rounding half-even.
    f.place(&down);
    let k = f.r();
    f.line(format!("sub.u32 {k}, {}, 8;", a.scale));
    let big = f.p();
    f.line(format!("setp.gt.u32 {big}, {k}, {MAX_POWER};"));
    let kk = f.pick32(&big, "0", &k);
    let den = f.pow10(&kk);
    let (mag, negative) = f.magnitude(&a.v);
    let (q, r) = f.udiv_pow10(&mag, &kk);
    let (rounded, fits) = f.round_half_even(&negative, &q, &r, &den);
    // Past 10^38 the value is under half a unit of scale 8: zero, and in range.
    let zero = f.w_of(0, 0);
    let rounded = f.pick(&big, &zero, &rounded);
    let misfit = f.not(&fits);
    let in_table = f.not(&big);
    let fail = f.and(&misfit, &in_table);
    let failed = f.flag(&fail);
    f.set(&value, &rounded);
    f.line(format!("mov.u32 {flag}, {failed};"));
    f.place(&join);
    // The stored word is the low 64 bits, sign-extended; it must be the value.
    let (sign, fit) = (f.rd(), f.p());
    f.line(format!("shr.s64 {sign}, {}, 63;", value.lo));
    f.line(format!("setp.eq.u64 {fit}, {sign}, {};", value.hi));
    let misfit = f.not(&fit);
    let misfit = f.flag(&misfit);
    let bad = f.r();
    f.line(format!("or.b32 {bad}, {}, {flag};", a.bad));
    f.line(format!("or.b32 {bad}, {bad}, {misfit};"));
    let scale = f.imm32(8);
    f.ret(&D {
        v: value,
        scale,
        bad,
    });
    f.finish(&[&dec_param("a")], &dec_return())
}

/// The value rounded to an integer (scale 0) by mode 0 trunc, 1 floor, 2 ceil
/// or 3 half-even; `bad` when it does not fit `i64` (`u64` when `unsigned`).
fn to_integer() -> String {
    let mut f = Asm::new("kir_dec_to_int");
    let a = f.load("a");
    let (mode, unsigned) = (f.r(), f.r());
    f.line(format!("ld.param.b32 {mode}, [mode];"));
    f.line(format!("ld.param.b32 {unsigned}, [unsigned];"));
    let value = f.w();
    let flag = f.r();
    let (scaled, range) = (f.label(), f.label());
    let whole = f.p();
    f.line(format!("setp.ne.u32 {whole}, {}, 0;", a.scale));
    f.line(format!("@{whole} bra {scaled};"));
    f.set(&value, &a.v);
    f.line(format!("mov.u32 {flag}, 0;"));
    f.line(format!("bra {range};"));
    f.place(&scaled);
    let big = f.p();
    f.line(format!("setp.gt.u32 {big}, {}, {MAX_POWER};", a.scale));
    let ss = f.pick32(&big, "0", &a.scale);
    let den = f.pow10(&ss);
    let (mag, negative) = f.magnitude(&a.v);
    let (q, r) = f.udiv_pow10(&mag, &ss);
    // Past 10^38 the quotient is zero and the remainder is the magnitude: the
    // value is under half a unit, so half-even gives zero and a directed mode
    // moves away from zero only for a nonzero value.
    let zero = f.w_of(0, 0);
    let q = f.pick(&big, &zero, &q);
    let r = f.pick(&big, &mag, &r);
    let half = f.p();
    f.line(format!("setp.eq.u32 {half}, {mode}, 3;"));
    let (hv, hfits) = f.round_half_even(&negative, &q, &r, &den);
    let hv = f.pick(&big, &zero, &hv);
    let hmisfit = f.not(&hfits);
    let in_table = f.not(&big);
    let hmisfit = f.and(&hmisfit, &in_table);
    let (floor, ceil) = (f.p(), f.p());
    f.line(format!("setp.eq.u32 {floor}, {mode}, 1;"));
    f.line(format!("setp.eq.u32 {ceil}, {mode}, 2;"));
    let exact = f.is_zero(&r);
    let inexact = f.not(&exact);
    let down = f.and(&floor, &inexact);
    let up = f.and(&ceil, &inexact);
    let nq = f.negate(&q);
    let nq1 = {
        // -q - 1 is the bitwise complement of q.
        let out = f.w();
        f.line(format!("not.b64 {}, {};", out.lo, q.lo));
        f.line(format!("not.b64 {}, {};", out.hi, q.hi));
        out
    };
    let pq1 = f.succ(&q);
    let negative_value = f.pick(&down, &nq1, &nq);
    let positive_value = f.pick(&up, &pq1, &q);
    let directed = f.pick(&negative, &negative_value, &positive_value);
    let picked = f.pick(&half, &hv, &directed);
    let bad = f.and(&half, &hmisfit);
    let bad = f.flag(&bad);
    f.set(&value, &picked);
    f.line(format!("mov.u32 {flag}, {bad};"));
    f.place(&range);
    // Fits `i64`: the high word is the sign of the low one. Fits `u64`: the
    // high word is zero.
    let (sign, signed_fit, unsigned_fit, unsigned_p) = (f.rd(), f.p(), f.p(), f.p());
    f.line(format!("shr.s64 {sign}, {}, 63;", value.lo));
    f.line(format!("setp.eq.u64 {signed_fit}, {sign}, {};", value.hi));
    f.line(format!("setp.eq.u64 {unsigned_fit}, {}, 0;", value.hi));
    f.line(format!("setp.ne.u32 {unsigned_p}, {unsigned}, 0;"));
    let (as_unsigned, signed_p) = (f.and(&unsigned_p, &unsigned_fit), f.not(&unsigned_p));
    let as_signed = f.and(&signed_p, &signed_fit);
    let fits = f.or(&as_unsigned, &as_signed);
    let misfit = f.not(&fits);
    let misfit = f.flag(&misfit);
    let bad = f.r();
    f.line(format!("or.b32 {bad}, {}, {flag};", a.bad));
    f.line(format!("or.b32 {bad}, {bad}, {misfit};"));
    let scale = f.imm32(0);
    f.ret(&D {
        v: value,
        scale,
        bad,
    });
    f.finish(
        &[&dec_param("a"), ".param .b32 mode", ".param .b32 unsigned"],
        &dec_return(),
    )
}

/// The `.const` table of powers of ten.
fn power_table() -> String {
    let mut text = format!(
        ".const .align 8 .u64 {POW10}[{}] = {{\n",
        2 * (MAX_POWER + 1)
    );
    let rows: Vec<String> = (0..=MAX_POWER)
        .map(|k| {
            let v = 10u128.pow(k);
            format!("    {:#018x}, {:#018x}", v as u64, (v >> 64) as u64)
        })
        .collect();
    text.push_str(&rows.join(",\n"));
    text.push_str("\n};\n");
    text
}

/// The whole library: the power table and every function, in definition
/// order.
pub(crate) fn library() -> String {
    let mut text = power_table();
    for function in [
        add_or_sub(false),
        add_or_sub(true),
        multiply(),
        divide(),
        integer_sqrt(),
        integer_sqrt_wide(),
        decimal_sqrt(),
        negation(),
        from_integer(),
        compare(),
        store(),
        to_integer(),
    ] {
        text.push('\n');
        text.push_str(&function);
    }
    text
}

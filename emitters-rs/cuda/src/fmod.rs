//! `fmod` for the PTX printer: the exact remainder of a truncated division.
//!
//! PTX has no remainder for floats and the printer never links libdevice, so a
//! kernel that takes `fmod` calls a `.func` of this module's library, emitted
//! once per module that uses one. The function works on the bits of an `f64`:
//! it aligns the divisor under the dividend and subtracts a power-of-two
//! multiple while the exponents differ, one binade per step, which is exact
//! because each subtraction cancels the leading bit. The result is the
//! remainder with the dividend's sign, bit for bit what C's `fmod` gives for
//! every finite operand, and for the special cases of C99 Annex F: a zero or
//! NaN divisor and an infinite or NaN dividend give NaN; a zero or an
//! infinite divisor leaves the dividend (a zero result takes the dividend's
//! sign).
//!
//! An `f32` operand uses `kir_fmod_f32`, the same algorithm on 32-bit words:
//! an 8-bit exponent and a 24-bit significand, so no operand widens and the
//! result is the `f32` remainder itself.

use crate::internal;
use crate::kernel::KernelPrinter;
use crate::types::{Ty, Value};
use radix_kir::printer::PrintError;

/// The `.func` the `f64` library defines.
const FUNCTION: &str = "kir_fmod_f64";

/// The `.func` the `f32` library defines.
const FUNCTION_F32: &str = "kir_fmod_f32";

/// The PTX of the `f32` `fmod` library: the `f64` algorithm on `b32` words,
/// with a 23-bit significand (the implicit bit at 23), an 8-bit exponent and
/// `clz.b32` for the subnormal normalization. A module-level fragment, to
/// follow the module header.
pub(crate) fn library_f32() -> String {
    format!(
        r"
.func (
    .param .f32 kir_r
) {FUNCTION_F32}(
    .param .f32 kir_x,
    .param .f32 kir_y
)
{{
    .reg .b32 %r<16>;
    .reg .f32 %f<4>;
    .reg .pred %p<10>;
    ld.param.f32 %f1, [kir_x];
    ld.param.f32 %f2, [kir_y];
    mov.b32 %r1, %f1;
    mov.b32 %r2, %f2;
    shr.u32 %r3, %r1, 23;
    and.b32 %r3, %r3, 255;
    shr.u32 %r4, %r2, 23;
    and.b32 %r4, %r4, 255;
    shr.u32 %r5, %r1, 31;
    shl.b32 %r8, %r2, 1;
    shl.b32 %r9, %r1, 1;
    setp.eq.u32 %p1, %r8, 0;
    setp.gt.u32 %p2, %r8, 0xFF000000;
    setp.eq.u32 %p3, %r3, 255;
    or.pred %p1, %p1, %p2;
    or.pred %p1, %p1, %p3;
    @%p1 bra $kir_fmod_f32_invalid;
    setp.le.u32 %p4, %r9, %r8;
    @!%p4 bra $kir_fmod_f32_reduce;
    setp.eq.u32 %p5, %r9, %r8;
    @%p5 bra $kir_fmod_f32_zero;
    st.param.f32 [kir_r], %f1;
    ret;
$kir_fmod_f32_invalid:
    mov.b32 %r9, 0x7FC00000;
    mov.b32 %f3, %r9;
    st.param.f32 [kir_r], %f3;
    ret;
$kir_fmod_f32_zero:
    shl.b32 %r9, %r5, 31;
    mov.b32 %f3, %r9;
    st.param.f32 [kir_r], %f3;
    ret;
$kir_fmod_f32_reduce:
    and.b32 %r6, %r1, 0x007FFFFF;
    or.b32 %r10, %r6, 0x00800000;
    clz.b32 %r14, %r6;
    sub.s32 %r14, %r14, 8;
    shl.b32 %r11, %r6, %r14;
    sub.s32 %r12, 1, %r14;
    setp.eq.u32 %p6, %r3, 0;
    selp.b32 %r6, %r11, %r10, %p6;
    selp.b32 %r3, %r12, %r3, %p6;
    and.b32 %r7, %r2, 0x007FFFFF;
    or.b32 %r10, %r7, 0x00800000;
    clz.b32 %r14, %r7;
    sub.s32 %r14, %r14, 8;
    shl.b32 %r11, %r7, %r14;
    sub.s32 %r12, 1, %r14;
    setp.eq.u32 %p6, %r4, 0;
    selp.b32 %r7, %r11, %r10, %p6;
    selp.b32 %r4, %r12, %r4, %p6;
$kir_fmod_f32_loop:
    setp.gt.s32 %p7, %r3, %r4;
    @!%p7 bra $kir_fmod_f32_tail;
    sub.u32 %r8, %r6, %r7;
    shr.u32 %r9, %r8, 31;
    setp.ne.u32 %p8, %r9, 0;
    @%p8 bra $kir_fmod_f32_shift;
    setp.eq.u32 %p9, %r8, 0;
    @%p9 bra $kir_fmod_f32_zero;
    mov.b32 %r6, %r8;
$kir_fmod_f32_shift:
    shl.b32 %r6, %r6, 1;
    sub.s32 %r3, %r3, 1;
    bra $kir_fmod_f32_loop;
$kir_fmod_f32_tail:
    sub.u32 %r8, %r6, %r7;
    shr.u32 %r9, %r8, 31;
    setp.ne.u32 %p8, %r9, 0;
    @%p8 bra $kir_fmod_f32_pack;
    setp.eq.u32 %p9, %r8, 0;
    @%p9 bra $kir_fmod_f32_zero;
    mov.b32 %r6, %r8;
$kir_fmod_f32_pack:
    clz.b32 %r14, %r6;
    sub.s32 %r14, %r14, 8;
    shl.b32 %r6, %r6, %r14;
    sub.s32 %r3, %r3, %r14;
    setp.gt.s32 %p6, %r3, 0;
    sub.u32 %r10, %r6, 0x00800000;
    shl.b32 %r11, %r3, 23;
    or.b32 %r10, %r10, %r11;
    sub.s32 %r12, 1, %r3;
    shr.u32 %r11, %r6, %r12;
    selp.b32 %r10, %r10, %r11, %p6;
    shl.b32 %r9, %r5, 31;
    or.b32 %r10, %r10, %r9;
    mov.b32 %f3, %r10;
    st.param.f32 [kir_r], %f3;
    ret;
}}
"
    )
}

/// The PTX of the `f64` `fmod` library: a module-level fragment, to follow the
/// module header.
pub(crate) fn library() -> String {
    format!(
        r"
.func (
    .param .f64 kir_r
) {FUNCTION}(
    .param .f64 kir_x,
    .param .f64 kir_y
)
{{
    .reg .b64 %rd<16>;
    .reg .b32 %r<4>;
    .reg .f64 %fd<4>;
    .reg .pred %p<10>;
    ld.param.f64 %fd1, [kir_x];
    ld.param.f64 %fd2, [kir_y];
    mov.b64 %rd1, %fd1;
    mov.b64 %rd2, %fd2;
    shr.u64 %rd3, %rd1, 52;
    and.b64 %rd3, %rd3, 2047;
    shr.u64 %rd4, %rd2, 52;
    and.b64 %rd4, %rd4, 2047;
    shr.u64 %rd5, %rd1, 63;
    shl.b64 %rd8, %rd2, 1;
    shl.b64 %rd9, %rd1, 1;
    setp.eq.u64 %p1, %rd8, 0;
    setp.gt.u64 %p2, %rd8, 0xFFE0000000000000;
    setp.eq.u64 %p3, %rd3, 2047;
    or.pred %p1, %p1, %p2;
    or.pred %p1, %p1, %p3;
    @%p1 bra $kir_fmod_invalid;
    setp.le.u64 %p4, %rd9, %rd8;
    @!%p4 bra $kir_fmod_reduce;
    setp.eq.u64 %p5, %rd9, %rd8;
    @%p5 bra $kir_fmod_zero;
    st.param.f64 [kir_r], %fd1;
    ret;
$kir_fmod_invalid:
    mov.b64 %rd9, 0x7FF8000000000000;
    mov.b64 %fd3, %rd9;
    st.param.f64 [kir_r], %fd3;
    ret;
$kir_fmod_zero:
    shl.b64 %rd9, %rd5, 63;
    mov.b64 %fd3, %rd9;
    st.param.f64 [kir_r], %fd3;
    ret;
$kir_fmod_reduce:
    and.b64 %rd6, %rd1, 0x000FFFFFFFFFFFFF;
    or.b64 %rd10, %rd6, 0x0010000000000000;
    clz.b64 %r1, %rd6;
    sub.s32 %r1, %r1, 11;
    shl.b64 %rd11, %rd6, %r1;
    cvt.s64.s32 %rd12, %r1;
    mov.s64 %rd13, 1;
    sub.s64 %rd12, %rd13, %rd12;
    setp.eq.u64 %p6, %rd3, 0;
    selp.b64 %rd6, %rd11, %rd10, %p6;
    selp.b64 %rd3, %rd12, %rd3, %p6;
    and.b64 %rd7, %rd2, 0x000FFFFFFFFFFFFF;
    or.b64 %rd10, %rd7, 0x0010000000000000;
    clz.b64 %r1, %rd7;
    sub.s32 %r1, %r1, 11;
    shl.b64 %rd11, %rd7, %r1;
    cvt.s64.s32 %rd12, %r1;
    sub.s64 %rd12, %rd13, %rd12;
    setp.eq.u64 %p6, %rd4, 0;
    selp.b64 %rd7, %rd11, %rd10, %p6;
    selp.b64 %rd4, %rd12, %rd4, %p6;
$kir_fmod_loop:
    setp.gt.s64 %p7, %rd3, %rd4;
    @!%p7 bra $kir_fmod_tail;
    sub.u64 %rd8, %rd6, %rd7;
    shr.u64 %rd9, %rd8, 63;
    setp.ne.u64 %p8, %rd9, 0;
    @%p8 bra $kir_fmod_shift;
    setp.eq.u64 %p9, %rd8, 0;
    @%p9 bra $kir_fmod_zero;
    mov.b64 %rd6, %rd8;
$kir_fmod_shift:
    shl.b64 %rd6, %rd6, 1;
    sub.s64 %rd3, %rd3, 1;
    bra $kir_fmod_loop;
$kir_fmod_tail:
    sub.u64 %rd8, %rd6, %rd7;
    shr.u64 %rd9, %rd8, 63;
    setp.ne.u64 %p8, %rd9, 0;
    @%p8 bra $kir_fmod_pack;
    setp.eq.u64 %p9, %rd8, 0;
    @%p9 bra $kir_fmod_zero;
    mov.b64 %rd6, %rd8;
$kir_fmod_pack:
    clz.b64 %r2, %rd6;
    sub.s32 %r2, %r2, 11;
    shl.b64 %rd6, %rd6, %r2;
    cvt.s64.s32 %rd12, %r2;
    sub.s64 %rd3, %rd3, %rd12;
    setp.gt.s64 %p6, %rd3, 0;
    sub.u64 %rd10, %rd6, 0x0010000000000000;
    shl.b64 %rd11, %rd3, 52;
    or.b64 %rd10, %rd10, %rd11;
    sub.s64 %rd12, %rd13, %rd3;
    cvt.u32.u64 %r3, %rd12;
    shr.u64 %rd11, %rd6, %r3;
    selp.b64 %rd10, %rd10, %rd11, %p6;
    shl.b64 %rd9, %rd5, 63;
    or.b64 %rd10, %rd10, %rd9;
    mov.b64 %fd3, %rd10;
    st.param.f64 [kir_r], %fd3;
    ret;
}}
"
    )
}

impl KernelPrinter<'_> {
    /// `fmod(a, b)` for two floats of one type.
    pub(crate) fn fmod(&mut self, a: &Value, b: &Value) -> Result<Value, PrintError> {
        if a.ty != b.ty || !a.ty.is_float() {
            return Err(internal("fmod of operands that are not one float type"));
        }
        let (function, suffix, ty) = if a.ty == Ty::F32 {
            self.module.fmod_f32 = true;
            (FUNCTION_F32, "f32", Ty::F32)
        } else {
            self.module.fmod = true;
            (FUNCTION, "f64", Ty::F64)
        };
        let result = self.fresh(ty);
        self.line("{");
        self.line(format!(".param .{suffix} kir_fx;"));
        self.line(format!(".param .{suffix} kir_fy;"));
        self.line(format!(".param .{suffix} kir_fr;"));
        self.line(format!("st.param.{suffix} [kir_fx], {};", a.reg));
        self.line(format!("st.param.{suffix} [kir_fy], {};", b.reg));
        self.line(format!("call (kir_fr), {function}, (kir_fx, kir_fy);"));
        self.line(format!("ld.param.{suffix} {}, [kir_fr];", result.reg));
        self.line("}");
        Ok(result)
    }
}

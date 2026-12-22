//! `fmod` for the LLVM KIR printer: the exact remainder of a truncated division, with no
//! library.
//!
//! The helper works on the bits of an `f64`: it aligns the divisor under the dividend and
//! subtracts a power-of-two multiple while the exponents differ, one binade per step, which is
//! exact because each subtraction cancels the leading bit. The result is the remainder with the
//! dividend's sign, bit for bit what C's `fmod` gives for every finite operand and for the
//! special cases of C99 Annex F: a zero or NaN divisor and an infinite or NaN dividend give NaN;
//! a zero or an infinite divisor leaves the dividend; a zero result takes the dividend's sign.
//!
//! An `f32` operand widens to `f64` exactly, and the `f64` remainder of two widened `f32`
//! values is itself an `f32`, so the narrowing at the end is exact too.

use super::numbers::Typed;
use super::{Helper, KernelPrinter, Ty};

/// The helper's symbol.
pub(super) const SYMBOL: &str = "@kir.fmod.f64";

/// The declarations the helper needs.
pub(super) const DECLARATION: &str = "declare i64 @llvm.ctlz.i64(i64, i1 immarg)";

/// The helper's text, with `attributes` after its parameters.
pub(super) fn text(attributes: &str) -> String {
    format!(
        "define internal double {SYMBOL}(double %x, double %y){attributes} alwaysinline {{
entry:
  %xb = bitcast double %x to i64
  %yb = bitcast double %y to i64
  %xe0 = lshr i64 %xb, 52
  %xe = and i64 %xe0, 2047
  %ye0 = lshr i64 %yb, 52
  %ye = and i64 %ye0, 2047
  %sign = lshr i64 %xb, 63
  %signbit = shl i64 %sign, 63
  %x2 = shl i64 %xb, 1
  %y2 = shl i64 %yb, 1
  %ydz = icmp eq i64 %y2, 0
  %ynan = icmp ugt i64 %y2, -9007199254740992
  %xinf = icmp eq i64 %xe, 2047
  %bad0 = or i1 %ydz, %ynan
  %bad = or i1 %bad0, %xinf
  br i1 %bad, label %nan, label %compare
nan:
  ret double 0x7FF8000000000000
compare:
  %small = icmp ule i64 %x2, %y2
  br i1 %small, label %small.same, label %reduce
small.same:
  %same = icmp eq i64 %x2, %y2
  br i1 %same, label %zero, label %keep
keep:
  ret double %x
zero:
  %zerobits = bitcast i64 %signbit to double
  ret double %zerobits
reduce:
  %xm = and i64 %xb, 4503599627370495
  %xi = or i64 %xm, 4503599627370496
  %xlz = call i64 @llvm.ctlz.i64(i64 %xm, i1 false)
  %xsh = sub i64 %xlz, 11
  %xn = shl i64 %xm, %xsh
  %xed = sub i64 1, %xsh
  %xden = icmp eq i64 %xe, 0
  %xmant = select i1 %xden, i64 %xn, i64 %xi
  %xexp = select i1 %xden, i64 %xed, i64 %xe
  %ym = and i64 %yb, 4503599627370495
  %yi = or i64 %ym, 4503599627370496
  %ylz = call i64 @llvm.ctlz.i64(i64 %ym, i1 false)
  %ysh = sub i64 %ylz, 11
  %yn = shl i64 %ym, %ysh
  %yed = sub i64 1, %ysh
  %yden = icmp eq i64 %ye, 0
  %ymant = select i1 %yden, i64 %yn, i64 %yi
  %yexp = select i1 %yden, i64 %yed, i64 %ye
  br label %loop
loop:
  %m = phi i64 [ %xmant, %reduce ], [ %m.next, %shift ]
  %e = phi i64 [ %xexp, %reduce ], [ %e.next, %shift ]
  %more = icmp sgt i64 %e, %yexp
  br i1 %more, label %step, label %tail
step:
  %d = sub i64 %m, %ymant
  %dneg = icmp slt i64 %d, 0
  %dzero = icmp eq i64 %d, 0
  br i1 %dzero, label %zero, label %shift
shift:
  %kept = select i1 %dneg, i64 %m, i64 %d
  %m.next = shl i64 %kept, 1
  %e.next = sub i64 %e, 1
  br label %loop
tail:
  %td = sub i64 %m, %ymant
  %tneg = icmp slt i64 %td, 0
  %tzero = icmp eq i64 %td, 0
  br i1 %tzero, label %zero, label %pack
pack:
  %pm = select i1 %tneg, i64 %m, i64 %td
  %plz = call i64 @llvm.ctlz.i64(i64 %pm, i1 false)
  %psh = sub i64 %plz, 11
  %pn = shl i64 %pm, %psh
  %pe = sub i64 %e, %psh
  %normal = icmp sgt i64 %pe, 0
  %pr = sub i64 %pn, 4503599627370496
  %pes = shl i64 %pe, 52
  %nbits = or i64 %pr, %pes
  %dshift = sub i64 1, %pe
  %dbig = icmp ugt i64 %dshift, 63
  %dsafe = select i1 %dbig, i64 0, i64 %dshift
  %draw = lshr i64 %pn, %dsafe
  %dbits = select i1 %dbig, i64 0, i64 %draw
  %bits = select i1 %normal, i64 %nbits, i64 %dbits
  %signed = or i64 %bits, %signbit
  %result = bitcast i64 %signed to double
  ret double %result
}}
"
    )
}

impl KernelPrinter<'_> {
    /// `fmod(a, b)` for two printed floats of one type.
    pub(super) fn fmod(&mut self, a: &Typed, b: &Typed) -> Typed {
        self.module.helpers.insert(Helper::Fmod);
        self.module.declarations.insert(DECLARATION.to_owned());
        let ty = a.1;
        if ty == Ty::F64 {
            return self.bind(
                &format!("call double {SYMBOL}(double {}, double {})", a.0, b.0),
                Ty::F64,
            );
        }
        let (x, _) = self.bind(&format!("fpext float {} to double", a.0), Ty::F64);
        let (y, _) = self.bind(&format!("fpext float {} to double", b.0), Ty::F64);
        let (wide, _) = self.bind(
            &format!("call double {SYMBOL}(double {x}, double {y})"),
            Ty::F64,
        );
        self.bind(&format!("fptrunc double {wide} to float"), Ty::F32)
    }
}

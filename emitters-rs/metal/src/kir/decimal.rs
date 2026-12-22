//! `d64` arithmetic ([`radix_kir::ir::DecimalOp`]) for the MSL KIR printer.
//!
//! A `Decimal128` value is a `faber_d128`: the host's exact decimal under a
//! 128-bit carrier (two `ulong` words, the scale and the sticky bad flag), the
//! definitions and meaning of `crate::d64_msl`, which this printer shares
//! with the emitted lane kernels. Each operation is a call of a helper of that
//! library; the few whole-value wrappers below put its by-reference forms
//! (`faber_d64_store`, `faber_d128_cmp` write a bad flag through a reference)
//! into the pure shape KIR expressions have: the flag stays in the value
//! and the kernel tests it with `IsBad`.

use super::*;
use radix_kir::ir::DecimalOp;

#[cfg(test)]
#[path = "decimal_test.rs"]
mod tests;

/// The wrappers, after the helper library.
pub(super) const WRAPPERS: &str = r"static inline faber_d128 kir_dec_store(faber_d128 a) {
    uint bad = 0u;
    long v = faber_d64_store(a, bad);
    return faber_d128_make((ulong)v, v < 0l ? 0xFFFFFFFFFFFFFFFFul : 0ul, 8u, bad);
}
static inline int kir_dec_cmp(faber_d128 a, faber_d128 b) {
    uint bad = 0u;
    return faber_d128_cmp(a, b, bad);
}
static inline faber_d128 kir_dec_to_int(faber_d128 a, uint mode, bool is_unsigned) {
    faber_d128 r = faber_d128_to_int(a, mode);
    ulong sign = (r.lo >> 63) != 0ul ? 0xFFFFFFFFFFFFFFFFul : 0ul;
    if (is_unsigned ? (r.hi != 0ul) : (r.hi != sign)) { r.bad = 1u; }
    return r;
}
";

impl KernelPrinter<'_> {
    /// `Expr::Decimal { op, args }`.
    pub(super) fn decimal(
        &mut self,
        op: DecimalOp,
        args: &[Expr],
    ) -> Result<(String, Ty), PrintError> {
        self.helpers.insert(Helper::Decimal);
        let mut operands = Vec::with_capacity(args.len());
        for arg in args {
            operands.push(self.expr(arg)?);
        }
        let wide = |(text, ty): &(String, Ty)| -> Result<String, PrintError> {
            if *ty == Ty::Decimal {
                Ok(text.clone())
            } else {
                Err(internal(
                    "a decimal operation on a value that is not decimal",
                ))
            }
        };
        Ok(match op {
            DecimalOp::Widen => match &operands[0] {
                (text, Ty::I64) => (format!("faber_d64_widen({text})"), Ty::Decimal),
                _ => return Err(internal("widening a value that is not an i64")),
            },
            DecimalOp::FromInt => match &operands[0] {
                (text, Ty::I64) => (format!("faber_d64_from_long({text})"), Ty::Decimal),
                (text, Ty::U64) => (format!("faber_d64_from_ulong({text})"), Ty::Decimal),
                _ => {
                    return Err(internal("a decimal from a value that is not an i64 or u64"));
                }
            },
            DecimalOp::Add | DecimalOp::Sub | DecimalOp::Mul | DecimalOp::Div => {
                let name = match op {
                    DecimalOp::Add => "add",
                    DecimalOp::Sub => "sub",
                    DecimalOp::Mul => "mul",
                    _ => "div",
                };
                (
                    format!(
                        "faber_d128_{name}({}, {})",
                        wide(&operands[0])?,
                        wide(&operands[1])?
                    ),
                    Ty::Decimal,
                )
            }
            DecimalOp::Neg => (
                format!("faber_d128_negate({})", wide(&operands[0])?),
                Ty::Decimal,
            ),
            DecimalOp::Sqrt => (
                format!("faber_d128_sqrt({})", wide(&operands[0])?),
                Ty::Decimal,
            ),
            DecimalOp::Store => (
                format!("kir_dec_store({})", wide(&operands[0])?),
                Ty::Decimal,
            ),
            DecimalOp::Compare(compare) => (
                format!(
                    "(kir_dec_cmp({}, {}) {} 0)",
                    wide(&operands[0])?,
                    wide(&operands[1])?,
                    compare.symbol()
                ),
                Ty::Bool,
            ),
            DecimalOp::IsBad => (format!("({}.bad != 0u)", wide(&operands[0])?), Ty::Bool),
            DecimalOp::ToInt { mode, to } => (
                format!(
                    "kir_dec_to_int({}, {}u, {})",
                    wide(&operands[0])?,
                    mode.code(),
                    to == ScalarType::U64
                ),
                Ty::Decimal,
            ),
            DecimalOp::Mantissa(to) => {
                let (cast, ty) = match to {
                    ScalarType::I64 => ("(long)", Ty::I64),
                    ScalarType::U64 => ("(ulong)", Ty::U64),
                    _ => return Err(not_yet("a decimal mantissa that is not an i64 or u64")),
                };
                (format!("({cast}{}.lo)", wide(&operands[0])?), ty)
            }
        })
    }
}

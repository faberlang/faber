//! `d64` arithmetic ([`radix_kir::ir::DecimalOp`]) for the LLVM KIR printer.
//!
//! A `Decimal128` value is a `%kir.d`, an SSA struct of a 128-bit mantissa,
//! the scale and the sticky bad flag. Each operation is a call of a function
//! of `decimal.ll`, which carries the meaning of [`radix_kir::decimal`]
//! (`i128` arithmetic and the overflow intrinsics; the GPU backends lower all
//! of it inline). The library is emitted once per module.

use super::{
    CompareOp, Expr, Helper, KernelPrinter, PrintError, ScalarType, Ty, internal, not_yet,
};
use radix_kir::ir::DecimalOp;

#[cfg(test)]
#[path = "decimal_test.rs"]
mod tests;

/// The helper library: the `%kir.d` type and its functions.
pub(super) const HELPERS: &str = include_str!("decimal.ll");

impl KernelPrinter<'_> {
    /// `Expr::Decimal { op, args }`.
    pub(super) fn decimal(
        &mut self,
        op: DecimalOp,
        args: &[Expr],
    ) -> Result<(String, Ty), PrintError> {
        self.module.helpers.insert(Helper::Decimal);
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
                (text, Ty::I64) => self.bind(
                    &format!("call %kir.d @kir.dec.widen(i64 {text})"),
                    Ty::Decimal,
                ),
                _ => return Err(internal("widening a value that is not an i64")),
            },
            DecimalOp::FromInt => {
                let (text, ty) = &operands[0];
                let extend = match ty {
                    Ty::I64 => "sext",
                    Ty::U64 => "zext",
                    _ => {
                        return Err(internal("a decimal from a value that is not an i64 or u64"));
                    }
                };
                let wide_int = self
                    .bind(&format!("{extend} i64 {text} to i128"), Ty::Decimal)
                    .0;
                self.bind(
                    &format!("call %kir.d @kir.dec.from_int(i128 {wide_int})"),
                    Ty::Decimal,
                )
            }
            DecimalOp::Add | DecimalOp::Sub | DecimalOp::Mul | DecimalOp::Div => {
                let name = match op {
                    DecimalOp::Add => "add",
                    DecimalOp::Sub => "sub",
                    DecimalOp::Mul => "mul",
                    _ => "div",
                };
                let (a, b) = (wide(&operands[0])?, wide(&operands[1])?);
                self.bind(
                    &format!("call %kir.d @kir.dec.{name}(%kir.d {a}, %kir.d {b})"),
                    Ty::Decimal,
                )
            }
            DecimalOp::Neg => {
                let a = wide(&operands[0])?;
                self.bind(
                    &format!("call %kir.d @kir.dec.neg(%kir.d {a})"),
                    Ty::Decimal,
                )
            }
            DecimalOp::Sqrt => {
                let a = wide(&operands[0])?;
                self.bind(
                    &format!("call %kir.d @kir.dec.sqrt(%kir.d {a})"),
                    Ty::Decimal,
                )
            }
            DecimalOp::Store => {
                let a = wide(&operands[0])?;
                self.bind(
                    &format!("call %kir.d @kir.dec.store(%kir.d {a})"),
                    Ty::Decimal,
                )
            }
            DecimalOp::Compare(compare) => {
                let (a, b) = (wide(&operands[0])?, wide(&operands[1])?);
                let order = self
                    .bind(
                        &format!("call i32 @kir.dec.cmp(%kir.d {a}, %kir.d {b})"),
                        Ty::I32,
                    )
                    .0;
                let predicate = match compare {
                    CompareOp::Eq => "eq",
                    CompareOp::Ne => "ne",
                    CompareOp::Lt => "slt",
                    CompareOp::Le => "sle",
                    CompareOp::Gt => "sgt",
                    CompareOp::Ge => "sge",
                };
                self.bind(&format!("icmp {predicate} i32 {order}, 0"), Ty::Bool)
            }
            DecimalOp::IsBad => {
                let a = wide(&operands[0])?;
                let flag = self.bind(&format!("extractvalue %kir.d {a}, 2"), Ty::I32).0;
                self.bind(&format!("icmp ne i32 {flag}, 0"), Ty::Bool)
            }
            DecimalOp::ToInt { mode, to } => {
                let a = wide(&operands[0])?;
                self.bind(
                    &format!(
                        "call %kir.d @kir.dec.to_int(%kir.d {a}, i32 {}, i1 {})",
                        mode.code(),
                        to == ScalarType::U64
                    ),
                    Ty::Decimal,
                )
            }
            DecimalOp::Mantissa(to) => {
                let ty = match to {
                    ScalarType::I64 => Ty::I64,
                    ScalarType::U64 => Ty::U64,
                    _ => return Err(not_yet("a decimal mantissa that is not an i64 or u64")),
                };
                let a = wide(&operands[0])?;
                let value = self
                    .bind(&format!("extractvalue %kir.d {a}, 0"), Ty::Decimal)
                    .0;
                self.bind(&format!("trunc i128 {value} to i64"), ty)
            }
        })
    }
}

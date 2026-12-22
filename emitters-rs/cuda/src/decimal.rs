//! `d64` arithmetic ([`radix_kir::ir::DecimalOp`]) for the PTX printer.
//!
//! A `Decimal128` value is four registers: the mantissa's low and high 64-bit
//! words, the scale (`u32`) and the sticky `bad` flag (`u32`). Negation and
//! `FromInt` are emitted inline from the shared decimal emitters; other
//! operations that use the library ([`library`]) call its `.func`s, whose
//! meaning matches `radix_kir::decimal`. The library is emitted once per module
//! only when a kernel calls it. A decimal crosses a call as the 24 bytes of its
//! memory layout. Nothing here faults: the lowering tests the `bad` flag where
//! a value lands and takes the fatal arithmetic fault.

use crate::kernel::KernelPrinter;
use crate::types::{Class, Ty, Value};
use crate::{internal, not_yet};
use radix_kir::Expr;
use radix_kir::ir::{CompareOp, DecimalOp};
use radix_kir::printer::PrintError;
use radix_kir::types::ScalarType;

/// The PTX of the `d64` library: the table of powers of ten and the `.func`
/// helpers (`kir_dec_add`, `kir_dec_sub`, `kir_dec_mul`, `kir_dec_div`,
/// `kir_dec_sqrt`, `kir_dec_neg`, `kir_dec_from_int`, `kir_dec_cmp`,
/// `kir_dec_store`, `kir_dec_to_int`). It is a module-level fragment, to
/// follow the module header.
pub fn library() -> String {
    crate::decimal_asm::library()
}

impl KernelPrinter<'_> {
    /// A fresh decimal value: four registers, none yet written.
    pub(crate) fn new_decimal(&mut self) -> Value {
        let lo = self.fresh(Ty::Decimal);
        let hi = self.reg(Class::Double);
        let scale = self.reg(Class::Word);
        let bad = self.reg(Class::Word);
        self.decimals.insert(lo.reg.clone(), [hi, scale, bad]);
        lo
    }

    /// The high, scale and bad registers of a decimal value.
    pub(crate) fn decimal_parts(&self, value: &Value) -> Result<[String; 3], PrintError> {
        self.decimals
            .get(&value.reg)
            .cloned()
            .ok_or_else(|| internal("a decimal value with no registers"))
    }

    /// `into = value`, four moves.
    pub(crate) fn assign_decimal(&mut self, into: &Value, value: &Value) -> Result<(), PrintError> {
        let (to, from) = (self.decimal_parts(into)?, self.decimal_parts(value)?);
        self.line(format!("mov.u64 {}, {};", into.reg, value.reg));
        self.line(format!("mov.u64 {}, {};", to[0], from[0]));
        self.line(format!("mov.u32 {}, {};", to[1], from[1]));
        self.line(format!("mov.u32 {}, {};", to[2], from[2]));
        Ok(())
    }

    /// A copy of a decimal value in fresh registers.
    pub(crate) fn copy_decimal(&mut self, value: &Value) -> Result<Value, PrintError> {
        let copy = self.new_decimal();
        self.assign_decimal(&copy, value)?;
        Ok(copy)
    }

    /// The decimals stored as the `.param` bytes `name`.
    fn store_decimal_param(&mut self, name: &str, value: &Value) -> Result<(), PrintError> {
        let parts = self.decimal_parts(value)?;
        self.line(format!("st.param.b64 [{name}], {};", value.reg));
        self.line(format!("st.param.b64 [{name}+8], {};", parts[0]));
        self.line(format!("st.param.b32 [{name}+16], {};", parts[1]));
        self.line(format!("st.param.b32 [{name}+20], {};", parts[2]));
        Ok(())
    }

    /// A call of the library function `func` on decimals `args` and the
    /// 32-bit words `words`, returning a decimal.
    fn call_decimal(
        &mut self,
        func: &str,
        args: &[&Value],
        words: &[u32],
    ) -> Result<Value, PrintError> {
        self.module.decimal = true;
        let out = self.new_decimal();
        let parts = self.decimal_parts(&out)?;
        self.line("{");
        for index in 0..args.len() {
            self.line(format!(".param .align 8 .b8 kir_a{index}[24];"));
        }
        for index in 0..words.len() {
            self.line(format!(".param .b32 kir_w{index};"));
        }
        self.line(".param .align 8 .b8 kir_r[24];");
        for (index, arg) in args.iter().enumerate() {
            self.store_decimal_param(&format!("kir_a{index}"), arg)?;
        }
        for (index, word) in words.iter().enumerate() {
            let reg = self.reg(Class::Word);
            self.line(format!("mov.u32 {reg}, {word};"));
            self.line(format!("st.param.b32 [kir_w{index}], {reg};"));
        }
        let operands: Vec<String> = (0..args.len())
            .map(|i| format!("kir_a{i}"))
            .chain((0..words.len()).map(|i| format!("kir_w{i}")))
            .collect();
        self.line(format!(
            "call.uni (kir_r), {func}, ({});",
            operands.join(", ")
        ));
        self.line(format!("ld.param.b64 {}, [kir_r];", out.reg));
        self.line(format!("ld.param.b64 {}, [kir_r+8];", parts[0]));
        self.line(format!("ld.param.b32 {}, [kir_r+16];", parts[1]));
        self.line(format!("ld.param.b32 {}, [kir_r+20];", parts[2]));
        self.line("}");
        Ok(out)
    }

    /// `a ? b : c` over decimals, field by field.
    pub(crate) fn decimal_select(
        &mut self,
        cond: &Value,
        then: &Value,
        otherwise: &Value,
    ) -> Result<Value, PrintError> {
        let out = self.new_decimal();
        let (to, a, b) = (
            self.decimal_parts(&out)?,
            self.decimal_parts(then)?,
            self.decimal_parts(otherwise)?,
        );
        self.line(format!(
            "selp.b64 {}, {}, {}, {};",
            out.reg, then.reg, otherwise.reg, cond.reg
        ));
        self.line(format!(
            "selp.b64 {}, {}, {}, {};",
            to[0], a[0], b[0], cond.reg
        ));
        self.line(format!(
            "selp.b32 {}, {}, {}, {};",
            to[1], a[1], b[1], cond.reg
        ));
        self.line(format!(
            "selp.b32 {}, {}, {}, {};",
            to[2], a[2], b[2], cond.reg
        ));
        Ok(out)
    }

    fn decimal_operand(&mut self, value: Value) -> Result<Value, PrintError> {
        if value.ty == Ty::Decimal {
            Ok(value)
        } else {
            Err(internal(
                "a decimal operation on a value that is not decimal",
            ))
        }
    }

    /// `Expr::Decimal { op, args }`.
    pub(crate) fn decimal(&mut self, op: DecimalOp, args: &[Expr]) -> Result<Value, PrintError> {
        let mut operands = Vec::with_capacity(args.len());
        for arg in args {
            operands.push(self.expr(arg)?);
        }
        match op {
            DecimalOp::Widen => {
                let [value] = &operands[..] else {
                    return Err(internal("widen takes one operand"));
                };
                if value.ty != Ty::I64 {
                    return Err(internal("widening a value that is not an i64"));
                }
                let out = self.new_decimal();
                let parts = self.decimal_parts(&out)?;
                self.line(format!("mov.u64 {}, {};", out.reg, value.reg));
                self.line(format!("shr.s64 {}, {}, 63;", parts[0], value.reg));
                self.line(format!("mov.u32 {}, 8;", parts[1]));
                self.line(format!("mov.u32 {}, 0;", parts[2]));
                Ok(out)
            }
            DecimalOp::FromInt => {
                let [value] = &operands[..] else {
                    return Err(internal("from_int takes one operand"));
                };
                if !matches!(value.ty, Ty::I64 | Ty::U64) {
                    return Err(internal("a decimal from a value that is not an i64 or u64"));
                }
                let high = self.reg(Class::Double);
                if value.ty == Ty::I64 {
                    self.line(format!("shr.s64 {high}, {}, 63;", value.reg));
                } else {
                    self.line(format!("mov.u64 {high}, 0;"));
                }
                let parts =
                    crate::decimal_asm::emit_kernel_from_int(self, [value.reg.clone(), high]);
                let out = Value::new(parts[0].clone(), Ty::Decimal);
                self.decimals.insert(
                    out.reg.clone(),
                    [parts[1].clone(), parts[2].clone(), parts[3].clone()],
                );
                Ok(out)
            }
            DecimalOp::Add | DecimalOp::Sub | DecimalOp::Mul | DecimalOp::Div => {
                let func = match op {
                    DecimalOp::Add => "kir_dec_add",
                    DecimalOp::Sub => "kir_dec_sub",
                    DecimalOp::Mul => "kir_dec_mul",
                    _ => "kir_dec_div",
                };
                let mut operands = operands.into_iter();
                let (Some(a), Some(b)) = (operands.next(), operands.next()) else {
                    return Err(internal("a binary decimal operation needs two operands"));
                };
                let (a, b) = (self.decimal_operand(a)?, self.decimal_operand(b)?);
                self.call_decimal(func, &[&a, &b], &[])
            }
            DecimalOp::Sqrt => {
                let [a]: [Value; 1] = operands
                    .try_into()
                    .map_err(|_| internal("sqrt takes one operand"))?;
                let a = self.decimal_operand(a)?;
                self.call_decimal("kir_dec_sqrt", &[&a], &[])
            }
            DecimalOp::Neg => {
                let Some(a) = operands.into_iter().next() else {
                    return Err(internal("a unary decimal operation needs an operand"));
                };
                let a = self.decimal_operand(a)?;
                let parts = self.decimal_parts(&a)?;
                let parts = crate::decimal_asm::emit_kernel_negate(
                    self,
                    [a.reg, parts[0].clone(), parts[1].clone(), parts[2].clone()],
                );
                let out = Value::new(parts[0].clone(), Ty::Decimal);
                self.decimals.insert(
                    out.reg.clone(),
                    [parts[1].clone(), parts[2].clone(), parts[3].clone()],
                );
                Ok(out)
            }
            DecimalOp::Store => {
                let Some(a) = operands.into_iter().next() else {
                    return Err(internal("a unary decimal operation needs an operand"));
                };
                let a = self.decimal_operand(a)?;
                self.call_decimal("kir_dec_store", &[&a], &[])
            }
            DecimalOp::Compare(compare) => {
                let mut operands = operands.into_iter();
                let (Some(a), Some(b)) = (operands.next(), operands.next()) else {
                    return Err(internal("a comparison needs two operands"));
                };
                let (a, b) = (self.decimal_operand(a)?, self.decimal_operand(b)?);
                self.module.decimal = true;
                let order = self.reg(Class::Word);
                self.line("{");
                self.line(".param .align 8 .b8 kir_a0[24];");
                self.line(".param .align 8 .b8 kir_a1[24];");
                self.line(".param .b32 kir_r;");
                self.store_decimal_param("kir_a0", &a)?;
                self.store_decimal_param("kir_a1", &b)?;
                self.line("call.uni (kir_r), kir_dec_cmp, (kir_a0, kir_a1);");
                self.line(format!("ld.param.b32 {order}, [kir_r];"));
                self.line("}");
                let name = match compare {
                    CompareOp::Eq => "eq",
                    CompareOp::Ne => "ne",
                    CompareOp::Lt => "lt",
                    CompareOp::Le => "le",
                    CompareOp::Gt => "gt",
                    CompareOp::Ge => "ge",
                };
                let out = self.fresh(Ty::Bool);
                self.line(format!("setp.{name}.s32 {}, {order}, 0;", out.reg));
                Ok(out)
            }
            DecimalOp::IsBad => {
                let Some(a) = operands.into_iter().next() else {
                    return Err(internal("is_bad needs an operand"));
                };
                let a = self.decimal_operand(a)?;
                let parts = self.decimal_parts(&a)?;
                let out = self.fresh(Ty::Bool);
                self.line(format!("setp.ne.u32 {}, {}, 0;", out.reg, parts[2]));
                Ok(out)
            }
            DecimalOp::ToInt { mode, to } => {
                let Some(a) = operands.into_iter().next() else {
                    return Err(internal("to_int needs an operand"));
                };
                let a = self.decimal_operand(a)?;
                let unsigned = match to {
                    ScalarType::I64 => 0,
                    ScalarType::U64 => 1,
                    _ => return Err(not_yet("a decimal to an integer that is not i64 or u64")),
                };
                self.call_decimal("kir_dec_to_int", &[&a], &[mode.code(), unsigned])
            }
            DecimalOp::Mantissa(to) => {
                let ty = match to {
                    ScalarType::I64 => Ty::I64,
                    ScalarType::U64 => Ty::U64,
                    _ => return Err(not_yet("a decimal mantissa that is not an i64 or u64")),
                };
                let Some(a) = operands.into_iter().next() else {
                    return Err(internal("mantissa needs an operand"));
                };
                let a = self.decimal_operand(a)?;
                let out = self.fresh(ty);
                self.line(format!("mov.u64 {}, {};", out.reg, a.reg));
                Ok(out)
            }
        }
    }
}

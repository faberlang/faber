//! `d64` arithmetic ([`radix_kir::ir::DecimalOp`]) on the CPU.
//!
//! A `Decimal128` value is one pointer to its 24 bytes (a snapshot cell, an
//! argument or a stack slot; see [`super::values`]). Each operation is a call
//! to a runtime function of this module, which reads its operands from their
//! bytes, applies the reference meaning of [`radix_kir::decimal`] (the same
//! functions the oracle checks every printer against) and writes the result's
//! bytes into a fresh stack slot. The sticky `bad` word is read in place
//! (`IsBad`), as is the low mantissa word (`Mantissa`).

use super::internal;
use super::lane::Lane;
use super::values::Val;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Value, types};
use cranelift_module::{Linkage, Module};
use radix_kir::decimal::{self, Decimal};
use radix_kir::ir::{CompareOp, DecimalOp, Expr};
use radix_kir::printer::PrintError;
use radix_kir::types::{ScalarType, Type};

/// The byte offset of the sticky `bad` word.
const BAD_OFFSET: i32 = 20;

/// The operation codes of [`faber_kir_dec_op`].
const ADD: i32 = 0;
const SUB: i32 = 1;
const MUL: i32 = 2;
const DIV: i32 = 3;
const NEG: i32 = 4;
const STORE: i32 = 5;
const SQRT: i32 = 6;

type Bytes = [u8; 24];

unsafe fn read(at: *const Bytes) -> Decimal {
    // SAFETY: the printer passes pointers to 24 live bytes (a stack slot or a cell).
    Decimal::from_bytes(unsafe { std::ptr::read_unaligned(at) })
}

unsafe fn write(at: *mut Bytes, value: Decimal) {
    // SAFETY: as `read`; the destination is a fresh 24-byte slot.
    unsafe { std::ptr::write_unaligned(at, value.to_bytes()) };
}

extern "C" fn faber_kir_dec_widen(out: *mut Bytes, stored: i64) {
    unsafe { write(out, decimal::widen(stored)) };
}

extern "C" fn faber_kir_dec_from_int(out: *mut Bytes, word: i64, unsigned: i32) {
    let value = if unsigned != 0 {
        i128::from(word as u64)
    } else {
        i128::from(word)
    };
    unsafe { write(out, decimal::from_integer(value)) };
}

extern "C" fn faber_kir_dec_op(op: i32, out: *mut Bytes, a: *const Bytes, b: *const Bytes) {
    let (a, b) = unsafe { (read(a), read(b)) };
    let result = match op {
        ADD => decimal::add(a, b),
        SUB => decimal::sub(a, b),
        MUL => decimal::mul(a, b),
        DIV => decimal::div(a, b),
        NEG => decimal::neg(a),
        SQRT => decimal::sqrt(a),
        _ => decimal::store(a),
    };
    unsafe { write(out, result) };
}

/// -1, 0 or 1.
extern "C" fn faber_kir_dec_compare(a: *const Bytes, b: *const Bytes) -> i32 {
    let (a, b) = unsafe { (read(a), read(b)) };
    decimal::compare(a, b) as i32
}

extern "C" fn faber_kir_dec_to_int(out: *mut Bytes, a: *const Bytes, mode: i32, unsigned: i32) {
    let a = unsafe { read(a) };
    let mode = u32::try_from(mode)
        .ok()
        .and_then(decimal::DecimalRounding::from_code)
        .unwrap_or(decimal::DecimalRounding::Trunc);
    unsafe { write(out, decimal::to_integer(a, mode, unsigned != 0)) };
}

/// The runtime functions a kernel with `d64` arithmetic imports.
pub(super) fn symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("faber_kir_dec_widen", faber_kir_dec_widen as *const u8),
        (
            "faber_kir_dec_from_int",
            faber_kir_dec_from_int as *const u8,
        ),
        ("faber_kir_dec_op", faber_kir_dec_op as *const u8),
        ("faber_kir_dec_compare", faber_kir_dec_compare as *const u8),
        ("faber_kir_dec_to_int", faber_kir_dec_to_int as *const u8),
    ]
}

impl Lane<'_, '_> {
    /// `Expr::Decimal { op, args }`.
    pub fn decimal(&mut self, op: DecimalOp, args: &[Expr]) -> Result<Val, PrintError> {
        let values = args
            .iter()
            .map(|arg| self.expr(arg))
            .collect::<Result<Vec<_>, _>>()?;
        let flags = MemFlagsData::new();
        match op {
            DecimalOp::Widen => {
                let out = self.new_slot(&Type::Decimal128);
                self.dec_call(
                    "faber_kir_dec_widen",
                    &[self.pointer, types::I64],
                    &[out, values[0].one()],
                );
                Ok(wide(out))
            }
            DecimalOp::FromInt => {
                let unsigned = values[0].scalar_type() == Some(ScalarType::U64);
                let out = self.new_slot(&Type::Decimal128);
                let flag = self.b.ins().iconst(types::I32, i64::from(unsigned));
                self.dec_call(
                    "faber_kir_dec_from_int",
                    &[self.pointer, types::I64, types::I32],
                    &[out, values[0].one(), flag],
                );
                Ok(wide(out))
            }
            DecimalOp::Add | DecimalOp::Sub | DecimalOp::Mul | DecimalOp::Div => {
                let code = match op {
                    DecimalOp::Add => ADD,
                    DecimalOp::Sub => SUB,
                    DecimalOp::Mul => MUL,
                    _ => DIV,
                };
                Ok(self.dec_binary(code, values[0].one(), values[1].one()))
            }
            DecimalOp::Neg => Ok(self.dec_binary(NEG, values[0].one(), values[0].one())),
            DecimalOp::Store => Ok(self.dec_binary(STORE, values[0].one(), values[0].one())),
            DecimalOp::Sqrt => Ok(self.dec_binary(SQRT, values[0].one(), values[0].one())),
            DecimalOp::Compare(compare) => {
                let order = self.dec_call(
                    "faber_kir_dec_compare",
                    &[self.pointer, self.pointer],
                    &[values[0].one(), values[1].one()],
                );
                let order = order.ok_or_else(|| internal("a decimal compare with no result"))?;
                let zero = self.b.ins().iconst(types::I32, 0);
                let code = match compare {
                    CompareOp::Eq => IntCC::Equal,
                    CompareOp::Ne => IntCC::NotEqual,
                    CompareOp::Lt => IntCC::SignedLessThan,
                    CompareOp::Le => IntCC::SignedLessThanOrEqual,
                    CompareOp::Gt => IntCC::SignedGreaterThan,
                    CompareOp::Ge => IntCC::SignedGreaterThanOrEqual,
                };
                Ok(Val::boolean(self.b.ins().icmp(code, order, zero)))
            }
            DecimalOp::IsBad => {
                let flag = self
                    .b
                    .ins()
                    .load(types::I32, flags, values[0].one(), BAD_OFFSET);
                let zero = self.b.ins().iconst(types::I32, 0);
                Ok(Val::boolean(self.b.ins().icmp(IntCC::NotEqual, flag, zero)))
            }
            DecimalOp::ToInt { mode, to } => {
                let out = self.new_slot(&Type::Decimal128);
                let mode = self.b.ins().iconst(types::I32, i64::from(mode.code()));
                let unsigned = self
                    .b
                    .ins()
                    .iconst(types::I32, i64::from(to == ScalarType::U64));
                self.dec_call(
                    "faber_kir_dec_to_int",
                    &[self.pointer, self.pointer, types::I32, types::I32],
                    &[out, values[0].one(), mode, unsigned],
                );
                Ok(wide(out))
            }
            DecimalOp::Mantissa(to) => {
                let word = self.b.ins().load(types::I64, flags, values[0].one(), 0);
                Ok(Val::scalar(to, word))
            }
        }
    }

    fn dec_binary(&mut self, code: i32, a: Value, b: Value) -> Val {
        let out = self.new_slot(&Type::Decimal128);
        let code = self.b.ins().iconst(types::I32, i64::from(code));
        self.dec_call(
            "faber_kir_dec_op",
            &[types::I32, self.pointer, self.pointer, self.pointer],
            &[code, out, a, b],
        );
        wide(out)
    }

    /// Call the runtime function `name` (imported on first use).
    fn dec_call(&mut self, name: &str, params: &[types::Type], args: &[Value]) -> Option<Value> {
        let reference = if let Some(reference) = self.libm.get(name) {
            *reference
        } else {
            let mut signature = self.module.make_signature();
            for param in params {
                signature.params.push(AbiParam::new(*param));
            }
            if name == "faber_kir_dec_compare" {
                signature.returns.push(AbiParam::new(types::I32));
            }
            let id = self
                .module
                .declare_function(name, Linkage::Import, &signature)
                .expect("a decimal runtime import has one signature");
            let reference = self.module.declare_func_in_func(id, self.b.func);
            self.libm.insert(name.to_owned(), reference);
            reference
        };
        let call = self.b.ins().call(reference, args);
        self.b.inst_results(call).first().copied()
    }
}

fn wide(slot: Value) -> Val {
    Val {
        ty: Type::Decimal128,
        parts: vec![slot],
    }
}

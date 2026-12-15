//! Packed buffers, the integer dot product and half-float widening for the
//! Cranelift KIR printer.
//!
//! A `Packed` buffer parameter is a byte-addressed read-only row (`U8` cells).
//! `PackedLoad` reads 1, 2 or 4 bounds-checked bytes and joins them
//! little-endian into a `u32`. `IntDot` expands the four signed/unsigned byte
//! lanes into exact `i32` accumulation. `FloatFromBits` shifts `bf16` into the
//! high half of an `f32`, and widens `f16` through `radix_kir::semantics::half_to_f32`.

use super::lane::{Cell, Lane};
use super::values::Val;
use super::{impossible, internal, not_yet};
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{Linkage, Module};
use radix_kir::ir::{Expr, FloatBits, Place, Rounding};
use radix_kir::printer::PrintError;
use radix_kir::types::{AccessWidth, ScalarType};

const HALF_TO_F32: &str = "faber_kir_half_to_f32";
const F32_TO_HALF: &str = "faber_kir_f32_to_half";
const F16_FMA: &str = "faber_kir_f16_fma";

extern "C" fn faber_kir_f16_fma(a: f32, b: f32, c: f32) -> f32 {
    radix_types::FloatFormat::F16.fma(f64::from(a), f64::from(b), f64::from(c)) as f32
}

extern "C" fn faber_kir_half_to_f32(word: u32) -> f32 {
    radix_kir::semantics::half_to_f32(u16::try_from(word & 0xffff).unwrap_or(0))
}

extern "C" fn faber_kir_f32_to_half(x: f32) -> u32 {
    u32::from(radix_kir::semantics::f32_to_f16(
        x,
        radix_kir::ir::Rounding::NearestEven,
    ))
}

/// Runtime helper symbols for packed / half-float operations.
pub(super) fn symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (HALF_TO_F32, faber_kir_half_to_f32 as *const u8),
        (F32_TO_HALF, faber_kir_f32_to_half as *const u8),
        (F16_FMA, faber_kir_f16_fma as *const u8),
    ]
}

impl Lane<'_, '_> {
    /// `width` bounds-checked bytes of a packed buffer, little-endian into `u32`.
    pub(super) fn packed_load(
        &mut self,
        from: &Place,
        width: AccessWidth,
    ) -> Result<Val, PrintError> {
        let Place::Buffer { .. } = from else {
            return Err(internal("a packed load outside a buffer parameter"));
        };
        let (address, cell) = self.cell_address(from, width, false)?;
        let Cell::Scalar(ScalarType::U8) = cell else {
            return Err(internal("a packed load on a buffer that is not packed"));
        };
        let mut word: Option<Value> = None;
        for byte in 0..width.lanes() {
            let offset =
                // target: a Cranelift memory offset is a 32-bit signed immediate
                i32::try_from(byte).map_err(|_| impossible("an access offset beyond 2^31"))?;
            let loaded = self
                .b
                .ins()
                .uload8(types::I64, MemFlagsData::new(), address, offset);
            let placed = if byte == 0 {
                loaded
            } else {
                self.b.ins().ishl_imm_u(loaded, i64::from(8 * byte))
            };
            word = Some(match word {
                None => placed,
                Some(low) => self.b.ins().bor(low, placed),
            });
        }
        let word = word.ok_or_else(|| internal("a packed load of no bytes"))?;
        Ok(Val::int(ScalarType::U32, word))
    }

    /// `acc` plus the four-lane integer dot product of `a` and `b`.
    pub(super) fn int_dot(
        &mut self,
        (a, b, acc): (&Expr, &Expr, &Expr),
        (a_signed, b_signed): (bool, bool),
    ) -> Result<Val, PrintError> {
        let (a, b, acc) = (self.expr(a)?, self.expr(b)?, self.expr(acc)?);
        if a.scalar_type() != Some(ScalarType::U32)
            || b.scalar_type() != Some(ScalarType::U32)
            || acc.scalar_type() != Some(ScalarType::I32)
        {
            return Err(not_yet(
                "an integer dot of anything but u32 words and an i32 accumulator",
            ));
        }
        let (a, b, mut sum) = (a.one(), b.one(), acc.one());
        for lane in 0..4i64 {
            let extract = |builder: &mut FunctionBuilder<'_>, word: Value, signed: bool| {
                let shifted = if lane == 0 {
                    word
                } else {
                    builder.ins().ushr_imm_u(word, 8 * lane)
                };
                let byte = builder.ins().ireduce(types::I8, shifted);
                if signed {
                    builder.ins().sextend(types::I64, byte)
                } else {
                    builder.ins().uextend(types::I64, byte)
                }
            };
            let x = extract(&mut self.b, a, a_signed);
            let y = extract(&mut self.b, b, b_signed);
            let product = self.b.ins().imul(x, y);
            sum = self.b.ins().iadd(sum, product);
        }
        let low = self.b.ins().ireduce(types::I32, sum);
        let exact = self.b.ins().sextend(types::I64, low);
        Ok(Val::int(ScalarType::I32, exact))
    }

    /// A 16-bit float widened from the low half of the `u32` word `bits`.
    pub(super) fn float_from_bits(
        &mut self,
        bits: &Expr,
        format: FloatBits,
    ) -> Result<Val, PrintError> {
        let bits = self.expr(bits)?;
        if bits.scalar_type() != Some(ScalarType::U32) {
            return Err(not_yet("a float widened from anything but a u32 word"));
        }
        let raw = bits.one();
        let value = match format {
            FloatBits::Brain => {
                let low = self.b.ins().band_imm_u(raw, 0xffff);
                let high = self.b.ins().ishl_imm_u(low, 16);
                let word = self.b.ins().ireduce(types::I32, high);
                self.b.ins().bitcast(types::F32, MemFlagsData::new(), word)
            }
            FloatBits::Half => {
                let word = self.b.ins().ireduce(types::I32, raw);
                self.call_half_to_f32(word)
            }
        };
        Ok(Val::scalar(ScalarType::F32, value))
    }

    /// An `f32` rounded (nearest-even) to a 16-bit float in the low 16 bits
    /// of a `u32` word (high bits zero).
    pub(super) fn float_to_bits(
        &mut self,
        value: &Expr,
        format: FloatBits,
    ) -> Result<Val, PrintError> {
        let value = self.expr(value)?;
        if value.scalar_type() != Some(ScalarType::F32) {
            return Err(not_yet("float to bits of anything but an f32"));
        }
        let x = value.one();
        let word = match format {
            FloatBits::Half => {
                let raw = self.call_f32_to_half(x);
                let low = self.b.ins().ireduce(types::I16, raw);
                self.b.ins().uextend(types::I64, low)
            }
            FloatBits::Brain => {
                let raw = self.bf16_bits(x, Rounding::NearestEven);
                let low = self.b.ins().ireduce(types::I16, raw);
                self.b.ins().uextend(types::I64, low)
            }
        };
        Ok(Val::int(ScalarType::U32, word))
    }

    /// Widen an IEEE binary16 bit pattern in the low 16 bits of `word_i32` to `f32`.
    pub(super) fn call_half_to_f32(&mut self, word_i32: Value) -> Value {
        self.call_half_helper(HALF_TO_F32, types::I32, types::F32, word_i32)
    }

    /// Round an `f32` to IEEE binary16 bits in the low 16 bits of an `i32`.
    pub(super) fn call_f32_to_half(&mut self, x: Value) -> Value {
        self.call_half_helper(F32_TO_HALF, types::F32, types::I32, x)
    }

    pub(super) fn call_f16_fma(
        &mut self,
        a: Value,
        b: Value,
        c: Value,
    ) -> Result<Value, PrintError> {
        let reference = if let Some(reference) = self.libm.get(F16_FMA) {
            *reference
        } else {
            let mut signature = self.module.make_signature();
            for _ in 0..3 {
                signature.params.push(AbiParam::new(types::F32));
            }
            signature.returns.push(AbiParam::new(types::F32));
            let id = self
                .module
                .declare_function(F16_FMA, Linkage::Import, &signature)
                .map_err(|error| internal(format!("half fma helper declaration: {error}")))?;
            let reference = self.module.declare_func_in_func(id, self.b.func);
            self.libm.insert(F16_FMA.to_owned(), reference);
            reference
        };
        let call = self.b.ins().call(reference, &[a, b, c]);
        Ok(self.b.inst_results(call)[0])
    }

    fn call_half_helper(
        &mut self,
        name: &str,
        param: types::Type,
        ret: types::Type,
        arg: Value,
    ) -> Value {
        let reference = if let Some(reference) = self.libm.get(name) {
            *reference
        } else {
            let mut signature = self.module.make_signature();
            signature.params.push(AbiParam::new(param));
            signature.returns.push(AbiParam::new(ret));
            let id = self
                .module
                .declare_function(name, Linkage::Import, &signature)
                .expect("half-float helper has one fixed signature");
            let reference = self.module.declare_func_in_func(id, self.b.func);
            self.libm.insert(name.to_owned(), reference);
            reference
        };
        let call = self.b.ins().call(reference, &[arg]);
        self.b.inst_results(call)[0]
    }
}

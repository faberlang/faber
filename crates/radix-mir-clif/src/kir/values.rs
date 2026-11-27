//! Values of the KIR lowering: a KIR type and the Cranelift values that carry it.
//!
//! * integers and raw bits: one `i64`. An integer is its exact value, except
//!   that a `u64`-typed value is the unsigned 64-bit pattern (exact up to
//!   `2^64 - 1`); a result that leaves its type's carrier range is a fatal
//!   arithmetic status. Raw bits are the masked bit pattern;
//! * `f32` and `f64`: one native float;
//! * `bool`: one `i8` holding 0 or 1;
//! * a vector: four `f32` lanes travel packed in one `f32x4` value (a
//!   four-wide access is one vector load or store and an `Fma` is one vector
//!   fused multiply-add); every other vector is one carrier per lane;
//! * a record or `Decimal128`: one pointer to its bytes (a snapshot cell, an
//!   argument, or a stack slot).

use super::impossible;
use cranelift_codegen::ir::{Value, types};
use radix_kir::printer::PrintError;
use radix_kir::semantics::{bits_width, integer_range};
use radix_kir::types::{ScalarType, Type, VectorWidth};

/// A KIR value and its carriers.
#[derive(Clone, Debug)]
pub(super) struct Val {
    pub ty: Type,
    pub parts: Vec<Value>,
}

impl Val {
    pub fn scalar(ty: ScalarType, value: Value) -> Self {
        Self {
            ty: Type::Scalar(ty),
            parts: vec![value],
        }
    }

    pub fn int(ty: ScalarType, value: Value) -> Self {
        Self::scalar(ty, value)
    }

    pub fn boolean(value: Value) -> Self {
        Self::scalar(ScalarType::Bool, value)
    }

    /// The single carrier of a scalar or aggregate value.
    pub fn one(&self) -> Value {
        self.parts[0]
    }

    /// The scalar type of a scalar value.
    pub fn scalar_type(&self) -> Option<ScalarType> {
        match self.ty {
            Type::Scalar(scalar) => Some(scalar),
            _ => None,
        }
    }

    pub fn is_aggregate(&self) -> bool {
        matches!(self.ty, Type::Record(_) | Type::Decimal128)
    }
}

pub(super) fn is_integer(ty: ScalarType) -> bool {
    integer_range(ty).is_some()
}

/// Whether values of `ty` are unsigned 64-bit patterns rather than exact signed words.
pub(super) fn is_u64(ty: ScalarType) -> bool {
    ty == ScalarType::U64
}

/// Whether a vector value travels in one Cranelift `f32x4` value rather than
/// one carrier per lane: four `f32` lanes, the shape a wide `f32` access loads
/// and a four-lane `Fma` fuses.
pub(super) fn is_packed_vector(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Vector {
            elem: ScalarType::F32,
            width: VectorWidth::W4,
        }
    )
}

pub(super) fn is_bits(ty: ScalarType) -> bool {
    bits_width(ty).is_some()
}

/// The Cranelift carrier of a scalar value, or the reason it has none.
pub(super) fn scalar_carrier(ty: ScalarType) -> Result<types::Type, PrintError> {
    match ty {
        ScalarType::F32 => Ok(types::F32),
        ScalarType::F64 => Ok(types::F64),
        ScalarType::Bool => Ok(types::I8),
        // language: f16 and bf16 are storage only
        ScalarType::F16 => Err(impossible("an f16 value (f16 is storage only)")),
        ScalarType::Bf16 => Err(impossible("a bf16 value (bf16 is storage only)")),
        _ => Ok(types::I64),
    }
}

/// The carriers of a value of `ty`, in part order.
pub(super) fn carriers(ty: &Type) -> Result<Vec<types::Type>, PrintError> {
    match ty {
        Type::Scalar(scalar) => Ok(vec![scalar_carrier(*scalar)?]),
        Type::Vector { .. } if is_packed_vector(ty) => Ok(vec![types::F32X4]),
        Type::Vector { elem, width } => Ok(vec![scalar_carrier(*elem)?; width.lanes() as usize]),
        Type::Record(_) | Type::Decimal128 => Ok(vec![types::I64]),
    }
}

/// The mask of a raw-bits type's width.
pub(super) fn bits_mask(ty: ScalarType) -> i64 {
    match bits_width(ty) {
        Some(64) | None => -1,
        Some(width) => (1i64 << width) - 1,
    }
}

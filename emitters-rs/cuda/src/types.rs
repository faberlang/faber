//! Value types and registers for the PTX printer.
//!
//! Every KIR value lives in one PTX virtual register of a class. Integers of
//! either signedness share the 32-bit `%r` class (the instruction names the
//! signedness), floats have their own classes, bools are predicates. The
//! integers narrower than 32 bits are cell types only: a load widens one
//! exactly into a 32-bit value (sign- or zero-extended), a store writes its low
//! bytes, and no value of a narrow type is ever computed on ([`Ty::value`]). A
//! constant is never an immediate operand: it is moved into a register first,
//! which `ptxas` folds away, so no instruction ever depends on which of its
//! operands may be an immediate.

use radix_kir::printer::PrintError;
use radix_kir::types::{ScalarType, Type};

/// The value and storage types the printer handles. `F16` and `Bf16` are
/// storage only: a load widens them to `f32` exactly, and a store narrows a
/// float to them, so no `f16` or `bf16` value is ever computed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Ty {
    F32,
    F64,
    F16,
    Bf16,
    /// A narrow integer cell: 8 or 16 bits, loaded exactly into a 32-bit value.
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
    /// A `d64` expression value (KIR `Decimal128`): four registers, the
    /// mantissa's low and high words, the scale and the sticky `bad` flag. The
    /// value's register is the low word; the rest are in
    /// `KernelPrinter::decimals`.
    Decimal,
}

/// A register class: the prefix and declared type of a family of registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    /// `%p`: predicates.
    Pred,
    /// `%h`: 16-bit raw storage (the `bf16` halves).
    Half,
    /// `%r`: 32-bit integers.
    Word,
    /// `%f`: `f32`.
    Float,
    /// `%rd`: 64-bit integers and addresses.
    Double,
    /// `%fd`: `f64`.
    Wide,
}

impl Class {
    pub(crate) const ALL: [Self; 6] = [
        Self::Pred,
        Self::Half,
        Self::Word,
        Self::Float,
        Self::Double,
        Self::Wide,
    ];

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Pred => 0,
            Self::Half => 1,
            Self::Word => 2,
            Self::Float => 3,
            Self::Double => 4,
            Self::Wide => 5,
        }
    }

    pub(crate) const fn prefix(self) -> &'static str {
        match self {
            Self::Pred => "%p",
            Self::Half => "%h",
            Self::Word => "%r",
            Self::Float => "%f",
            Self::Double => "%rd",
            Self::Wide => "%fd",
        }
    }

    pub(crate) const fn declared(self) -> &'static str {
        match self {
            Self::Pred => ".pred",
            Self::Half => ".b16",
            Self::Word => ".b32",
            Self::Float => ".f32",
            Self::Double => ".b64",
            Self::Wide => ".f64",
        }
    }
}

impl Ty {
    pub(crate) fn of_scalar(ty: ScalarType) -> Result<Self, PrintError> {
        match ty {
            ScalarType::F32 => Ok(Self::F32),
            ScalarType::F64 => Ok(Self::F64),
            ScalarType::F16 => Ok(Self::F16),
            ScalarType::Bf16 => Ok(Self::Bf16),
            ScalarType::I8 => Ok(Self::I8),
            ScalarType::U8 => Ok(Self::U8),
            ScalarType::I16 => Ok(Self::I16),
            ScalarType::U16 => Ok(Self::U16),
            ScalarType::I32 => Ok(Self::I32),
            ScalarType::U32 => Ok(Self::U32),
            ScalarType::I64 => Ok(Self::I64),
            ScalarType::U64 => Ok(Self::U64),
            ScalarType::Bool => Ok(Self::Bool),
            other => Err(crate::not_yet(format!("type {other}"))),
        }
    }

    pub(crate) fn of_type(ty: &Type) -> Result<Self, PrintError> {
        match ty {
            Type::Scalar(scalar) => Self::of_scalar(*scalar),
            other => Err(crate::not_yet(format!("type {other}"))),
        }
    }

    /// The value type a cell of this type loads as: everything but
    /// storage-only `f16` and `bf16`, with a narrow integer widened exactly to
    /// the 32-bit type of its signedness.
    pub(crate) fn value(self) -> Result<Self, PrintError> {
        match self {
            // language: f16 and bf16 are storage only
            Self::F16 => Err(crate::impossible("an f16 value (f16 is storage only)")),
            Self::Bf16 => Err(crate::impossible("a bf16 value (bf16 is storage only)")),
            Self::I8 | Self::I16 => Ok(Self::I32),
            Self::U8 | Self::U16 => Ok(Self::U32),
            other => Ok(other),
        }
    }

    /// Whether this is an 8- or 16-bit integer cell type.
    pub(crate) const fn is_narrow(self) -> bool {
        matches!(self, Self::I8 | Self::U8 | Self::I16 | Self::U16)
    }

    /// The register class a value of this type lives in.
    pub(crate) const fn class(self) -> Class {
        match self {
            Self::F32 => Class::Float,
            Self::F64 => Class::Wide,
            Self::F16 | Self::Bf16 => Class::Half,
            Self::I8 | Self::U8 | Self::I16 | Self::U16 | Self::I32 | Self::U32 => Class::Word,
            Self::I64 | Self::U64 | Self::Decimal => Class::Double,
            Self::Bool => Class::Pred,
        }
    }

    /// The PTX type suffix of an instruction on this type (without the dot).
    pub(crate) const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 | Self::Bf16 => "b16",
            Self::I8 => "s8",
            Self::U8 => "u8",
            Self::I16 => "s16",
            Self::U16 => "u16",
            Self::I32 => "s32",
            Self::U32 => "u32",
            Self::I64 => "s64",
            Self::U64 => "u64",
            Self::Bool => "pred",
            Self::Decimal => "b64",
        }
    }

    /// The KIR spelling.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::Decimal => "decimal128",
        }
    }

    /// The width in bytes of one element in memory.
    pub(crate) const fn bytes(self) -> u32 {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 2,
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::Decimal => 24,
        }
    }

    pub(crate) const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub(crate) const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::U8
                | Self::I16
                | Self::U16
                | Self::I32
                | Self::U32
                | Self::I64
                | Self::U64
        )
    }

    pub(crate) const fn is_number(self) -> bool {
        !matches!(self, Self::Bool | Self::Decimal)
    }

    /// Whether the type is held in a 32-bit integer register.
    pub(crate) const fn is_word(self) -> bool {
        matches!(self, Self::I32 | Self::U32)
    }

    /// Whether the type is held in a 64-bit integer register.
    pub(crate) const fn is_double_word(self) -> bool {
        matches!(self, Self::I64 | Self::U64)
    }
}

/// A computed value: the register that holds it and its type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Value {
    pub(crate) reg: String,
    pub(crate) ty: Ty,
}

impl Value {
    pub(crate) fn new(reg: impl Into<String>, ty: Ty) -> Self {
        Self {
            reg: reg.into(),
            ty,
        }
    }
}

/// A float literal in PTX's exact hexadecimal form.
pub(crate) fn float_literal(value: f32) -> String {
    format!("0f{:08X}", value.to_bits())
}

/// A double literal in PTX's exact hexadecimal form.
pub(crate) fn double_literal(value: f64) -> String {
    format!("0d{:016X}", value.to_bits())
}

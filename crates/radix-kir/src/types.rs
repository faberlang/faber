//! KIR value and storage types.
//!
//! * **Scalars:** `f32`, `f64`, `bf16` (storage only: it is converted, never
//!   computed on), `i8`..`i64`, `u8`..`u64`, `bool`, and the raw-bits types
//!   `b8`..`b64`. Raw bits are their own domain: bitwise operations act at the
//!   type's width, ordering is unsigned, and there is no arithmetic.
//! * **Vectors:** `vector<T, 2|4>`.
//! * **Records:** a KIR-owned layout (`size`, `align`, named fields at byte
//!   offsets). Lowering builds them from the host layout resolver; the device
//!   fault record and the ordered-partial `{value, coordinates, seen}` shape
//!   are records too.
//! * **`Decimal128`:** the carrier for `d64` accumulation. A stored `d64` stays
//!   an `i64` mantissa with its scale; an expression value is a 128-bit
//!   two's-complement value, the scale it is at, and a sticky `bad` flag that
//!   the store (or a comparison) turns into a device fault.
//! * **`Packed`:** sub-byte quantized buffer elements, `bits` per value with
//!   `block` values sharing one scale block.
//!
//! A printer that cannot lower one of these types yet refuses the program by
//! name (see [`crate::capability`]).

use std::fmt;

/// A scalar type.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ScalarType {
    F32,
    F64,
    /// Storage only: loads convert to `f32` exactly, stores convert with a
    /// stated rounding.
    F16,
    /// Storage only: loads convert to `f32` exactly, stores convert with a
    /// stated rounding.
    Bf16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
    /// Raw bits of the stated width. Not numbers.
    B8,
    B16,
    B32,
    B64,
}

impl ScalarType {
    /// The type's name as the dump prints it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::B8 => "b8",
            Self::B16 => "b16",
            Self::B32 => "b32",
            Self::B64 => "b64",
        }
    }

    /// Storage size in bytes (`bool` is one byte in memory).
    pub const fn size_bytes(self) -> u32 {
        match self {
            Self::I8 | Self::U8 | Self::Bool | Self::B8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 | Self::B16 => 2,
            Self::F32 | Self::I32 | Self::U32 | Self::B32 => 4,
            Self::F64 | Self::I64 | Self::U64 | Self::B64 => 8,
        }
    }

    /// Whether the type is a floating-point type (`f16` and `bf16` included).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::F16 | Self::Bf16)
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The lane count of a vector type.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum VectorWidth {
    W2,
    W4,
}

impl VectorWidth {
    /// The number of lanes.
    pub const fn lanes(self) -> u32 {
        match self {
            Self::W2 => 2,
            Self::W4 => 4,
        }
    }
}

/// The width of a memory access or of a `Dot`: one, two or four elements.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum AccessWidth {
    W1,
    W2,
    W4,
}

impl AccessWidth {
    /// The number of elements.
    pub const fn lanes(self) -> u32 {
        match self {
            Self::W1 => 1,
            Self::W2 => 2,
            Self::W4 => 4,
        }
    }
}

/// One field of a [`Record`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Field {
    pub name: String,
    /// Byte offset from the start of the record.
    pub offset: u32,
    pub ty: Type,
}

/// A KIR-owned record layout.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Record {
    /// A diagnostic name; two records are the same type when equal as a whole.
    pub name: String,
    pub size: u32,
    pub align: u32,
    pub fields: Vec<Field>,
}

impl Record {
    /// The ordered-partial record `{value, coordinates, seen}` that ordered
    /// folds (`ArgMax`, `ArgMin`, ordered `Max`/`Min`) carry between stages.
    ///
    /// Fields in order: `value` (the scalar), `coordinate0`..`coordinateN` (one
    /// `u32` per source axis; none for plain `Max`/`Min`), then `seen` (a `u32`
    /// flag, because a bool is not a safe cross-target storage type). The
    /// value is widened to at least four bytes and the record is padded to its
    /// alignment.
    pub fn ordered_partial(name: &str, value: ScalarType, coordinates: u8) -> Self {
        let value_ty = match value {
            ScalarType::F64
            | ScalarType::I64
            | ScalarType::U64
            | ScalarType::B64
            | ScalarType::F32
            | ScalarType::I32
            | ScalarType::U32
            | ScalarType::B32 => value,
            _ => ScalarType::U32,
        };
        let align = value_ty.size_bytes().max(4);
        let mut fields = vec![Field {
            name: "value".into(),
            offset: 0,
            ty: Type::Scalar(value_ty),
        }];
        let mut offset = value_ty.size_bytes();
        for axis in 0..coordinates {
            fields.push(Field {
                name: format!("coordinate{axis}"),
                offset,
                ty: Type::Scalar(ScalarType::U32),
            });
            offset += 4;
        }
        fields.push(Field {
            name: "seen".into(),
            offset,
            ty: Type::Scalar(ScalarType::U32),
        });
        offset += 4;
        let size = offset.div_ceil(align) * align;
        Self {
            name: name.into(),
            size,
            align,
            fields,
        }
    }

    /// Whether every field lies inside the record, is aligned for its type,
    /// the record is at least as aligned as each field (so a record nested at
    /// its own alignment keeps its fields aligned), field names are unique,
    /// and the record's size is a multiple of its alignment. Fields may not
    /// overlap.
    pub fn is_consistent(&self) -> bool {
        if self.align == 0 || !self.align.is_power_of_two() || !self.size.is_multiple_of(self.align)
        {
            return false;
        }
        let mut spans: Vec<(u64, u64)> = Vec::new();
        let mut names = std::collections::HashSet::new();
        for field in &self.fields {
            let (size, align) = (
                u64::from(field.ty.size_bytes()),
                u64::from(field.ty.align_bytes()),
            );
            let offset = u64::from(field.offset);
            if align == 0
                || align > u64::from(self.align)
                || !offset.is_multiple_of(align)
                || offset + size > u64::from(self.size)
                || !names.insert(field.name.as_str())
            {
                return false;
            }
            spans.push((offset, offset + size));
        }
        spans.sort_unstable();
        spans.windows(2).all(|pair| pair[0].1 <= pair[1].0)
    }
}

/// A value type.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Type {
    Scalar(ScalarType),
    Vector {
        elem: ScalarType,
        width: VectorWidth,
    },
    Record(Record),
    /// The `d64` accumulation carrier: a 128-bit value, a scale and a sticky
    /// `bad` flag. Occupies [`DECIMAL128_BYTES`] bytes in memory.
    Decimal128,
}

/// Size of a [`Type::Decimal128`] in memory: two 64-bit words for the value,
/// a 32-bit scale and a 32-bit flag word.
pub const DECIMAL128_BYTES: u32 = 24;

impl Type {
    /// Storage size in bytes.
    pub fn size_bytes(&self) -> u32 {
        match self {
            Self::Scalar(scalar) => scalar.size_bytes(),
            Self::Vector { elem, width } => elem.size_bytes() * width.lanes(),
            Self::Record(record) => record.size,
            Self::Decimal128 => DECIMAL128_BYTES,
        }
    }

    /// Storage alignment in bytes.
    pub fn align_bytes(&self) -> u32 {
        match self {
            Self::Scalar(scalar) => scalar.size_bytes(),
            Self::Vector { elem, width } => elem.size_bytes() * width.lanes(),
            Self::Record(record) => record.align,
            Self::Decimal128 => 8,
        }
    }

    /// Whether the type contains `f64` (a target feature some GPUs lack).
    pub fn mentions_f64(&self) -> bool {
        match self {
            Self::Scalar(scalar) => *scalar == ScalarType::F64,
            Self::Vector { elem, .. } => *elem == ScalarType::F64,
            Self::Record(record) => record.fields.iter().any(|field| field.ty.mentions_f64()),
            Self::Decimal128 => false,
        }
    }
}

impl From<ScalarType> for Type {
    fn from(scalar: ScalarType) -> Self {
        Self::Scalar(scalar)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(scalar) => write!(f, "{scalar}"),
            Self::Vector { elem, width } => write!(f, "vector<{elem}, {}>", width.lanes()),
            Self::Record(record) => write!(f, "record {}", record.name),
            Self::Decimal128 => f.write_str("decimal128"),
        }
    }
}

/// A packed quantized buffer element: `bits` (1 to 16) per value, `block`
/// values per scale block. The buffer is a byte stream the program reads only
/// through [`Expr::PackedLoad`](crate::ir::Expr::PackedLoad); where a block's
/// scales and values sit in it is the builder's, so no format lives here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Packed {
    pub bits: u8,
    pub block: u32,
}

/// The element type of a buffer: a value type, or packed sub-byte storage.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ElemType {
    Value(Type),
    Packed(Packed),
}

impl From<ScalarType> for ElemType {
    fn from(scalar: ScalarType) -> Self {
        Self::Value(Type::Scalar(scalar))
    }
}

impl fmt::Display for ElemType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(ty) => write!(f, "{ty}"),
            Self::Packed(packed) => {
                write!(f, "packed<{} bits, block {}>", packed.bits, packed.block)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_partial_layout_is_consistent() {
        for coordinates in 0..4 {
            for value in [
                ScalarType::F32,
                ScalarType::F64,
                ScalarType::I32,
                ScalarType::U8,
            ] {
                let record = Record::ordered_partial("partial", value, coordinates);
                assert!(record.is_consistent(), "{record:?}");
                assert_eq!(record.fields.len(), usize::from(coordinates) + 2);
            }
        }
    }

    #[test]
    fn ordered_partial_f32_with_one_coordinate_is_twelve_bytes() {
        let record = Record::ordered_partial("p", ScalarType::F32, 1);
        assert_eq!(record.size, 12);
        assert_eq!(record.align, 4);
        let record = Record::ordered_partial("p", ScalarType::F64, 1);
        assert_eq!(record.size, 16);
        assert_eq!(record.align, 8);
    }

    #[test]
    fn overlapping_or_misaligned_records_are_inconsistent() {
        let mut record = Record::ordered_partial("p", ScalarType::F32, 1);
        record.fields[1].offset = 2;
        assert!(!record.is_consistent());
        let mut record = Record::ordered_partial("p", ScalarType::F32, 1);
        record.fields[2].offset = 4;
        assert!(!record.is_consistent());
    }

    #[test]
    fn type_sizes() {
        assert_eq!(Type::from(ScalarType::F16).size_bytes(), 2);
        assert_eq!(Type::from(ScalarType::Bf16).size_bytes(), 2);
        assert!(ScalarType::F16.is_float());
        let v4 = Type::Vector {
            elem: ScalarType::F32,
            width: VectorWidth::W4,
        };
        assert_eq!((v4.size_bytes(), v4.align_bytes()), (16, 16));
        assert_eq!(Type::Decimal128.size_bytes(), DECIMAL128_BYTES);
        assert!(
            Type::Vector {
                elem: ScalarType::F64,
                width: VectorWidth::W2
            }
            .mentions_f64()
        );
        assert!(!v4.mentions_f64());
    }
}

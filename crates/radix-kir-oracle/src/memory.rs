//! Values and memory: what the oracle executes over.
//!
//! A [`Buffer`] is a byte vector with a typed view: the element type is a KIR
//! scalar, elements are little-endian, and `bool` is one byte. A [`Memory`]
//! binds buffer parameters by name, logical extents by `(buffer, axis)` and
//! scalar parameters by name.

use radix_kir::ScalarType;
use radix_kir::decimal::Decimal;
use radix_kir::ir::StorePolicy;
use radix_kir::semantics::{self, Number, NumericError};
use std::collections::BTreeMap;

/// A runtime value. Integers of every width are one exact integer; the
/// destination type decides what fits, at a store or a conversion. `bf16` is
/// storage only, so there is no `bf16` value: a load widens to `F32`.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i128),
    F32(f32),
    F64(f64),
    /// Raw bits of `width` bits (8, 16, 32 or 64).
    Bits {
        width: u32,
        value: u64,
    },
    /// A vector value (a wide load), one value per lane.
    Vector(Vec<Value>),
    /// A 128-bit decimal expression value (`Type::Decimal128`).
    Decimal(Decimal),
}

impl Value {
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i128> {
        match self {
            Self::Int(x) => Some(*x),
            _ => None,
        }
    }

    /// A short name of the value's kind, for error messages.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Int(_) => "integer",
            Self::F32(_) => "f32",
            Self::F64(_) => "f64",
            Self::Bits { .. } => "raw bits",
            Self::Vector(_) => "vector",
            Self::Decimal(_) => "decimal128",
        }
    }
}

/// A byte vector with a typed element view.
#[derive(Debug, Clone, PartialEq)]
pub struct Buffer {
    elem: ScalarType,
    bytes: Vec<u8>,
}

/// Why a buffer access failed.
#[derive(Debug, Clone, PartialEq)]
pub enum AccessError {
    OutOfBounds {
        index: i128,
        len: usize,
    },
    /// The element type has no oracle representation.
    Unsupported(&'static str),
    Numeric(NumericError),
    /// The value is not of the element type's family.
    Mismatch {
        elem: ScalarType,
        value: &'static str,
    },
}

impl Buffer {
    /// A buffer of `len` zeroed elements.
    pub fn zeroed(elem: ScalarType, len: usize) -> Self {
        Self {
            elem,
            bytes: vec![0; len * elem.size_bytes() as usize],
        }
    }

    /// A buffer over raw little-endian bytes (a whole number of elements).
    ///
    /// # Panics
    ///
    /// `bytes` is not a whole number of elements.
    pub fn from_bytes(elem: ScalarType, bytes: Vec<u8>) -> Self {
        assert!(
            bytes.len().is_multiple_of(elem.size_bytes() as usize),
            "not a whole number of {elem} elements"
        );
        Self { elem, bytes }
    }

    pub fn from_f32(values: &[f32]) -> Self {
        Self::from_bytes(
            ScalarType::F32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    pub fn from_u32(values: &[u32]) -> Self {
        Self::from_bytes(
            ScalarType::U32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    pub fn from_i32(values: &[i32]) -> Self {
        Self::from_bytes(
            ScalarType::I32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    pub fn elem(&self) -> ScalarType {
        self.elem
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.bytes.len() / self.elem.size_bytes() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The elements as `f32`.
    ///
    /// # Panics
    ///
    /// The element type is not `f32`.
    pub fn f32s(&self) -> Vec<f32> {
        assert_eq!(self.elem, ScalarType::F32, "not an f32 buffer");
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    /// The elements as `u32`.
    ///
    /// # Panics
    ///
    /// The element type is not `u32`.
    pub fn u32s(&self) -> Vec<u32> {
        assert_eq!(self.elem, ScalarType::U32, "not a u32 buffer");
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    /// The elements as `i32`.
    ///
    /// # Panics
    ///
    /// The element type is not `i32`.
    pub fn i32s(&self) -> Vec<i32> {
        assert_eq!(self.elem, ScalarType::I32, "not an i32 buffer");
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect()
    }

    fn span(&self, index: i128) -> Result<std::ops::Range<usize>, AccessError> {
        let len = self.len();
        let size = self.elem.size_bytes() as usize;
        match usize::try_from(index) {
            Ok(i) if i < len => Ok(i * size..(i + 1) * size),
            _ => Err(AccessError::OutOfBounds { index, len }),
        }
    }

    /// Read element `index` as a value. `bf16` widens to `f32` exactly.
    ///
    /// # Errors
    ///
    /// Out of bounds, or an element type the oracle does not represent.
    ///
    /// # Panics
    ///
    /// Never: the byte span is bounds-checked against the element size first.
    pub fn read(&self, index: i128) -> Result<Value, AccessError> {
        let span = self.span(index)?;
        let b = &self.bytes[span];
        Ok(match self.elem {
            ScalarType::F32 => Value::F32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            ScalarType::F64 => Value::F64(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ])),
            ScalarType::F16 => Value::F32(semantics::half_to_f32(u16::from_le_bytes([b[0], b[1]]))),
            ScalarType::Bf16 => {
                Value::F32(semantics::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            }
            ScalarType::Bool => Value::Bool(b[0] != 0),
            ScalarType::I8 => Value::Int(i128::from(i8::from_le_bytes([b[0]]))),
            ScalarType::I16 => Value::Int(i128::from(i16::from_le_bytes([b[0], b[1]]))),
            ScalarType::I32 => Value::Int(i128::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
            ScalarType::I64 => Value::Int(i128::from(i64::from_le_bytes(
                b.try_into().expect("8 bytes"),
            ))),
            ScalarType::U8 => Value::Int(i128::from(b[0])),
            ScalarType::U16 => Value::Int(i128::from(u16::from_le_bytes([b[0], b[1]]))),
            ScalarType::U32 => Value::Int(i128::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
            ScalarType::U64 => Value::Int(i128::from(u64::from_le_bytes(
                b.try_into().expect("8 bytes"),
            ))),
            ScalarType::B8 | ScalarType::B16 | ScalarType::B32 | ScalarType::B64 => {
                let width = semantics::bits_width(self.elem).expect("a raw-bits type has a width");
                let mut word = [0u8; 8];
                word[..b.len()].copy_from_slice(b);
                Value::Bits {
                    width,
                    value: u64::from_le_bytes(word),
                }
            }
        })
    }

    /// Store `value` at element `index` under `policy`: the destination's
    /// policy applies to the exact value (see [`radix_kir::semantics`]).
    ///
    /// # Errors
    ///
    /// Out of bounds, a value of another family, or a numeric refusal (a
    /// trapping store that does not fit comes back as `Numeric`, for the
    /// caller to turn into a fault).
    pub fn write(
        &mut self,
        index: i128,
        value: &Value,
        policy: StorePolicy,
    ) -> Result<(), AccessError> {
        let span = self.span(index)?;
        let mismatch = || AccessError::Mismatch {
            elem: self.elem,
            value: value.kind(),
        };
        let number = match value {
            Value::Int(x) => Number::Int(*x),
            Value::F32(x) => Number::F32(*x),
            Value::F64(x) => Number::F64(*x),
            Value::Bits { width, value } => Number::Bits {
                width: *width,
                value: *value,
            },
            Value::Bool(flag) => {
                if self.elem != ScalarType::Bool {
                    return Err(mismatch());
                }
                self.bytes[span.start] = u8::from(*flag);
                return Ok(());
            }
            Value::Vector(_) | Value::Decimal(_) => return Err(mismatch()),
        };
        if self.elem == ScalarType::Bool {
            return Err(mismatch());
        }
        let stored = semantics::store(number, self.elem, policy).map_err(AccessError::Numeric)?;
        let target = &mut self.bytes[span];
        match (stored, self.elem) {
            (Number::F32(x), _) => target.copy_from_slice(&x.to_le_bytes()),
            (Number::F64(x), _) => target.copy_from_slice(&x.to_le_bytes()),
            (Number::F16(bits), _) | (Number::Bf16(bits), _) => {
                target.copy_from_slice(&bits.to_le_bytes())
            }
            (Number::Bits { value, .. }, _) => {
                let size = target.len();
                target.copy_from_slice(&value.to_le_bytes()[..size]);
            }
            (Number::Int(x), _) => {
                // The store has already fitted `x` to the element type; its low bytes in
                // two's complement are the encoding.
                let size = target.len();
                target.copy_from_slice(&x.to_le_bytes()[..size]);
            }
        }
        Ok(())
    }
}

/// Everything a program reads and writes: buffers, logical extents, scalars.
#[derive(Debug, Clone, Default)]
pub struct Memory {
    pub buffers: BTreeMap<String, Buffer>,
    pub extents: BTreeMap<(String, u8), u64>,
    pub scalars: BTreeMap<String, Value>,
    /// The packed bytes of each record-typed scalar parameter, by name, in the
    /// record's layout; a field is read at its offset.
    pub records: BTreeMap<String, Vec<u8>>,
    /// `Range` parameter windows `[first, end)` by name. An unbound range is
    /// the whole window `[0, u32::MAX)`, as the runtime binds it unsplit.
    pub ranges: BTreeMap<String, (u32, u32)>,
    /// `SlabOrigin` parameter words `[origin, stride]` by buffer name. An
    /// unbound origin is `(0, 0)` (global replica addressing).
    pub slab_origins: BTreeMap<String, (u64, u64)>,
    /// Raw contents of each packed KIR constants block, keyed by parameter
    /// name. Slots are decoded at the canonical radix-kir byte offsets.
    pub constant_blocks: BTreeMap<String, Vec<u8>>,
    /// The `f64` reference values of every float buffer after a
    /// [`Mode::Reference`](crate::Mode) run, by buffer name: each cell starts
    /// as the buffer's element widened exactly and holds the unrounded `f64`
    /// the program computed. A reference run leaves the byte buffers of float
    /// cells untouched and clears this map at the start of every run.
    pub references: BTreeMap<String, Vec<f64>>,
    /// Internal arrays track defined cells; bound caller buffers are initialized.
    pub(crate) initialized: BTreeMap<String, Vec<bool>>,
}

impl Memory {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_buffer(mut self, name: &str, buffer: Buffer) -> Self {
        self.buffers.insert(name.to_owned(), buffer);
        self
    }

    /// Bind the logical extent of `buffer`'s `axis`.
    #[must_use]
    pub fn with_extent(mut self, buffer: &str, axis: u8, value: u64) -> Self {
        self.extents.insert((buffer.to_owned(), axis), value);
        self
    }

    /// Bind a `Range` parameter's window `[first, end)`.
    #[must_use]
    pub fn with_range(mut self, name: &str, first: u32, end: u32) -> Self {
        self.ranges.insert(name.to_owned(), (first, end));
        self
    }

    /// Bind a `SlabOrigin` parameter's `[origin, stride]` words for `buffer`.
    #[must_use]
    pub fn with_slab_origin(mut self, buffer: &str, origin: u64, stride: u64) -> Self {
        self.slab_origins
            .insert(buffer.to_owned(), (origin, stride));
        self
    }

    #[must_use]
    pub fn with_constants(mut self, name: &str, bytes: Vec<u8>) -> Self {
        self.constant_blocks.insert(name.to_owned(), bytes);
        self
    }

    #[must_use]
    pub fn with_scalar(mut self, name: &str, value: Value) -> Self {
        self.scalars.insert(name.to_owned(), value);
        self
    }

    /// Bind a record-typed scalar parameter to its packed bytes.
    #[must_use]
    pub fn with_record(mut self, name: &str, bytes: Vec<u8>) -> Self {
        self.records.insert(name.to_owned(), bytes);
        self
    }

    pub fn buffer(&self, name: &str) -> Option<&Buffer> {
        self.buffers.get(name)
    }

    /// The `f64` reference values of float buffer `name` after a reference
    /// run.
    pub fn reference(&self, name: &str) -> Option<&[f64]> {
        self.references.get(name).map(Vec::as_slice)
    }
}

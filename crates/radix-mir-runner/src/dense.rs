//! Host-side tensor element storage, scalar byte transport, and fixed-layout record rows.
//!
//! `TensorValue::data` shares a `DenseCell`; shapes, strides, residency, and device scheduling
//! live in `value.rs` and `kernel_dispatch.rs`, not in this backing array. Constructors accept
//! runner [`Value`] elements or a scalar kind; `RecordLayout::resolve` additionally needs the
//! matching MIR type and struct-field metadata. Retained definition IDs and field symbols belong
//! to that context's arenas.
//!
//! Scalar reads widen floats to `Value::Float` and integers to `Value::Int`, except `U64`, which
//! uses `Value::UInt`. Explicit typed writes may round floats or range-check integers;
//! `DenseStorage::from_values_exact` instead preserves read carriers and finite float bits.
//! Record rows use MIR device-layout offsets and little-endian bytes, including padding. Direct
//! variant construction must preserve row and lane metadata; this is not a Rust struct ABI.
//!
//! Invalid indices, carriers, and encodings normally return `None` or `false`, not diagnostics.
//! Deferred zeros avoid allocating an array until a write, a cell's typed slice view, or cell
//! equality; rejected writes may still allocate it. Allocation and borrow panics are not converted
//! to runner errors. Record backings that divide by row size require a nonzero layout size; the
//! resolver does not enforce that for records consisting solely of zero-length arrays. No files,
//! processes, or devices are accessed. See `DenseCell` for the externally maintained aliasing
//! discipline and the limits of its debug-only checks.

use crate::value::Value;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir::{
    MirDeviceViewElement, MirScalarLayout, MirType, MirValidationContext, StructLayoutRefusal,
    resolve_struct_layout,
};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::borrow::Cow;
use std::cell::{RefCell, UnsafeCell};
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Scalar representation of a typed array, independent of shape and semantic arithmetic policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenseKind {
    /// IEEE binary32, read as a widened `Value::Float`.
    F32,
    /// IEEE binary64, read as `Value::Float` without narrowing.
    F64,
    /// Signed 32-bit integer, read as `Value::Int`.
    I32,
    /// Signed 64-bit integer, read as `Value::Int`.
    I64,
    /// Unsigned byte, read as a nonnegative `Value::Int`.
    U8,
    /// Unsigned 32-bit integer, read as a nonnegative `Value::Int`.
    U32,
    /// Unsigned 64-bit integer, read as `Value::UInt`.
    U64,
    /// Boolean encoded as one byte, exactly `0` or `1`.
    Bool,
}

impl DenseKind {
    /// Number of bytes per element in the little-endian view, always one, four, or eight.
    /// This is independent of any tensor shape or vector lane count.
    #[must_use]
    pub const fn width(self) -> usize {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }
}

/// Physical elements of one tensor backing, without shape, stride, or residency information.
///
/// Scalar and record variants support little-endian transport. [`Self::Values`] accepts arbitrary
/// runner values; cloning those values may retain shared `Rc` interiors. Deferred variants retain
/// logical length without an element array. Direct construction must keep record bytes a whole
/// number of rows and vector metadata consistent with the elements; stores do not validate vector
/// lane counts. [`Self::VectorValues`] uses its lane metadata for memory accounting only.
/// Record row sizes must be nonzero for operations such as `len` that divide the byte count.
///
/// Allocation failure is not represented as `None`/`false`. Lengths and byte estimates must fit
/// `usize`; methods with unchecked allocation-size arithmetic can panic on overflow. Variant
/// equality is representation-sensitive: deferred and materialized storage are distinct here,
/// unlike the materializing equality of [`DenseCell`].
#[derive(Clone, Debug, PartialEq)]
pub enum DenseStorage {
    /// Binary32 elements; `set` rounds from the runner's binary64 carrier.
    F32(Vec<f32>),
    /// Binary64 elements in their native runner precision.
    F64(Vec<f64>),
    /// Signed 32-bit elements with checked integer stores.
    I32(Vec<i32>),
    /// Signed 64-bit elements; stores require `Value::Int`.
    I64(Vec<i64>),
    /// Byte elements; stores accept fitting `Int` or `UInt` values.
    U8(Vec<u8>),
    /// Unsigned 32-bit elements; reads use the signed runner carrier.
    U32(Vec<u32>),
    /// Unsigned 64-bit elements; reads use the unsigned runner carrier.
    U64(Vec<u64>),
    /// Boolean elements; byte writes reject patterns other than `0` and `1`.
    Bool(Vec<bool>),
    /// A tensor of fixed-layout struct rows: `bytes.len() == len * layout.size()`.
    Record {
        /// Row schema resolved from the same arenas as the stored values.
        layout: Arc<RecordLayout>,
        /// Whole little-endian rows, including padding, with no per-row Rust struct.
        bytes: Vec<u8>,
    },
    /// General boxed elements; neither scalar slices nor byte transport are available.
    Values(Vec<Value>),
    /// Host twin of a fresh device-kernel output that no host access has
    /// touched yet: it reads as `len` zero elements of `kind` but holds no
    /// element array. A write materializes the whole buffer; element reads synthesize zeros.
    /// Cell slice views and equality also materialize, while byte views use temporary zeros.
    /// A device-resident output's host twin is often read only in small ranges or never, so
    /// allocating the full host array at launch would spend memory the run need not touch.
    FreshZeros {
        /// Scalar representation to allocate on materialization.
        kind: DenseKind,
        /// Logical element count, even though no element buffer exists yet.
        len: usize,
    },
    /// [`DenseStorage::FreshZeros`] for a record element: `len` zero rows of
    /// `layout`, deferred the same way.
    FreshRecordZeros {
        /// Schema used to synthesize zero structs and allocate row bytes.
        layout: Arc<RecordLayout>,
        /// Logical number of record rows.
        len: usize,
    },
    /// Deferred zeros for a vector element: each element is an independent
    /// vector of `lanes` zero scalar values. Materialization allocates the outer array and distinct
    /// lane arrays. A synthesized element read allocates only that returned vector's lanes.
    FreshVectorZeros {
        /// Scalar representation for zero lanes and the deferred byte view.
        lane_kind: DenseKind,
        /// Lane count per element; callers supply the vector type's width.
        lanes: u8,
        /// Logical vector count, not total scalar lane count.
        len: usize,
    },
    /// Materialized vector elements originating as [`DenseStorage::FreshVectorZeros`].
    /// `lanes` lets backing-byte accounting include both the outer array and
    /// each element's lane array without inspecting mutable `Value`s.
    VectorValues {
        /// Boxed vectors; ordinary stores clone values without checking lane counts.
        items: Vec<Value>,
        /// Expected lanes per vector for accounting, not an enforced store constraint.
        lanes: u8,
    },
}

/// Bridge between a Rust scalar, its storage variant, and its little-endian encoding.
///
/// Built-in implementations cover exactly the [`DenseKind`] primitives. Implementations must keep
/// `KIND`, slice views, and the fixed-width codec consistent: a read consumes exactly `KIND.width()`
/// bytes and a write appends that many. Views do not materialize deferred storage. Internal byte
/// transport instantiates this trait only for the built-in scalars.
pub trait DenseElement: Copy + 'static {
    /// Storage discriminant and wire width associated with this Rust scalar.
    const KIND: DenseKind;
    /// Borrow a matching materialized array; `None` for other kinds and deferred backings.
    fn view(storage: &DenseStorage) -> Option<&[Self]>;
    /// Exclusively borrow a matching array without materialization; `None` on a mismatch.
    fn view_mut(storage: &mut DenseStorage) -> Option<&mut [Self]>;
    /// Append exactly one scalar's little-endian encoding to `out`, preserving its existing bytes.
    /// This only writes memory; it does not perform I/O.
    fn write_le(self, out: &mut Vec<u8>);
    /// Decode exactly one `KIND.width()`-byte chunk; `None` for a wrong length or invalid pattern.
    /// Built-in numeric implementations accept all exact-width bit patterns, including float NaNs.
    fn read_le(chunk: &[u8]) -> Option<Self>;
}

// Pair the variant match with its endian codec so typed views and byte decoding cannot drift.
macro_rules! numeric_element {
    ($ty:ty, $variant:ident) => {
        impl DenseElement for $ty {
            const KIND: DenseKind = DenseKind::$variant;
            fn view(storage: &DenseStorage) -> Option<&[Self]> {
                match storage {
                    DenseStorage::$variant(items) => Some(items),
                    _ => None,
                }
            }
            fn view_mut(storage: &mut DenseStorage) -> Option<&mut [Self]> {
                match storage {
                    DenseStorage::$variant(items) => Some(items),
                    _ => None,
                }
            }
            fn write_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn read_le(chunk: &[u8]) -> Option<Self> {
                chunk.try_into().ok().map(<$ty>::from_le_bytes)
            }
        }
    };
}

numeric_element!(f32, F32);
numeric_element!(f64, F64);
numeric_element!(i32, I32);
numeric_element!(i64, I64);
numeric_element!(u8, U8);
numeric_element!(u32, U32);
numeric_element!(u64, U64);

// Unlike numeric codecs, bool must reject arbitrary input bytes: only 0 and 1 are valid Rust
// boolean representations. The byte-write path validates every chunk before changing any slot.
impl DenseElement for bool {
    const KIND: DenseKind = DenseKind::Bool;
    fn view(storage: &DenseStorage) -> Option<&[Self]> {
        match storage {
            DenseStorage::Bool(items) => Some(items),
            _ => None,
        }
    }
    fn view_mut(storage: &mut DenseStorage) -> Option<&mut [Self]> {
        match storage {
            DenseStorage::Bool(items) => Some(items),
            _ => None,
        }
    }
    fn write_le(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }
    fn read_le(chunk: &[u8]) -> Option<Self> {
        match chunk {
            [0] => Some(false),
            [1] => Some(true),
            _ => None,
        }
    }
}

/// Accept either bounded integer carrier only when conversion fits; never coerce floats or bignums.
fn narrow_int<T: TryFrom<i64> + TryFrom<u64>>(value: &Value) -> Option<T> {
    match value {
        Value::Int(v) => T::try_from(*v).ok(),
        Value::UInt(v) => T::try_from(*v).ok(),
        _ => None,
    }
}

/// Whether storing `value` in a `kind` array and reading it back returns the
/// same value (same carrier, bit-identical for floats up to NaN payload).
fn reads_back_exactly(kind: DenseKind, value: &Value) -> bool {
    match (kind, value) {
        (DenseKind::F32, Value::Float(v)) => {
            // This round trip measures the required binary32 storage rounding.
            let rounded = f64::from(crate::round_f64_to_f32(*v));
            v.to_bits() == rounded.to_bits() || (v.is_nan() && rounded.is_nan())
        }
        (DenseKind::F64, Value::Float(_))
        | (DenseKind::I64, Value::Int(_))
        | (DenseKind::U64, Value::UInt(_))
        | (DenseKind::Bool, Value::Bool(_)) => true,
        (DenseKind::I32, Value::Int(v)) => i32::try_from(*v).is_ok(),
        (DenseKind::U8, Value::Int(v)) => u8::try_from(*v).is_ok(),
        (DenseKind::U32, Value::Int(v)) => u32::try_from(*v).is_ok(),
        _ => false,
    }
}

/// Select the scalar backing kind for a semantic tensor element type from `types`.
///
/// Aliases are followed; `ty` and alias targets must belong to this table and be acyclic. `None`
/// means no scalar dense kind, not an invalid tensor: records use [`RecordLayout`] and vectors,
/// text, policy integers, and unsupported widths need another backing. Policy floats select the
/// same storage as bare floats; this function does not apply their arithmetic policy.
///
/// # Panics
///
/// Panics if a referenced type ID is outside `types`. Alias cycles are not detected and recurse
/// without a termination guard.
pub fn dense_kind_of_type(types: &TypeTable, ty: TypeId) -> Option<DenseKind> {
    match types.get(ty) {
        Type::Alias(_, inner) => dense_kind_of_type(types, *inner),
        Type::Primitive(Primitive::Bivalens) => Some(DenseKind::Bool),
        Type::PolicyFloat(_, width) | Type::SizedNumeric(Primitive::Fractus, width) => {
            float_kind(*width)
        }
        Type::Primitive(Primitive::Numerus) => Some(DenseKind::I64),
        Type::Primitive(Primitive::Fractus) => Some(DenseKind::F64),
        Type::SizedNumeric(Primitive::Numerus, width) => match width {
            NumericWidth::I32 => Some(DenseKind::I32),
            NumericWidth::I64 => Some(DenseKind::I64),
            NumericWidth::U8 => Some(DenseKind::U8),
            NumericWidth::U32 => Some(DenseKind::U32),
            NumericWidth::U64 => Some(DenseKind::U64),
            _ => None,
        },
        _ => None,
    }
}

/// Only float widths with a native scalar backing participate in dense storage.
fn float_kind(width: NumericWidth) -> Option<DenseKind> {
    match width {
        NumericWidth::F32 => Some(DenseKind::F32),
        NumericWidth::F64 => Some(DenseKind::F64),
        _ => None,
    }
}

impl DenseStorage {
    /// Allocate `len` zero elements of `kind` immediately, without deferred storage or boxing.
    /// Zero length produces an empty but still typed backing.
    #[must_use]
    pub fn zeros(kind: DenseKind, len: usize) -> Self {
        match kind {
            DenseKind::F32 => Self::F32(vec![0.0; len]),
            DenseKind::F64 => Self::F64(vec![0.0; len]),
            DenseKind::I32 => Self::I32(vec![0; len]),
            DenseKind::I64 => Self::I64(vec![0; len]),
            DenseKind::U8 => Self::U8(vec![0; len]),
            DenseKind::U32 => Self::U32(vec![0; len]),
            DenseKind::U64 => Self::U64(vec![0; len]),
            DenseKind::Bool => Self::Bool(vec![false; len]),
        }
    }

    /// Build storage from boxed values.
    ///
    /// With `kind = None` the kind is inferred: all `Float` is `F64`, all
    /// `Int` is `I64`, anything else (including empty) is `Values`. With a
    /// kind every value is narrowed as `set` would; if any value does not fit,
    /// the original values are retained in `Values`. An explicit kind also types an empty input;
    /// `None` never infers boolean or unsigned storage. Successful `F32` conversion may round.
    #[must_use]
    pub fn from_values(values: Vec<Value>, kind: Option<DenseKind>) -> Self {
        let kind = kind.or_else(|| match values.first()? {
            Value::Float(_) if values.iter().all(|v| matches!(v, Value::Float(_))) => {
                Some(DenseKind::F64)
            }
            Value::Int(_) if values.iter().all(|v| matches!(v, Value::Int(_))) => {
                Some(DenseKind::I64)
            }
            _ => None,
        });
        let Some(kind) = kind else {
            return Self::Values(values);
        };
        let mut typed = Self::zeros(kind, values.len());
        if values
            .iter()
            .enumerate()
            .all(|(index, value)| typed.set(index, value))
        {
            typed
        } else {
            Self::Values(values)
        }
    }

    /// Use typed storage only if reads preserve input carriers and finite float bit patterns.
    ///
    /// `None` keeps boxed storage without inference. A narrowing, rounding, or carrier change keeps
    /// the entire original vector boxed. Binary32 NaNs are accepted regardless of payload changes;
    /// this is not a promise to preserve NaN bits. An explicit kind can type an empty vector.
    #[must_use]
    pub fn from_values_exact(values: Vec<Value>, kind: Option<DenseKind>) -> Self {
        match kind {
            Some(kind) if values.iter().all(|value| reads_back_exactly(kind, value)) => {
                Self::from_values(values, Some(kind))
            }
            _ => Self::Values(values),
        }
    }

    /// Element type, or `None` for boxed, vector and record storage (a record
    /// row is not one scalar kind; see [`DenseStorage::record_layout`]).
    #[must_use]
    pub fn kind(&self) -> Option<DenseKind> {
        match self {
            Self::F32(_) => Some(DenseKind::F32),
            Self::F64(_) => Some(DenseKind::F64),
            Self::I32(_) => Some(DenseKind::I32),
            Self::I64(_) => Some(DenseKind::I64),
            Self::U8(_) => Some(DenseKind::U8),
            Self::U32(_) => Some(DenseKind::U32),
            Self::U64(_) => Some(DenseKind::U64),
            Self::Bool(_) => Some(DenseKind::Bool),
            // A deferred twin answers before any array exists: its kind is
            // part of the deferral (the typed download path checks it).
            Self::FreshZeros { kind, .. } => Some(*kind),
            Self::Record { .. }
            | Self::Values(_)
            | Self::VectorValues { .. }
            | Self::FreshRecordZeros { .. }
            | Self::FreshVectorZeros { .. } => None,
        }
    }

    /// Allocate `len` zero rows of `layout`, including zeroed padding bytes.
    ///
    /// The caller must supply a nonzero row size, ensure `len * layout.size()` fits `usize`, and
    /// keep allocation feasible. Zero length with a nonzero row size produces an empty backing.
    ///
    /// # Panics
    ///
    /// Multiplication overflow can panic when overflow checks are enabled; no checked-size error
    /// is returned.
    #[must_use]
    pub fn zeros_record(layout: Arc<RecordLayout>, len: usize) -> Self {
        let bytes = vec![0; len * layout.size()];
        Self::Record { layout, bytes }
    }

    /// Deferred zeros: storage that reads as `len` zero elements of `kind`
    /// and materializes its array at the first write. See [`Self::FreshZeros`].
    #[must_use]
    pub fn fresh_zeros(kind: DenseKind, len: usize) -> Self {
        Self::FreshZeros { kind, len }
    }

    /// [`Self::fresh_zeros`] for a record element: `len` zero rows of `layout`,
    /// deferred until the first write.
    #[must_use]
    pub fn fresh_zeros_record(layout: Arc<RecordLayout>, len: usize) -> Self {
        Self::FreshRecordZeros { layout, len }
    }

    /// Deferred zero vector elements, with independent lane storage per element when read or
    /// materialized. `len` counts vectors, not scalar lanes. Lane counts are recorded as supplied,
    /// including zero; this constructor does not validate a semantic vector type.
    #[must_use]
    pub fn fresh_zeros_vector(lane_kind: DenseKind, lanes: u8, len: usize) -> Self {
        Self::FreshVectorZeros {
            lane_kind,
            lanes,
            len,
        }
    }

    /// Whether this storage reads as zeros it has not allocated yet.
    #[must_use]
    pub fn is_deferred_zeros(&self) -> bool {
        matches!(
            self,
            Self::FreshZeros { .. } | Self::FreshRecordZeros { .. } | Self::FreshVectorZeros { .. }
        )
    }

    /// Replace deferred zeros with their materialized array; every other
    /// storage is unchanged. Each vector receives independent lane storage. This may allocate the
    /// full logical array; [`Self::slice`] and [`Self::slice_mut`] do not call it automatically.
    pub fn materialized_zeros(&mut self) {
        match self {
            Self::FreshZeros { kind, len } => {
                let (kind, len) = (*kind, *len);
                *self = Self::zeros(kind, len);
            }
            Self::FreshRecordZeros { layout, len } => {
                let (layout, len) = (Arc::clone(layout), *len);
                *self = Self::zeros_record(layout, len);
            }
            Self::FreshVectorZeros {
                lane_kind,
                lanes,
                len,
            } => {
                let (lane_kind, lanes, len) = (*lane_kind, *lanes, *len);
                *self = Self::VectorValues {
                    items: (0..len)
                        .map(|_| zero_vector_value(lane_kind, lanes))
                        .collect(),
                    lanes,
                };
            }
            _ => {}
        }
    }

    /// Estimate element bytes from lengths, not capacities or allocator overhead.
    ///
    /// Deferred zeros report zero. Boxed storage counts only outer `Value` slots; vector storage
    /// additionally counts declared lanes, not arbitrary nested allocations reachable in them.
    /// This is an accounting estimate, not a recursive heap measurement.
    #[must_use]
    pub fn backing_bytes(&self) -> usize {
        match self {
            Self::F32(items) => items.len() * size_of::<f32>(),
            Self::F64(items) => items.len() * size_of::<f64>(),
            Self::I32(items) => items.len() * size_of::<i32>(),
            Self::I64(items) => items.len() * size_of::<i64>(),
            Self::U8(items) => items.len() * size_of::<u8>(),
            Self::U32(items) => items.len() * size_of::<u32>(),
            Self::U64(items) => items.len() * size_of::<u64>(),
            Self::Bool(items) => items.len() * size_of::<bool>(),
            Self::Record { bytes, .. } => bytes.len(),
            Self::Values(items) => items.len() * size_of::<Value>(),
            Self::VectorValues { items, lanes } => {
                items.len() * size_of::<Value>()
                    + items.len() * usize::from(*lanes) * size_of::<Value>()
            }
            Self::FreshZeros { .. }
            | Self::FreshRecordZeros { .. }
            | Self::FreshVectorZeros { .. } => 0,
        }
    }

    /// Record storage over `bytes`, taken as is (no copy). `None` unless the
    /// length is a whole number of `layout.size()` rows. Field encodings and padding are not
    /// validated; an empty byte vector is an empty record backing. The caller must supply a
    /// nonzero row size for subsequent operations that derive row count from byte length.
    #[must_use]
    pub fn from_record_bytes(layout: Arc<RecordLayout>, bytes: Vec<u8>) -> Option<Self> {
        bytes
            .len()
            .is_multiple_of(layout.size())
            .then_some(Self::Record { layout, bytes })
    }

    /// Borrow the schema of materialized or deferred record storage; `None` for other variants.
    #[must_use]
    pub fn record_layout(&self) -> Option<&Arc<RecordLayout>> {
        match self {
            Self::Record { layout, .. } | Self::FreshRecordZeros { layout, .. } => Some(layout),
            _ => None,
        }
    }

    /// Logical element count, including unallocated deferred elements; record bytes count as rows.
    ///
    /// # Panics
    ///
    /// Materialized record storage panics for a zero-sized layout, even when its byte vector is
    /// empty. Deferred record storage returns its saved element count without dividing.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(items) => items.len(),
            Self::F64(items) => items.len(),
            Self::I32(items) => items.len(),
            Self::I64(items) => items.len(),
            Self::U8(items) => items.len(),
            Self::U32(items) => items.len(),
            Self::U64(items) => items.len(),
            Self::Bool(items) => items.len(),
            Self::Record { layout, bytes } => bytes.len() / layout.size(),
            Self::Values(items) | Self::VectorValues { items, .. } => items.len(),
            Self::FreshZeros { len, .. }
            | Self::FreshRecordZeros { len, .. }
            | Self::FreshVectorZeros { len, .. } => *len,
        }
    }

    /// Whether the logical element count is zero, independent of allocated backing bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read an element in its runner carrier; `None` for an invalid index or undecodable row.
    ///
    /// Scalar and record reads produce values; boxed elements are cloned and can retain shared
    /// interiors. Deferred zeros synthesize values without allocating the backing array; records
    /// and vectors may still allocate their own fields or lanes.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Value> {
        Some(match self {
            Self::F32(items) => Value::Float(f64::from(*items.get(index)?)),
            Self::F64(items) => Value::Float(*items.get(index)?),
            Self::I32(items) => Value::Int(i64::from(*items.get(index)?)),
            Self::I64(items) => Value::Int(*items.get(index)?),
            Self::U8(items) => Value::Int(i64::from(*items.get(index)?)),
            Self::U32(items) => Value::Int(i64::from(*items.get(index)?)),
            Self::U64(items) => Value::UInt(*items.get(index)?),
            Self::Bool(items) => Value::Bool(*items.get(index)?),
            Self::Record { layout, bytes } => layout.decode(layout.row(bytes, index)?)?,
            Self::Values(items) | Self::VectorValues { items, .. } => items.get(index)?.clone(),
            Self::FreshZeros { kind, len } => {
                if index >= *len {
                    return None;
                }
                zero_value(*kind)
            }
            Self::FreshRecordZeros { layout, len } => {
                if index >= *len {
                    return None;
                }
                layout.decode(&vec![0; layout.size()])?
            }
            Self::FreshVectorZeros {
                lane_kind,
                lanes,
                len,
            } => {
                if index >= *len {
                    return None;
                }
                zero_vector_value(*lane_kind, *lanes)
            }
        })
    }

    /// Store an element with binary32 rounding or checked integer conversion as required.
    ///
    /// Returns `false` for an invalid index, carrier, record shape, or integer range, leaving
    /// element contents unchanged. Deferred zeros materialize even on failure. Unsigned backings
    /// accept fitting `Int` or `UInt` values; signed backings require `Int`. Boxed and vector
    /// backings clone any value without validating shape. Record stores commit only after encoding
    /// the complete row, so a later bad field cannot leave earlier fields updated.
    ///
    /// # Panics
    ///
    /// Encoding a record panics if its struct or array/vector fields are already mutably borrowed.
    /// Deferred allocation has the size and allocation requirements of the zero constructors.
    #[expect(clippy::cast_possible_truncation)]
    pub fn set(&mut self, index: usize, value: &Value) -> bool {
        self.materialized_zeros();
        match (self, value) {
            (Self::F32(items), Value::Float(v)) => items.get_mut(index).map(|s| *s = *v as f32),
            (Self::F64(items), Value::Float(v)) => items.get_mut(index).map(|s| *s = *v),
            (Self::I32(items), Value::Int(v)) => store(items, index, i32::try_from(*v).ok()),
            (Self::I64(items), Value::Int(v)) => items.get_mut(index).map(|s| *s = *v),
            (Self::U8(items), v) => store(items, index, narrow_int(v)),
            (Self::U32(items), v) => store(items, index, narrow_int(v)),
            (Self::U64(items), v) => store(items, index, narrow_int(v)),
            (Self::Bool(items), Value::Bool(v)) => items.get_mut(index).map(|s| *s = *v),
            (Self::Record { layout, bytes }, v) => {
                let layout = &**layout;
                layout.row_mut(bytes, index).and_then(|row| {
                    // Stage the whole row so failed field conversion cannot partially overwrite it.
                    let mut encoded = vec![0_u8; row.len()];
                    layout
                        .encode(v, &mut encoded)
                        .then(|| row.copy_from_slice(&encoded))
                })
            }
            (Self::Values(items) | Self::VectorValues { items, .. }, v) => {
                items.get_mut(index).map(|s| *s = v.clone())
            }
            _ => None,
        }
        .is_some()
    }

    /// Collect reads in element order, cloning boxed values without recursively copying them.
    ///
    /// Undecodable record elements are omitted by `get`/`filter_map`; well-formed storage yields
    /// exactly `len()` elements. Deferred backings stay deferred.
    #[must_use]
    pub fn to_values(&self) -> Vec<Value> {
        match self {
            Self::Values(items) | Self::VectorValues { items, .. } => items.clone(),
            _ => (0..self.len()).filter_map(|i| self.get(i)).collect(),
        }
    }

    /// Collect the first `count` reads; the caller must keep `count <= len()`.
    ///
    /// Like [`Self::to_values`], undecodable rows are omitted. The count precondition is not
    /// uniformly checked: typed backings skip missing reads.
    ///
    /// # Panics
    ///
    /// Panics for boxed or materialized vector storage if `count > len()`.
    #[must_use]
    pub fn values_prefix(&self, count: usize) -> Vec<Value> {
        match self {
            Self::Values(items) | Self::VectorValues { items, .. } => items[..count].to_vec(),
            _ => (0..count).filter_map(|i| self.get(i)).collect(),
        }
    }

    /// Borrow a materialized scalar array; `None` for a kind mismatch or deferred backing.
    /// Call [`Self::materialized_zeros`] first if deferred scalars must become viewable.
    #[must_use]
    pub fn slice<T: DenseElement>(&self) -> Option<&[T]> {
        T::view(self)
    }

    /// Exclusively borrow a materialized scalar array without conversion or materialization.
    /// `None` means a kind mismatch or a non-scalar/deferred backing. Slice writes already have
    /// the Rust scalar type and need no runner-carrier checks.
    pub fn slice_mut<T: DenseElement>(&mut self) -> Option<&mut [T]> {
        T::view_mut(self)
    }

    /// Run `f` once over the little-endian bytes of a half-open element range.
    ///
    /// Scalars borrow bytes on little-endian hosts and encode a copy elsewhere; record bytes are
    /// always borrowed. Deferred zeros allocate temporary zero bytes without materializing the
    /// backing, including deferred vectors. `None` means boxed/materialized vector storage, an
    /// invalid range, or overflowing byte offsets/length; `f` is not called in those cases.
    /// A valid empty range calls `f` with empty bytes.
    pub fn with_le_bytes<R>(
        &self,
        range: Range<usize>,
        f: impl FnOnce(Cow<'_, [u8]>) -> R,
    ) -> Option<R> {
        match self {
            Self::F32(items) => le_bytes(items, range, f),
            Self::F64(items) => le_bytes(items, range, f),
            Self::I32(items) => le_bytes(items, range, f),
            Self::I64(items) => le_bytes(items, range, f),
            Self::U8(items) => le_bytes(items, range, f),
            Self::U32(items) => le_bytes(items, range, f),
            Self::U64(items) => le_bytes(items, range, f),
            Self::Bool(items) => le_bytes(items, range, f),
            Self::Record { layout, bytes } => {
                let size = layout.size();
                let part =
                    bytes.get(range.start.checked_mul(size)?..range.end.checked_mul(size)?)?;
                Some(f(Cow::Borrowed(part)))
            }
            Self::Values(_) | Self::VectorValues { .. } => None,
            Self::FreshZeros { kind, len } => zero_le_bytes(*len, kind.width(), range, f),
            Self::FreshRecordZeros { layout, len } => zero_le_bytes(*len, layout.size(), range, f),
            Self::FreshVectorZeros {
                lane_kind,
                lanes,
                len,
            } => zero_le_bytes(*len, lane_kind.width() * usize::from(*lanes), range, f),
        }
    }

    /// See [`Self::with_le_bytes`], passing a byte slice rather than a `Cow`.
    pub fn with_byte_slice<R>(&self, range: Range<usize>, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.with_le_bytes(range, |bytes| f(&bytes))
    }

    /// Overwrite a half-open element range from exactly sized little-endian bytes.
    ///
    /// Returns `false` without changing element contents for boxed/vector storage, an invalid
    /// range, byte-length mismatch, offset overflow, or a non-`0`/`1` boolean byte. Scalar input is
    /// validated before any element changes. Record bytes, including padding, are copied without
    /// field validation. Deferred zeros materialize before validation, so failure can allocate;
    /// deferred vectors become boxed vectors and reject byte writes.
    pub fn write_le_bytes(&mut self, range: Range<usize>, bytes: &[u8]) -> bool {
        self.materialized_zeros();
        match self {
            Self::F32(items) => write_le(items, range, bytes),
            Self::F64(items) => write_le(items, range, bytes),
            Self::I32(items) => write_le(items, range, bytes),
            Self::I64(items) => write_le(items, range, bytes),
            Self::U8(items) => write_le(items, range, bytes),
            Self::U32(items) => write_le(items, range, bytes),
            Self::U64(items) => write_le(items, range, bytes),
            Self::Bool(items) => write_le(items, range, bytes),
            Self::Record {
                layout,
                bytes: rows,
            } => {
                let size = layout.size();
                let (Some(start), Some(end)) =
                    (range.start.checked_mul(size), range.end.checked_mul(size))
                else {
                    return false;
                };
                match rows.get_mut(start..end) {
                    Some(part) if part.len() == bytes.len() => {
                        part.copy_from_slice(bytes);
                        true
                    }
                    _ => false,
                }
            }
            // Deferred variants have already materialized above.
            Self::Values(_)
            | Self::VectorValues { .. }
            | Self::FreshZeros { .. }
            | Self::FreshRecordZeros { .. }
            | Self::FreshVectorZeros { .. } => false,
        }
    }
}

/// Commit a converted scalar only when both conversion and indexing succeeded.
fn store<T>(items: &mut [T], index: usize, value: Option<T>) -> Option<()> {
    let value = value?;
    *items.get_mut(index)? = value;
    Some(())
}

/// Allocate distinct lane arrays, avoiding aliasing between synthesized zero vectors.
fn zero_vector_value(kind: DenseKind, lanes: u8) -> Value {
    Value::Vector(Rc::new(RefCell::new(
        (0..lanes).map(|_| zero_value(kind)).collect(),
    )))
}

/// The zero element of a dense kind, as [`DenseStorage::get`] reads it: the
/// carrier and value a fresh zeros cell synthesizes.
fn zero_value(kind: DenseKind) -> Value {
    match kind {
        DenseKind::F32 | DenseKind::F64 => Value::Float(0.0),
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => Value::Int(0),
        DenseKind::U64 => Value::UInt(0),
        DenseKind::Bool => Value::Bool(false),
    }
}

/// Check the range before allocating temporary zero wire bytes; keep the backing deferred.
fn zero_le_bytes<R>(
    len: usize,
    width: usize,
    range: Range<usize>,
    f: impl FnOnce(Cow<'_, [u8]>) -> R,
) -> Option<R> {
    if range.end > len {
        return None;
    }
    let count = range.end.checked_sub(range.start)?;
    let byte_len = count.checked_mul(width)?;
    Some(f(Cow::Owned(vec![0; byte_len])))
}

/// Borrow initialized scalar bytes on little-endian hosts; encode a copy elsewhere.
fn le_bytes<T: DenseElement, R>(
    items: &[T],
    range: Range<usize>,
    f: impl FnOnce(Cow<'_, [u8]>) -> R,
) -> Option<R> {
    let part = items.get(range)?;
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `T` is one of f32/f64/i32/i64/u8/u32/u64/bool, all
        // padding-free with every byte initialised, so the `size_of_val` bytes
        // starting at `part.as_ptr()` are valid `u8`s (alignment 1). The
        // returned borrow is tied to `part`, which outlives `f`.
        let bytes = unsafe {
            std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), std::mem::size_of_val(part))
        };
        Some(f(Cow::Borrowed(bytes)))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(std::mem::size_of_val(part));
        for item in part {
            item.write_le(&mut out);
        }
        Some(f(Cow::Owned(out)))
    }
}

/// Validate every chunk before committing, preventing partial writes on a bad boolean byte.
fn write_le<T: DenseElement>(items: &mut [T], range: Range<usize>, bytes: &[u8]) -> bool {
    let width = T::KIND.width();
    let Some(part) = items.get_mut(range) else {
        return false;
    };
    if bytes.len() != part.len() * width {
        return false;
    }
    if !bytes.chunks_exact(width).all(|c| T::read_le(c).is_some()) {
        return false;
    }
    for (slot, chunk) in part.iter_mut().zip(bytes.chunks_exact(width)) {
        if let Some(value) = T::read_le(chunk) {
            *slot = value;
        }
    }
    true
}

/// One field of a [`RecordLayout`]: where it sits in a row and how its bytes
/// read. Resolved fields are in declaration order. Array and vector markers are mutually
/// exclusive: neither marker means one scalar, not an unknown field shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordField {
    /// Field identity in the interner paired with the layout's MIR context.
    pub name: Symbol,
    /// Byte offset from row start, assigned by MIR struct layout.
    pub offset: usize,
    /// Representation of one scalar or lane, not of the whole array/vector field.
    pub scalar: MirScalarLayout,
    /// Fixed-array scalar count, including zero; `None` for a scalar or vector field.
    pub array_len: Option<usize>,
    /// Fixed vector lane count; `None` for a scalar or array field. Resolver-produced vectors
    /// have two or four lanes; unsupported widths are refused before constructing the layout.
    pub lanes: Option<u8>,
}

/// Little-endian record-row codec derived from MIR's `resolve_struct_layout`.
///
/// Retains the struct definition and field names, offsets, and scalar representations needed to
/// decode a `Value::Struct`. Scalar, fixed scalar-array, and vector fields share the codec; nested
/// records are refused. Row size includes padding. Private fields keep offsets and size tied to
/// resolution; retained IDs and symbols remain local to the originating MIR context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordLayout {
    /// Struct identity carried by decoded values and required of encoded values.
    def: DefId,
    /// Padded row stride; the resolver can return zero for only zero-length array fields.
    size: usize,
    /// Declaration-ordered codec entries, with offsets from the MIR device-layout resolver.
    fields: Vec<RecordField>,
}

impl RecordLayout {
    /// Resolve aliases and build a row codec from `ty` and its matching validation context.
    ///
    /// The type table, declared fields, and field order must describe the same program. MIR layout
    /// supplies offsets and padding; declared types distinguish scalar arrays from other fields.
    /// This allocates metadata, not tensor rows. Alias chains must terminate. Resolution does not
    /// require a nonzero row size: a nonempty record containing only zero-length arrays can have
    /// size zero, which callers must not use in backing operations that divide by row size.
    ///
    /// # Errors
    ///
    /// Returns the MIR layout refusal for non-record, empty, generic, nullable, variable-size,
    /// nested, oversized, or unsupported layouts. Also refuses scalar layouts the codec cannot
    /// encode. Booleans and binary64 fields are outside the resolver's admitted record subset,
    /// even though standalone dense scalar storage supports them.
    ///
    /// # Panics
    ///
    /// Panics for type/index IDs outside the context's arenas. MIR packing uses unchecked `u32`
    /// offset/padding arithmetic before its final size check, so overflow can panic when overflow
    /// checks are enabled. The caller must keep cumulative packing arithmetic representable.
    pub fn resolve(
        ty: TypeId,
        ctx: &MirValidationContext<'_>,
    ) -> Result<Self, StructLayoutRefusal> {
        let types = ctx.types.as_table();
        let mut ty = ty;
        while let Type::Alias(_, inner) = types.get(ty) {
            ty = *inner;
        }
        let layout = resolve_struct_layout(MirType::semantic(ty), ctx)?;
        let Type::Struct(def) = types.get(ty) else {
            return Err(StructLayoutRefusal::NotAGenus);
        };
        let declared = ctx.struct_fields.get(def);
        let fields = layout
            .fields
            .iter()
            .map(|field| {
                let is_array = declared
                    .and_then(|fields| fields.get(&field.name))
                    .is_some_and(|ty| {
                        let mut ty = ty.semantic_id();
                        while let Type::Alias(_, inner) = types.get(ty) {
                            ty = *inner;
                        }
                        matches!(types.get(ty), Type::BoundedArray { .. })
                    });
                let (scalar, lanes) = match field.element {
                    MirDeviceViewElement::Scalar(scalar) => (scalar, None),
                    MirDeviceViewElement::Vector(vector) => (vector.element, Some(vector.width)),
                    MirDeviceViewElement::Record(_) => {
                        return Err(StructLayoutRefusal::NestedGenus);
                    }
                };
                let width = scalar_width(scalar).ok_or(StructLayoutRefusal::UnsupportedField)?;
                Ok(RecordField {
                    name: field.name,
                    offset: field.offset as usize,
                    scalar,
                    array_len: is_array.then(|| field.size as usize / width),
                    lanes,
                })
            })
            .collect::<Result<Vec<_>, StructLayoutRefusal>>()?;
        Ok(Self {
            def: *def,
            size: layout.size as usize,
            fields,
        })
    }

    /// Bytes of one row (the layout's struct size, padding included).
    /// Zero is possible for a record of only zero-length arrays, not a refusal sentinel.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// The struct definition a decoded row carries, in the originating context's ID namespace.
    #[must_use]
    pub fn def(&self) -> DefId {
        self.def
    }

    /// Select a whole row; `None` for overflow or an incomplete/out-of-bounds row.
    fn row<'a>(&self, bytes: &'a [u8], index: usize) -> Option<&'a [u8]> {
        let start = index.checked_mul(self.size)?;
        bytes.get(start..start.checked_add(self.size)?)
    }

    /// Mutable counterpart of `row`, with the same checked offset arithmetic.
    fn row_mut<'a>(&self, bytes: &'a mut [u8], index: usize) -> Option<&'a mut [u8]> {
        let start = index.checked_mul(self.size)?;
        bytes.get_mut(start..start.checked_add(self.size)?)
    }

    /// Decode into fresh struct/array/vector cells; `None` for missing or invalid field bytes.
    /// Padding is ignored; field symbols and definition identity come from the resolved context.
    fn decode(&self, row: &[u8]) -> Option<Value> {
        let mut fields = FxHashMap::default();
        for field in &self.fields {
            let width = scalar_width(field.scalar)?;
            let count = field
                .array_len
                .or(field.lanes.map(usize::from))
                .unwrap_or(1);
            let mut items = Vec::with_capacity(count);
            for slot in 0..count {
                let at = field.offset + slot * width;
                items.push(decode_scalar(field.scalar, row.get(at..at + width)?)?);
            }
            let value = if field.array_len.is_some() {
                Value::Array(Rc::new(RefCell::new(items)))
            } else if field.lanes.is_some() {
                Value::Vector(Rc::new(RefCell::new(items)))
            } else {
                items.pop()?
            };
            fields.insert(field.name, value);
        }
        Some(Value::Struct(self.def, Rc::new(RefCell::new(fields))))
    }

    /// Encode `value` into `row` (`size()` zeroed bytes). `false` for a value
    /// that is not this struct, a missing field, a wrong array/vector length, or an invalid scalar.
    /// Extra fields are ignored. Failure can partly fill this scratch row; publish only on success.
    /// Borrowing already-mutably-borrowed value interiors can panic.
    fn encode(&self, value: &Value, row: &mut [u8]) -> bool {
        let Value::Struct(def, fields) = value else {
            return false;
        };
        if *def != self.def {
            return false;
        }
        let fields = fields.borrow();
        self.fields.iter().all(|field| {
            let Some(width) = scalar_width(field.scalar) else {
                return false;
            };
            let Some(value) = fields.get(&field.name) else {
                return false;
            };
            let scalars: Vec<Value> = match (value, field.array_len, field.lanes) {
                (Value::Array(items), Some(count), None) if items.borrow().len() == count => {
                    items.borrow().clone()
                }
                (Value::Vector(items), None, Some(lanes))
                    if items.borrow().len() == usize::from(lanes) =>
                {
                    items.borrow().clone()
                }
                (value, None, None) => vec![value.clone()],
                _ => return false,
            };
            scalars.iter().enumerate().all(|(slot, scalar)| {
                let at = field.offset + slot * width;
                row.get_mut(at..at + width)
                    .is_some_and(|out| encode_scalar(field.scalar, scalar, out))
            })
        })
    }
}

/// Supported record scalar widths; `None` is an unsupported layout, not zero bytes.
const fn scalar_width(scalar: MirScalarLayout) -> Option<usize> {
    Some(match scalar {
        MirScalarLayout::I8 | MirScalarLayout::U8 => 1,
        MirScalarLayout::I16
        | MirScalarLayout::U16
        | MirScalarLayout::F16
        | MirScalarLayout::Bf16 => 2,
        MirScalarLayout::I32 | MirScalarLayout::U32 | MirScalarLayout::F32 => 4,
        MirScalarLayout::I64 | MirScalarLayout::U64 => 8,
        _ => return None,
    })
}

/// Decode one exact-width field chunk, widening half and binary32 floats to runner carriers.
fn decode_scalar(scalar: MirScalarLayout, bytes: &[u8]) -> Option<Value> {
    Some(match scalar {
        MirScalarLayout::I8 => Value::Int(i64::from(i8::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::U8 => Value::Int(i64::from(u8::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::I16 => Value::Int(i64::from(i16::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::U16 => Value::Int(i64::from(u16::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::I32 => Value::Int(i64::from(i32::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::U32 => Value::Int(i64::from(u32::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::I64 => Value::Int(i64::from_le_bytes(bytes.try_into().ok()?)),
        MirScalarLayout::U64 => Value::UInt(u64::from_le_bytes(bytes.try_into().ok()?)),
        MirScalarLayout::F32 => Value::Float(f64::from(f32::from_le_bytes(bytes.try_into().ok()?))),
        MirScalarLayout::F16 => Value::Float(f64::from(crate::half_to_f32(u16::from_le_bytes(
            bytes.try_into().ok()?,
        )))),
        MirScalarLayout::Bf16 => Value::Float(f64::from(f32::from_bits(
            u32::from(u16::from_le_bytes(bytes.try_into().ok()?)) << 16,
        ))),
        _ => return None,
    })
}

/// Encode with checked integer narrowing and the selected float rounding.
/// Output is untouched unless both carrier and exact byte length are accepted.
#[expect(clippy::cast_possible_truncation)]
fn encode_scalar(scalar: MirScalarLayout, value: &Value, out: &mut [u8]) -> bool {
    let bytes: Option<Vec<u8>> = match (scalar, value) {
        (MirScalarLayout::I8, v) => narrow_int::<i8>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::U8, v) => narrow_int::<u8>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::I16, v) => narrow_int::<i16>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::U16, v) => narrow_int::<u16>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::I32, v) => narrow_int::<i32>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::U32, v) => narrow_int::<u32>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::I64, v) => narrow_int::<i64>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::U64, v) => narrow_int::<u64>(v).map(|n| n.to_le_bytes().to_vec()),
        (MirScalarLayout::F32, Value::Float(v)) => Some((*v as f32).to_le_bytes().to_vec()),
        (MirScalarLayout::F16, Value::Float(v)) => {
            Some(crate::f32_to_f16_rn(*v as f32).to_le_bytes().to_vec())
        }
        (MirScalarLayout::Bf16, Value::Float(v)) => {
            let rounded = crate::bf16_round_f64(*v) as f32;
            Some(((rounded.to_bits() >> 16) as u16).to_le_bytes().to_vec())
        }
        _ => None,
    };
    bytes.is_some_and(|bytes| {
        let fits = bytes.len() == out.len();
        if fits {
            out.copy_from_slice(&bytes);
        }
        fits
    })
}

/// Interior-mutable tensor backing, usually shared by `Arc`, with transport counters.
///
/// Access is closure-scoped. Callers must serialize writes and avoid incompatible re-entry from
/// callbacks. Concurrent reads are permitted only while the backing is immutable; callers must
/// exclude writes for the duration of those reads. Debug builds use an atomic borrow flag to
/// detect overlapping accesses; release builds do not check. A guard releases the claim on unwind.
/// Boxed storage may contain thread-affine `Rc` values, so callers sharing a cell across workers
/// must also ensure its contents are safe to access on those workers.
///
/// Writes materialize deferred zeros first. Typed shared slice access and equality also
/// materialize; ordinary scalar/byte reads need not. Relaxed activity counters do not synchronize
/// storage access. Sharing an `Arc<DenseCell>` shares both content and counters; cloning the cell
/// itself copies the backing and resets counters, without recursively copying boxed interiors.
///
/// # Panics
///
/// In debug builds, access methods panic on incompatible nested borrows. Release builds omit that
/// protection rather than making the overlap safe. Callback panics propagate after guard cleanup.
pub struct DenseCell {
    /// Backing reached only under the externally maintained read/write discipline.
    inner: UnsafeCell<DenseStorage>,
    /// `> 0`: that many shared borrows; `-1`: one exclusive borrow. Only
    /// maintained when `debug_assertions` is on.
    borrow: AtomicIsize,
    /// Logical elements requested by bulk boxing from non-boxed storage, including deferred zeros.
    boxed: AtomicU64,
    /// Completed calls to `set`, including calls that rejected the index or value.
    stored: AtomicU64,
    /// Where to report this backing's device buffer when the backing is dropped, if a device
    /// owns one.
    watch: OnceLock<ReleaseWatch>,
    /// Boxed shared backings deep-copy values under `shared_values_lock` before worker reads.
    shared_values: AtomicBool,
    /// Serializes cloning boxed values stored in a shared immutable backing.
    shared_values_lock: Mutex<()>,
}

/// Tokens of device buffers whose host backing has been dropped, in drop order.
///
/// A device owner registers each backing it mirrors with [`DenseCell::watch_release`] and later
/// drains the queue, so finding the buffers to free costs the number that died and not the number
/// that exist.
#[derive(Debug, Default)]
pub struct ReleaseQueue(Mutex<Vec<u64>>);

impl ReleaseQueue {
    /// A queue with nothing released.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Remove and return every token released since the last call.
    pub fn take(&self) -> Vec<u64> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn push(&self, token: u64) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(token);
    }
}

/// Reports a dropped backing's current device token to its owner's queue.
///
/// This is a field of the cell, not a `Drop` impl on the cell, so [`DenseCell::into_inner`] can
/// still move the backing out.
struct ReleaseWatch {
    queue: Arc<ReleaseQueue>,
    token: AtomicU64,
}

impl Drop for ReleaseWatch {
    fn drop(&mut self) {
        self.queue.push(self.token.load(Ordering::Relaxed));
    }
}

// SAFETY: transfer is valid only for backings whose contents are safe to move between threads;
// boxed storage containing thread-affine values remains the caller's responsibility.
unsafe impl Send for DenseCell {}
// SAFETY: concurrent access must be read-only or externally serialized. Debug builds detect
// overlapping mutable/read access, but release builds rely on that caller contract.
unsafe impl Sync for DenseCell {}

/// Releases a borrow-flag claim when the closure returns or unwinds.
struct BorrowGuard<'a> {
    flag: &'a AtomicIsize,
    exclusive: bool,
}

impl Drop for BorrowGuard<'_> {
    /// Restore the debug borrow claim even if a callback unwinds, so a caught panic does not
    /// permanently poison later access. Release builds never acquired a claim to restore.
    fn drop(&mut self) {
        if cfg!(debug_assertions) {
            if self.exclusive {
                self.flag.store(0, Ordering::Release);
            } else {
                self.flag.fetch_sub(1, Ordering::Release);
            }
        }
    }
}

impl DenseCell {
    /// Wrap a backing without copying or validation; both counters start at zero.
    /// The caller retains responsibility for direct variants' row/lane invariants and for the
    /// serialized, compatible-borrow discipline described on this type.
    #[must_use]
    pub fn new(storage: DenseStorage) -> Self {
        Self {
            inner: UnsafeCell::new(storage),
            borrow: AtomicIsize::new(0),
            boxed: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            watch: OnceLock::new(),
            shared_values: AtomicBool::new(false),
            shared_values_lock: Mutex::new(()),
        }
    }

    /// Mark a decoded backing as immutable and shared across CPU workers.
    ///
    /// Boxed `Value` reads are deep-copied while serialized, keeping their `Rc` interiors
    /// worker-local. Typed scalar storage needs no additional read handling. The caller must
    /// prevent all writes for the lifetime of sharing.
    pub fn mark_shared_read_only(&self) {
        let boxed = self.read(|storage| {
            matches!(
                storage,
                DenseStorage::Values(_) | DenseStorage::VectorValues { .. }
            )
        });
        self.shared_values.store(boxed, Ordering::Release);
    }

    /// Report `token` to `queue` when this backing is dropped. Watching again re-keys the
    /// report, as when the device moves the buffer; a backing belongs to one queue.
    pub fn watch_release(&self, queue: &Arc<ReleaseQueue>, token: u64) {
        let watch = self.watch.get_or_init(|| ReleaseWatch {
            queue: Arc::clone(queue),
            token: AtomicU64::new(token),
        });
        watch.token.store(token, Ordering::Relaxed);
    }

    /// Allocate an ordinary zero backing, not a deferred one, with zeroed counters.
    #[must_use]
    pub fn zeros(kind: DenseKind, len: usize) -> Self {
        Self::new(DenseStorage::zeros(kind, len))
    }

    /// Wrap [`DenseStorage::from_values`], including its inference, rounding, and boxed fallback.
    #[must_use]
    pub fn from_values(values: Vec<Value>, kind: Option<DenseKind>) -> Self {
        Self::new(DenseStorage::from_values(values, kind))
    }

    /// Consume the cell without materializing; return its backing and discard its counters.
    pub fn into_inner(self) -> DenseStorage {
        self.inner.into_inner()
    }

    /// Hold a shared claim through callback unwinding; no release-build check exists.
    fn read<R>(&self, f: impl FnOnce(&DenseStorage) -> R) -> R {
        if cfg!(debug_assertions) {
            loop {
                let current = self.borrow.load(Ordering::Acquire);
                assert!(
                    current >= 0,
                    "DenseCell: shared borrow while mutably borrowed"
                );
                assert_ne!(
                    current,
                    isize::MAX,
                    "DenseCell: shared borrow count overflow"
                );
                let next = current + 1;
                if self
                    .borrow
                    .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            }
        }
        let _guard = BorrowGuard {
            flag: &self.borrow,
            exclusive: false,
        };
        // SAFETY: immutable dense backings support concurrent reads; debug builds use the
        // atomic flag to reject any overlapping mutable access.
        f(unsafe { &*self.inner.get() })
    }

    /// Hold an exclusive claim and materialize first, even if the callback rejects a write.
    /// The guard covers materialization too, since allocating a deferred array replaces the
    /// storage variant and must not invalidate any outstanding shared reference.
    fn write<R>(&self, f: impl FnOnce(&mut DenseStorage) -> R) -> R {
        if cfg!(debug_assertions) {
            assert_eq!(
                self.borrow
                    .compare_exchange(0, -1, Ordering::AcqRel, Ordering::Acquire),
                Ok(0),
                "DenseCell: mutable borrow while already borrowed"
            );
        }
        let _guard = BorrowGuard {
            flag: &self.borrow,
            exclusive: true,
        };
        // SAFETY: writes are exclusive under the caller's synchronization discipline; debug
        // builds reject overlapping readers and writers using the atomic borrow flag.
        let storage = unsafe { &mut *self.inner.get() };
        // A write needs the real array: materialize deferred zeros first.
        // One discriminant compare on every write; reads stay deferred.
        storage.materialized_zeros();
        f(storage)
    }

    /// Materialize deferred zeros in place: the typed shared slice view below
    /// hands out bytes, so it runs through here first. Reads elsewhere stay
    /// deferred.
    fn materialize(&self) {
        if !self.read(DenseStorage::is_deferred_zeros) {
            return;
        }
        self.write(|_| {});
    }

    /// Logical element count without materializing deferred zeros.
    /// Inherits the zero-row-size panic of [`DenseStorage::len`] for materialized records.
    pub fn len(&self) -> usize {
        self.read(DenseStorage::len)
    }

    /// Whether no logical elements exist; zero backing bytes alone do not imply emptiness.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element type, or `None` for boxed, vector and record storage.
    pub fn kind(&self) -> Option<DenseKind> {
        self.read(DenseStorage::kind)
    }

    /// Read as [`DenseStorage::get`] does; `None` is an invalid index or undecodable row.
    /// Does not increment bulk-boxing counters or materialize the backing array.
    pub fn get(&self, index: usize) -> Option<Value> {
        if !self.shared_values.load(Ordering::Acquire) {
            return self.read(|storage| storage.get(index));
        }
        let _guard = self
            .shared_values_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.read(|storage| storage.get(index).map(|value| value.deep_copy()))
    }

    /// Row byte size for materialized or deferred records; `None` for other backings.
    pub fn record_size(&self) -> Option<usize> {
        self.read(|storage| storage.record_layout().map(|layout| layout.size()))
    }

    /// See [`DenseStorage::set`]; increments the element-store counter once on return, whether the
    /// write succeeded or was rejected. A panic before the counter update is not counted.
    pub fn set(&self, index: usize, value: &Value) -> bool {
        self.write(|storage| {
            let stored = storage.set(index, value);
            self.stored.fetch_add(1, Ordering::Relaxed);
            stored
        })
    }

    /// Collect [`DenseStorage::to_values`] and count logical elements boxed from non-boxed backings.
    /// Boxed/vector clones do not increment the counter; nested values can remain shared.
    pub fn to_values(&self) -> Vec<Value> {
        let shared = self.shared_values.load(Ordering::Acquire);
        let _guard = shared.then(|| {
            self.shared_values_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        });
        self.read(|storage| {
            let mut values = storage.to_values();
            if shared {
                values = values.iter().map(Value::deep_copy).collect();
            }
            if !matches!(
                storage,
                DenseStorage::Values(_) | DenseStorage::VectorValues { .. }
            ) {
                self.boxed.fetch_add(
                    u64::try_from(storage.len()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            values
        })
    }

    /// Logical elements requested by calls to [`DenseCell::to_values`] and
    /// [`DenseCell::values_prefix`] on non-boxed backings, including deferred zeros.
    /// Neither boxed variant is counted, nor is `get`. Undecodable records still contribute their
    /// logical/requested count, so this is not always the number of returned `Value`s.
    /// Reads use relaxed ordering; cumulative additions can wrap rather than saturating.
    #[must_use]
    pub fn boxed_elements(&self) -> u64 {
        self.boxed.load(Ordering::Relaxed)
    }

    /// Completed calls to [`DenseCell::set`], including rejected writes but excluding bulk slice
    /// and byte writes. The relaxed counter can wrap; it does not synchronize access to contents.
    #[must_use]
    pub fn element_stores(&self) -> u64 {
        self.stored.load(Ordering::Relaxed)
    }

    /// Run `f` once over boxed elements in either boxed storage variant; `None` for every other
    /// variant, without calling `f` (use [`DenseCell::to_values`] to box on demand).
    /// Deferred vectors remain deferred. The shared backing borrow lasts through the callback;
    /// it must not re-enter a method that writes or materializes this cell.
    pub fn with_values<R>(&self, f: impl FnOnce(&[Value]) -> R) -> Option<R> {
        if self.shared_values.load(Ordering::Acquire) {
            let guard = self
                .shared_values_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let values = self.read(|storage| match storage {
                DenseStorage::Values(items) | DenseStorage::VectorValues { items, .. } => {
                    Some(items.iter().map(Value::deep_copy).collect::<Vec<_>>())
                }
                _ => None,
            })?;
            drop(guard);
            return Some(f(&values));
        }
        self.read(|storage| match storage {
            DenseStorage::Values(items) | DenseStorage::VectorValues { items, .. } => {
                Some(f(items))
            }
            _ => None,
        })
    }

    /// Clone the backing without materializing or copying counters. Scalar arrays and record bytes
    /// are independent; boxed values can retain shared interiors.
    pub fn clone_storage(&self) -> DenseStorage {
        if self.shared_values.load(Ordering::Acquire) {
            let _guard = self
                .shared_values_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            return self.read(|storage| match storage {
                DenseStorage::Values(items) => {
                    DenseStorage::Values(items.iter().map(Value::deep_copy).collect())
                }
                DenseStorage::VectorValues { items, lanes } => DenseStorage::VectorValues {
                    items: items.iter().map(Value::deep_copy).collect(),
                    lanes: *lanes,
                },
                other => other.clone(),
            });
        }
        self.read(DenseStorage::clone)
    }

    /// Read [`DenseStorage::backing_bytes`], an estimate excluding capacities and heap overhead.
    /// Deferred zeros count as zero; materialized vector metadata includes outer and lane slots.
    /// The dispatcher's host storage accounting reads this around downloads.
    #[must_use]
    pub fn backing_bytes(&self) -> usize {
        self.read(DenseStorage::backing_bytes)
    }

    /// Collect the first `count` reads and count requested elements for non-boxed backings.
    /// The caller must keep `count <= len()`; see [`DenseStorage::values_prefix`] for omissions.
    ///
    /// # Panics
    ///
    /// Panics on an excessive count for boxed or materialized vector storage.
    pub fn values_prefix(&self, count: usize) -> Vec<Value> {
        let shared = self.shared_values.load(Ordering::Acquire);
        let _guard = shared.then(|| {
            self.shared_values_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        });
        self.read(|storage| {
            let mut values = storage.values_prefix(count);
            if shared {
                values = values.iter().map(Value::deep_copy).collect();
            }
            if !matches!(
                storage,
                DenseStorage::Values(_) | DenseStorage::VectorValues { .. }
            ) {
                self.boxed
                    .fetch_add(u64::try_from(count).unwrap_or(u64::MAX), Ordering::Relaxed);
            }
            values
        })
    }

    /// Typed shared slice for the duration of `f`; `None` on a kind mismatch.
    /// Deferred zeros materialize even on a kind mismatch. The callback must not mutate this cell
    /// through another access method.
    pub fn with_slice<T: DenseElement, R>(&self, f: impl FnOnce(&[T]) -> R) -> Option<R> {
        self.materialize();
        self.read(|storage| storage.slice::<T>().map(f))
    }

    /// Typed exclusive slice for `f`; `None` on a kind mismatch, without calling `f`.
    /// Deferred zeros materialize even on a mismatch. Slice writes do not count as element stores.
    /// The callback must not re-enter any access method on this cell.
    pub fn with_slice_mut<T: DenseElement, R>(&self, f: impl FnOnce(&mut [T]) -> R) -> Option<R> {
        self.write(|storage| storage.slice_mut::<T>().map(f))
    }

    /// See [`DenseStorage::with_le_bytes`]. The callback holds a shared backing borrow even when
    /// the byte buffer is owned; it must not re-enter a writing/materializing access to this cell.
    pub fn with_le_bytes<R>(
        &self,
        range: Range<usize>,
        f: impl FnOnce(Cow<'_, [u8]>) -> R,
    ) -> Option<R> {
        self.read(|storage| storage.with_le_bytes(range, f))
    }

    /// See [`DenseStorage::with_byte_slice`], with the same shared-callback borrow restriction as
    /// [`Self::with_le_bytes`].
    pub fn with_byte_slice<R>(&self, range: Range<usize>, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.read(|storage| storage.with_byte_slice(range, f))
    }

    /// Copy a half-open element range to owned little-endian bytes without materializing zeros.
    /// `None` has the same unsupported-backing/range meaning as [`DenseStorage::with_le_bytes`].
    #[allow(clippy::redundant_closure_for_method_calls)] // Preserves the callback's higher-ranked Cow lifetime.
    pub fn as_le_bytes(&self, range: Range<usize>) -> Option<Vec<u8>> {
        self.with_le_bytes(range, |bytes| bytes.into_owned())
    }

    /// See [`DenseStorage::write_le_bytes`]; bulk byte writes do not increment `element_stores`.
    pub fn write_le_bytes(&self, range: Range<usize>, bytes: &[u8]) -> bool {
        self.write(|storage| storage.write_le_bytes(range, bytes))
    }
}

impl std::fmt::Debug for DenseCell {
    /// Format the current storage representation without materializing deferred zeros or
    /// changing counters; nested boxed values use their own debug implementations.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.read(|storage| storage.fmt(f))
    }
}

impl PartialEq for DenseCell {
    /// Equality by storage content. A deferred zeros cell is its zeros: both
    /// sides materialize first, so a fresh twin compares equal to the zeros
    /// buffer it stands for (and to another twin of the same shape). Deferred
    /// vector values also compare by their elements with ordinary `Values`. Other variants retain
    /// representation-sensitive equality: equal-valued scalar arrays of different kinds differ,
    /// and float NaNs follow Rust's unequal-to-self behavior. Counters are ignored.
    fn eq(&self, other: &Self) -> bool {
        self.materialize();
        other.materialize();
        self.read(|a| {
            other.read(|b| match (a, b) {
                (DenseStorage::VectorValues { items, .. }, DenseStorage::Values(other))
                | (DenseStorage::Values(other), DenseStorage::VectorValues { items, .. }) => {
                    items == other
                }
                _ => a == b,
            })
        })
    }
}

impl Clone for DenseCell {
    /// Clone backing buffers with reset counters; boxed `Value` interiors may remain shared.
    fn clone(&self) -> Self {
        Self::new(self.clone_storage())
    }
}

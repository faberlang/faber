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

use crate::dense_half::{
    decode_half, float_kind, le_bytes_u16, reads_back_exactly, set_half, write_le_u16, zero_value,
};
use crate::value::Value;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir_core::{
    MirDeviceViewElement, MirScalarLayout, MirType, MirValidationContext, StructLayoutRefusal,
    resolve_struct_layout,
};
use radix_types::{FloatFormat, Primitive, Type, TypeId, TypeTable};
use std::borrow::Cow;
use std::cell::{RefCell, UnsafeCell};
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// One aligned byte word; eight-byte alignment gives every admitted complex component
/// (`alignof(u8/u16/f32/f64)`) enough alignment for native interop.
#[repr(align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AlignedWord([u8; 8]);

/// Interleaved complex bytes whose allocation is aligned for every admitted component.
///
/// `Vec<u8>` promises only byte alignment, but [`crate::complex_abi::ComplexAbiLayout`] advertises
/// `alignof(T)` for a native `{ T re; T im; }` boundary. The backing allocates [`AlignedWord`]
/// chunks, so a pointer to the first component is aligned for `u8`, `u16`, `f32`, and `f64`
/// carriers; `len` keeps the logical byte count so trailing padding stays invisible.
#[derive(Clone, Debug)]
pub struct AlignedBytes {
    words: Vec<AlignedWord>,
    len: usize,
}

impl AlignedBytes {
    /// Zeroed bytes of `len` logical bytes, or `None` when the allocation size overflows.
    #[must_use]
    fn with_len(len: usize) -> Option<Self> {
        let words = len.checked_add(7)?.checked_div(8)?;
        Some(Self {
            words: vec![AlignedWord::default(); words],
            len,
        })
    }

    /// Logical byte count, excluding trailing alignment padding.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Borrow the logical bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `words` holds at least `len` initialized bytes at eight-byte alignment,
        // and `u8` accepts any alignment.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len) }
    }

    /// Mutably borrow the logical bytes.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: as `as_slice`, over the same uniquely borrowed allocation.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.len) }
    }

    /// Whether every logical byte is zero.
    #[must_use]
    fn is_zero(&self) -> bool {
        self.as_slice().iter().all(|byte| *byte == 0)
    }

    /// Shrink the logical byte length, discarding any unused trailing words.
    fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        let words = new_len.div_ceil(8);
        self.words.truncate(words);
        self.len = new_len;
    }
}

impl PartialEq for AlignedBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedBytes {}

/// Resizable packed complex list backing, independent of list ownership and aliasing.
///
/// The private storage is always `DenseStorage::Complex` with a supported layout and
/// a whole number of little-endian `[re, im]` pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexListCell {
    storage: DenseStorage,
}

impl ComplexListCell {
    /// Pack values, refusing unsupported formats and non-complex elements.
    #[must_use]
    pub fn from_values(format: radix_types::FloatFormat, values: Vec<Value>) -> Option<Self> {
        Some(Self {
            storage: DenseStorage::complex_from_values(format, values)?,
        })
    }

    /// Copy a whole number of little-endian pairs into aligned storage.
    #[must_use]
    pub fn from_le_bytes(format: radix_types::FloatFormat, input: &[u8]) -> Option<Self> {
        let layout = crate::complex_abi::ComplexAbiLayout::new(format)?;
        if !input.len().is_multiple_of(layout.size()) {
            return None;
        }
        let mut bytes = AlignedBytes::with_len(input.len())?;
        bytes.as_mut_slice().copy_from_slice(input);
        Some(Self {
            storage: DenseStorage::Complex { format, bytes },
        })
    }

    /// Number of complex elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// Whether the list is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read an element, or return `None` for an invalid index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Value> {
        self.storage.get(index)
    }

    /// Replace an element; invalid indices or values leave the list unchanged.
    pub fn set(&mut self, index: usize, value: &Value) -> bool {
        self.storage.set(index, value)
    }

    /// Append a complex element; invalid values leave the list unchanged.
    pub fn push(&mut self, value: &Value) -> bool {
        self.storage.complex_push(value)
    }

    /// Read the first element, or `None` when empty.
    #[must_use]
    pub fn first(&self) -> Option<Value> {
        self.get(0)
    }

    /// Read the last element, or `None` when empty.
    #[must_use]
    pub fn last(&self) -> Option<Value> {
        self.get(self.len().checked_sub(1)?)
    }

    /// Remove and return the last element, or `None` when empty.
    pub fn pop(&mut self) -> Option<Value> {
        let last_index = self.len().checked_sub(1)?;
        let last = self.get(last_index)?;
        let DenseStorage::Complex { format, bytes } = &mut self.storage else {
            return None;
        };
        let layout = crate::complex_abi::ComplexAbiLayout::new(*format)?;
        let new_len = bytes.len().checked_sub(layout.size())?;
        bytes.truncate(new_len);
        Some(last)
    }

    /// Remove and return the first element, shifting remaining packed bytes left.
    pub fn remove_first(&mut self) -> Option<Value> {
        let first = self.get(0)?;
        let DenseStorage::Complex { format, bytes } = &mut self.storage else {
            return None;
        };
        let layout = crate::complex_abi::ComplexAbiLayout::new(*format)?;
        let stride = layout.size();
        let new_len = bytes.len().checked_sub(stride)?;
        bytes.as_mut_slice().copy_within(stride.., 0);
        bytes.truncate(new_len);
        Some(first)
    }

    /// Reverse elements in place by swapping raw packed `[re, im]` chunks.
    pub fn reverse_in_place(&mut self) {
        let DenseStorage::Complex { format, bytes } = &mut self.storage else {
            return;
        };
        let Some(layout) = crate::complex_abi::ComplexAbiLayout::new(*format) else {
            return;
        };
        let stride = layout.size();
        let count = bytes.len() / stride;
        let slice = bytes.as_mut_slice();
        for i in 0..(count / 2) {
            let j = count - 1 - i;
            let left_start = i * stride;
            let right_start = j * stride;
            let (left_half, right_half) = slice.split_at_mut(right_start);
            left_half[left_start..left_start + stride].swap_with_slice(&mut right_half[..stride]);
        }
    }

    /// Copy the half-open element range `[start, end)` into a new packed list cell.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> Option<Self> {
        let layout = self.layout()?;
        let bytes = self.bytes()?;
        let stride = layout.size();
        if start > end || end > self.len() {
            return None;
        }
        let byte_start = start.checked_mul(stride)?;
        let byte_end = end.checked_mul(stride)?;
        Self::from_le_bytes(layout.format(), bytes.get(byte_start..byte_end)?)
    }

    /// Copy elements in `[start, end)` advancing by `step` into a new packed list cell.
    #[must_use]
    pub fn slice_stepped(&self, start: usize, end: usize, step: usize) -> Option<Self> {
        if step == 0 || start > end || end > self.len() {
            return None;
        }
        if step == 1 {
            return self.slice(start, end);
        }
        let layout = self.layout()?;
        let bytes = self.bytes()?;
        let stride = layout.size();
        let count = (start..end).step_by(step).count();
        let mut out = AlignedBytes::with_len(count.checked_mul(stride)?)?;
        for (dest_idx, src_idx) in (start..end).step_by(step).enumerate() {
            let src_start = src_idx.checked_mul(stride)?;
            let dst_start = dest_idx.checked_mul(stride)?;
            out.as_mut_slice()[dst_start..dst_start + stride]
                .copy_from_slice(bytes.get(src_start..src_start + stride)?);
        }
        Some(Self {
            storage: DenseStorage::Complex {
                format: layout.format(),
                bytes: out,
            },
        })
    }

    /// Gather elements by `order` indices into a new packed list cell, preserving raw bytes.
    #[must_use]
    pub fn permute(&self, order: &[usize]) -> Option<Self> {
        let layout = self.layout()?;
        let bytes = self.bytes()?;
        let stride = layout.size();
        let mut out = AlignedBytes::with_len(order.len().checked_mul(stride)?)?;
        for (dest_idx, &src_idx) in order.iter().enumerate() {
            let src_start = src_idx.checked_mul(stride)?;
            let dst_start = dest_idx.checked_mul(stride)?;
            out.as_mut_slice()[dst_start..dst_start + stride]
                .copy_from_slice(bytes.get(src_start..src_start + stride)?);
        }
        Some(Self {
            storage: DenseStorage::Complex {
                format: layout.format(),
                bytes: out,
            },
        })
    }

    /// Decode every packed element in order into `Value::Complex` values.
    #[must_use]
    pub fn to_values(&self) -> Vec<Value> {
        self.storage.to_values()
    }

    /// Clone the underlying packed `DenseStorage::Complex` backing without re-encoding.
    #[must_use]
    pub fn to_dense_storage(&self) -> DenseStorage {
        self.storage.clone()
    }

    /// Component float format of this packed list.
    #[must_use]
    pub fn format(&self) -> Option<radix_types::FloatFormat> {
        self.layout()
            .map(crate::complex_abi::ComplexAbiLayout::format)
    }

    /// Interleaved little-endian bytes, excluding alignment padding.
    #[must_use]
    pub fn bytes(&self) -> Option<&[u8]> {
        self.storage.complex_bytes()
    }

    /// Native interop layout of an element.
    #[must_use]
    pub fn layout(&self) -> Option<crate::complex_abi::ComplexAbiLayout> {
        self.storage.complex_layout()
    }
}

/// Scalar representation of a typed array, independent of shape and semantic arithmetic policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenseKind {
    /// IEEE binary16 stored as raw `u16` bit patterns, read as widened `Value::Float`.
    F16,
    /// BFloat16 stored as raw `u16` bit patterns, read as widened `Value::Float`.
    BF16,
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
    /// Number of bytes per element in the little-endian view: one, two, four, or eight.
    /// This is independent of any tensor shape or vector lane count.
    #[must_use]
    pub const fn width(self) -> usize {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F16 | Self::BF16 => 2,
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
    /// Binary16 raw bit patterns; `set` rounds from the runner's binary64 carrier.
    F16(Vec<u16>),
    /// BFloat16 raw bit patterns; `set` rounds from the runner's binary64 carrier.
    BF16(Vec<u16>),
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
    /// Packed complex elements in the ruled contiguous `[re, im]` layout
    /// (`crate::complex_abi`): each element is `sizeof(T)` native little-endian
    /// bytes of the real component immediately followed by `sizeof(T)` bytes of
    /// the imaginary component, so `bytes.len() == len * 2 * sizeof(T)`.
    Complex {
        /// Component format `T`; the component width must have a native carrier.
        format: radix_types::FloatFormat,
        /// Interleaved native little-endian `[re, im]` component bytes, aligned for the carrier.
        bytes: AlignedBytes,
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
    /// Bit-packed non-native integer elements (`tensor<uK|iK, …>`, prior work Phase 2
    /// wave 1): contiguous LSB-first 32-bit words, each inner row (the last
    /// axis) padded to a whole number of words — `ceil(inner_cols * K / 32)`
    /// words per row, matching `radix_types::packed_tensor_word_count`.
    /// Trailing padding bits of every row are zero: constructors normalize and
    /// masked element writes preserve it; direct construction must keep that
    /// invariant. `get`/`set` address physical element indices as
    /// `row * inner_cols + col`, so affine views stay valid exactly while the
    /// inner row width is unchanged (see `TensorValue`'s zero-copy view
    /// contract). Elements are not byte-aligned: the word codecs, not
    /// `with_le_bytes`, are the transport.
    PackedWords {
        /// Exact element bit width (1..=63 unsigned, 2..=63 signed).
        bits: u8,
        /// Two's-complement signed elements (`iK`) when `true`.
        signed: bool,
        /// Elements per inner row (the last axis's extent).
        inner_cols: u64,
        /// LSB-first word buffer, row-padded; trailing row padding bits zero.
        words: Vec<u32>,
    },
    /// Bit-packed parameterized binary float elements (`tensor<float[S, E, M], …>`):
    /// contiguous LSB-first 32-bit words using the same row-padded layout as
    /// [`DenseStorage::PackedWords`] (`ceil(inner_cols * format.total_bits() / 32)`
    /// words per row, trailing row padding bits zero). Elements decode/encode via
    /// [`radix_types::FloatFormat`].
    PackedFloatWords {
        /// Parameterized float format `(signed, exp_bits, mant_bits)`.
        format: radix_types::FloatFormat,
        /// Elements per inner row (the last axis's extent).
        inner_cols: u64,
        /// LSB-first word buffer, row-padded; trailing row padding bits zero.
        words: Vec<u32>,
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

/// Built-in numeric scalar whose exact-width little-endian bit patterns are all valid.
///
/// # Safety
///
/// Implementors must have no padding bytes, must accept every bit pattern of
/// `size_of::<Self>()` bytes as a valid initialized value, and must satisfy
/// `size_of::<Self>() == Self::KIND.width()`.
unsafe trait NumericElement: DenseElement {
    /// Decode exact-length little-endian bytes on big-endian hosts.
    #[cfg(not(target_endian = "little"))]
    fn decode_le_slice(dst: &mut [Self], src: &[u8]);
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

        // SAFETY: `$ty` is one of f32/f64/i32/i64/u8/u32/u64: padding-free, valid for every
        // `size_of::<$ty>()`-byte bit pattern, and `size_of::<$ty>() == DenseKind::$variant.width()`.
        unsafe impl NumericElement for $ty {
            #[cfg(not(target_endian = "little"))]
            fn decode_le_slice(dst: &mut [Self], src: &[u8]) {
                let (chunks, remainder) = src.as_chunks::<{ std::mem::size_of::<Self>() }>();
                debug_assert!(remainder.is_empty());
                for (slot, chunk) in dst.iter_mut().zip(chunks) {
                    *slot = Self::from_le_bytes(*chunk);
                }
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
        Type::Primitive(Primitive::Bool) => Some(DenseKind::Bool),
        Type::PolicyFloat(_, width) | Type::SizedNumeric(Primitive::Float, width) => {
            float_kind(*width)
        }
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(DenseKind::I64),
        Type::Primitive(Primitive::Float) => Some(DenseKind::F64),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            radix_types::NumericWidth::I32 => Some(DenseKind::I32),
            radix_types::NumericWidth::I64 => Some(DenseKind::I64),
            radix_types::NumericWidth::U8 => Some(DenseKind::U8),
            radix_types::NumericWidth::U32 => Some(DenseKind::U32),
            radix_types::NumericWidth::U64 => Some(DenseKind::U64),
            _ => None,
        },
        _ => None,
    }
}

/// The bit-packed element facts of a bare non-native integer tensor element
/// (`tensor<uK|iK, …>`, prior work Phase 2): `(bits, signed)` exactly as
/// [`radix_mir_core::non_native_int_width`] admits. Aliases are followed; every
/// other element — including the policy word wrappers, which keep whole native
/// register cells like `tensor<wrapping<u8>>` does — yields `None`, so packed
/// storage is a fact of the bare `uK|iK` element alone.
///
/// # Panics
///
/// Panics if a referenced type ID is outside `types`. Alias cycles are not
/// detected and do not terminate.
#[must_use]
pub fn packed_int_of_type(types: &TypeTable, ty: TypeId) -> Option<(u8, bool)> {
    radix_mir_core::non_native_int_element_width(types, ty)
}

/// Parameterized binary float format for bit-packed tensor storage
/// (`tensor<float[S, E, M], …>`), peeling aliases.
#[must_use]
pub fn packed_float_of_type(types: &TypeTable, ty: TypeId) -> Option<radix_types::FloatFormat> {
    match types.get(ty) {
        Type::Alias(_, inner) => packed_float_of_type(types, *inner),
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::FloatBits(format)) => {
            Some(*format)
        }
        _ => None,
    }
}

impl DenseStorage {
    /// Allocate `len` zero elements of `kind` immediately, without deferred storage or boxing.
    /// Zero length produces an empty but still typed backing.
    #[must_use]
    pub fn zeros(kind: DenseKind, len: usize) -> Self {
        match kind {
            DenseKind::F16 => Self::F16(vec![0; len]),
            DenseKind::BF16 => Self::BF16(vec![0; len]),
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

    /// Pack complex values into the ruled contiguous `[re, im]` layout.
    ///
    /// Each element contributes `sizeof(T)` native little-endian real-component bytes followed by
    /// the same for the imaginary component, so `bytes.len() == values.len() * 2 * sizeof(T)`.
    /// Returns `None` for a component format with no native carrier or a non-complex value; the
    /// partially built buffer is then discarded.
    #[must_use]
    pub fn complex_from_values(
        format: radix_types::FloatFormat,
        values: Vec<Value>,
    ) -> Option<Self> {
        let layout = crate::complex_abi::ComplexAbiLayout::new(format)?;
        let mut bytes = AlignedBytes::with_len(values.len().checked_mul(layout.size())?)?;
        let mut encoded = Vec::with_capacity(layout.size());
        for (index, value) in values.into_iter().enumerate() {
            let Value::Complex(re, im) = value else {
                return None;
            };
            encoded.clear();
            crate::complex_abi::encode_packed(re, im, layout, false, &mut encoded)?;
            let start = index.checked_mul(layout.size())?;
            let row = bytes
                .as_mut_slice()
                .get_mut(start..start.checked_add(layout.size())?)?;
            row.copy_from_slice(&encoded);
        }
        Some(Self::Complex { format, bytes })
    }

    /// Append one complex element to packed storage, preserving the backing on refusal.
    ///
    /// Returns false for other storage variants, non-complex values, unsupported formats,
    /// or an overflowing byte length. This is a building block for resizable packed lists.
    #[must_use]
    pub fn complex_push(&mut self, value: &Value) -> bool {
        let (Self::Complex { format, bytes }, Value::Complex(re, im)) = (self, value) else {
            return false;
        };
        let Some(layout) = crate::complex_abi::ComplexAbiLayout::new(*format) else {
            return false;
        };
        let Some(len) = bytes.len().checked_add(layout.size()) else {
            return false;
        };
        let mut encoded = Vec::with_capacity(layout.size());
        if crate::complex_abi::encode_packed(*re, *im, layout, false, &mut encoded).is_none() {
            return false;
        }
        let Some(words) = len.checked_add(7).map(|size| size / 8) else {
            return false;
        };
        let start = bytes.len;
        bytes.words.resize(words, AlignedWord::default());
        bytes.len = len;
        bytes.as_mut_slice()[start..].copy_from_slice(&encoded);
        true
    }

    /// Ruled `[re, im]` layout of packed complex storage; `None` for every other variant.
    #[must_use]
    pub fn complex_layout(&self) -> Option<crate::complex_abi::ComplexAbiLayout> {
        match self {
            Self::Complex { format, .. } => crate::complex_abi::ComplexAbiLayout::new(*format),
            _ => None,
        }
    }

    /// Borrow the interleaved native little-endian component bytes; `None` for every other
    /// variant.
    #[must_use]
    pub fn complex_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Complex { bytes, .. } => Some(bytes.as_slice()),
            _ => None,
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

    /// `len` copies of `fill` in typed storage of `kind`, built directly rather than through a
    /// vector of boxed values: the bulk form of [`Self::from_values_exact`] over a repeated value.
    /// `None` when `fill` does not read back exactly as `kind`; the caller then keeps the boxed
    /// route, which decides exactly as before.
    #[must_use]
    pub fn filled_exact(fill: &Value, kind: DenseKind, len: usize) -> Option<Self> {
        if !reads_back_exactly(kind, fill) {
            return None;
        }
        let mut one = Self::zeros(kind, 1);
        if !one.set(0, fill) {
            return None;
        }
        // An all-zero-bits fill is deferred zeros: no host array until a host
        // write, and a device upload clears on the device instead of copying.
        if one.is_all_zero_bits() {
            return Some(Self::fresh_zeros(kind, len));
        }
        Some(match one {
            Self::F16(v) => Self::F16(vec![v[0]; len]),
            Self::BF16(v) => Self::BF16(vec![v[0]; len]),
            Self::F32(v) => Self::F32(vec![v[0]; len]),
            Self::F64(v) => Self::F64(vec![v[0]; len]),
            Self::I32(v) => Self::I32(vec![v[0]; len]),
            Self::I64(v) => Self::I64(vec![v[0]; len]),
            Self::U8(v) => Self::U8(vec![v[0]; len]),
            Self::U32(v) => Self::U32(vec![v[0]; len]),
            Self::U64(v) => Self::U64(vec![v[0]; len]),
            Self::Bool(v) => Self::Bool(vec![v[0]; len]),
            _ => return None,
        })
    }

    /// Whether every element of a typed scalar backing is the all-zero bit
    /// pattern (`+0.0`, `0`, `false`); `false` for any other storage.
    fn is_all_zero_bits(&self) -> bool {
        match self {
            Self::F16(v) | Self::BF16(v) => v.iter().all(|x| *x == 0),
            Self::F32(v) => v.iter().all(|x| x.to_bits() == 0),
            Self::F64(v) => v.iter().all(|x| x.to_bits() == 0),
            Self::I32(v) => v.iter().all(|x| *x == 0),
            Self::I64(v) => v.iter().all(|x| *x == 0),
            Self::U8(v) => v.iter().all(|x| *x == 0),
            Self::U32(v) => v.iter().all(|x| *x == 0),
            Self::U64(v) => v.iter().all(|x| *x == 0),
            Self::Bool(v) => v.iter().all(|x| !*x),
            Self::PackedWords { words, .. } | Self::PackedFloatWords { words, .. } => {
                words.iter().all(|x| *x == 0)
            }
            Self::Complex { bytes, .. } => bytes.is_zero(),
            _ => false,
        }
    }

    /// Element type, or `None` for boxed, vector and record storage (a record
    /// row is not one scalar kind; see [`DenseStorage::record_layout`]).
    #[must_use]
    pub fn kind(&self) -> Option<DenseKind> {
        match self {
            Self::F16(_) => Some(DenseKind::F16),
            Self::BF16(_) => Some(DenseKind::BF16),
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
            | Self::Complex { .. }
            | Self::Values(_)
            | Self::VectorValues { .. }
            | Self::FreshRecordZeros { .. }
            | Self::FreshVectorZeros { .. }
            | Self::PackedWords { .. }
            | Self::PackedFloatWords { .. } => None,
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

    /// Logical byte size of deferred zero storage, or `None` for materialized storage.
    ///
    /// Does not materialize the backing. Uses saturating multiplication so overflowing estimates
    /// clamp to `usize::MAX` instead of panicking.
    #[must_use]
    pub fn deferred_logical_bytes(&self) -> Option<usize> {
        match self {
            Self::FreshZeros { kind, len } => Some(len.saturating_mul(kind.width())),
            Self::FreshRecordZeros { layout, len } => Some(len.saturating_mul(layout.size())),
            Self::FreshVectorZeros {
                lane_kind,
                lanes,
                len,
            } => Some(
                len.saturating_mul(usize::from(*lanes))
                    .saturating_mul(lane_kind.width()),
            ),
            _ => None,
        }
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
            Self::F16(items) | Self::BF16(items) => items.len() * size_of::<u16>(),
            Self::F32(items) => items.len() * size_of::<f32>(),
            Self::F64(items) => items.len() * size_of::<f64>(),
            Self::I32(items) => items.len() * size_of::<i32>(),
            Self::I64(items) => items.len() * size_of::<i64>(),
            Self::U8(items) => items.len() * size_of::<u8>(),
            Self::U32(items) => items.len() * size_of::<u32>(),
            Self::U64(items) => items.len() * size_of::<u64>(),
            Self::Bool(items) => items.len() * size_of::<bool>(),
            Self::Record { bytes, .. } => bytes.len(),
            Self::Complex { bytes, .. } => bytes.len(),
            Self::Values(items) => items.len() * size_of::<Value>(),
            Self::VectorValues { items, lanes } => {
                items.len() * size_of::<Value>()
                    + items.len() * usize::from(*lanes) * size_of::<Value>()
            }
            Self::PackedWords { words, .. } | Self::PackedFloatWords { words, .. } => {
                words.len() * size_of::<u32>()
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
            Self::F16(items) | Self::BF16(items) => items.len(),
            Self::F32(items) => items.len(),
            Self::F64(items) => items.len(),
            Self::I32(items) => items.len(),
            Self::I64(items) => items.len(),
            Self::U8(items) => items.len(),
            Self::U32(items) => items.len(),
            Self::U64(items) => items.len(),
            Self::Bool(items) => items.len(),
            Self::Record { layout, bytes } => bytes.len() / layout.size(),
            Self::Complex { format, bytes } => crate::complex_abi::ComplexAbiLayout::new(*format)
                .map_or(0, |layout| bytes.len() / layout.size()),
            Self::Values(items) | Self::VectorValues { items, .. } => items.len(),
            Self::FreshZeros { len, .. }
            | Self::FreshRecordZeros { len, .. }
            | Self::FreshVectorZeros { len, .. } => *len,
            // Elements, not words: an inner row of zero extent or an empty
            // buffer holds no elements; otherwise `inner_cols x rows`.
            Self::PackedWords {
                bits,
                inner_cols,
                words,
                ..
            } => {
                if *inner_cols == 0 || words.is_empty() {
                    0
                } else {
                    let row_words = packed_row_words(*inner_cols, *bits).unwrap_or(u64::MAX);
                    let rows = u64::try_from(words.len()).unwrap_or(u64::MAX) / row_words;
                    usize::try_from(inner_cols.saturating_mul(rows)).unwrap_or(usize::MAX)
                }
            }
            Self::PackedFloatWords {
                format,
                inner_cols,
                words,
            } => {
                if *inner_cols == 0 || words.is_empty() {
                    0
                } else {
                    let row_words =
                        packed_row_words(*inner_cols, format.total_bits()).unwrap_or(u64::MAX);
                    let rows = u64::try_from(words.len()).unwrap_or(u64::MAX) / row_words;
                    usize::try_from(inner_cols.saturating_mul(rows)).unwrap_or(usize::MAX)
                }
            }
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
            Self::F16(items) => Value::Float(decode_half(FloatFormat::F16, *items.get(index)?)),
            Self::BF16(items) => Value::Float(decode_half(FloatFormat::BF16, *items.get(index)?)),
            Self::F32(items) => Value::Float(f64::from(*items.get(index)?)),
            Self::F64(items) => Value::Float(*items.get(index)?),
            Self::I32(items) => Value::Int(i64::from(*items.get(index)?)),
            Self::I64(items) => Value::Int(*items.get(index)?),
            Self::U8(items) => Value::Int(i64::from(*items.get(index)?)),
            Self::U32(items) => Value::Int(i64::from(*items.get(index)?)),
            Self::U64(items) => Value::UInt(*items.get(index)?),
            Self::Bool(items) => Value::Bool(*items.get(index)?),
            Self::Record { layout, bytes } => layout.decode(layout.row(bytes, index)?)?,
            Self::Complex { format, bytes } => {
                let layout = crate::complex_abi::ComplexAbiLayout::new(*format)?;
                let size = layout.size();
                let start = index.checked_mul(size)?;
                let (re, im) = crate::complex_abi::decode_packed(
                    bytes.as_slice().get(start..start.checked_add(size)?)?,
                    layout,
                    false,
                )?;
                Value::Complex(re, im)
            }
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
            Self::PackedWords {
                bits,
                signed,
                inner_cols,
                words,
            } => packed_element(*bits, *signed, *inner_cols, words, index)?,
            Self::PackedFloatWords {
                format,
                inner_cols,
                words,
            } => packed_float_element(*format, *inner_cols, words, index)?,
        })
    }

    /// Store an element with binary32 rounding or checked integer conversion as required.
    ///
    /// Returns `false` for an invalid index, carrier, record shape, or integer range, leaving
    /// element contents unchanged. Deferred zeros materialize even on failure. Unsigned backings
    /// accept fitting `Int` or `UInt` values; signed backings require `Int`. Boxed and vector
    /// backings clone any value without validating shape, copying a register-class vector or matrix so
    /// the element never shares lanes with the stored value. Record stores commit only after encoding
    /// the complete row, so a later bad field cannot leave earlier fields updated.
    ///
    /// # Panics
    ///
    /// Encoding a record panics if its struct or array/vector fields are already mutably borrowed.
    /// Deferred allocation has the size and allocation requirements of the zero constructors.
    #[must_use]
    #[expect(clippy::cast_possible_truncation)]
    pub fn set(&mut self, index: usize, value: &Value) -> bool {
        self.materialized_zeros();
        match (self, value) {
            (Self::F16(items), v) => set_half(items, index, v, FloatFormat::F16),
            (Self::BF16(items), v) => set_half(items, index, v, FloatFormat::BF16),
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
            (Self::Complex { format, bytes }, Value::Complex(re, im)) => {
                complex_store(*format, bytes, index, *re, *im)
            }
            (Self::Values(items) | Self::VectorValues { items, .. }, v) => {
                // A register-class value is stored by copy: the element owns its lanes.
                items
                    .get_mut(index)
                    .map(|s| *s = v.clone().copied_register_class())
            }
            (
                Self::PackedWords {
                    bits,
                    signed,
                    inner_cols,
                    words,
                },
                v,
            ) => {
                // Range-check and mask into the exact K-bit field; padding
                // bits are never touched.
                packed_store(*bits, *signed, *inner_cols, words, index, v)
            }
            (
                Self::PackedFloatWords {
                    format,
                    inner_cols,
                    words,
                },
                v,
            ) => packed_float_store(*format, *inner_cols, words, index, v),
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
            Self::F16(items) | Self::BF16(items) => le_bytes_u16(items, range, f),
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
            Self::Complex { format, bytes } => {
                let layout = crate::complex_abi::ComplexAbiLayout::new(*format)?;
                let size = layout.size();
                let part = bytes
                    .as_slice()
                    .get(range.start.checked_mul(size)?..range.end.checked_mul(size)?)?;
                Some(f(Cow::Borrowed(part)))
            }
            Self::Values(_) | Self::VectorValues { .. } => None,
            // A packed element is not byte-aligned; `to_words_b32` and
            // `to_bytes_le_be` are its transport.
            Self::PackedWords { .. } | Self::PackedFloatWords { .. } => None,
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
    #[must_use]
    pub fn write_le_bytes(&mut self, range: Range<usize>, bytes: &[u8]) -> bool {
        self.materialized_zeros();
        match self {
            Self::F16(items) | Self::BF16(items) => write_le_u16(items, range, bytes),
            Self::F32(items) => write_le_numeric(items, range, bytes),
            Self::F64(items) => write_le_numeric(items, range, bytes),
            Self::I32(items) => write_le_numeric(items, range, bytes),
            Self::I64(items) => write_le_numeric(items, range, bytes),
            Self::U8(items) => write_le_numeric(items, range, bytes),
            Self::U32(items) => write_le_numeric(items, range, bytes),
            Self::U64(items) => write_le_numeric(items, range, bytes),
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
                match rows.as_mut_slice().get_mut(start..end) {
                    Some(part) if part.len() == bytes.len() => {
                        part.copy_from_slice(bytes);
                        true
                    }
                    _ => false,
                }
            }
            Self::Complex {
                format,
                bytes: rows,
            } => {
                let Some(layout) = crate::complex_abi::ComplexAbiLayout::new(*format) else {
                    return false;
                };
                let size = layout.size();
                let (Some(start), Some(end)) =
                    (range.start.checked_mul(size), range.end.checked_mul(size))
                else {
                    return false;
                };
                match rows.as_mut_slice().get_mut(start..end) {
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
            | Self::PackedWords { .. }
            | Self::PackedFloatWords { .. }
            | Self::FreshZeros { .. }
            | Self::FreshRecordZeros { .. }
            | Self::FreshVectorZeros { .. } => false,
        }
    }
}

/// Store one complex element in native little-endian `[re, im]` bytes, committing only after the
/// complete component pair encodes.
fn complex_store(
    format: radix_types::FloatFormat,
    bytes: &mut AlignedBytes,
    index: usize,
    re: f64,
    im: f64,
) -> Option<()> {
    let layout = crate::complex_abi::ComplexAbiLayout::new(format)?;
    let size = layout.size();
    let start = index.checked_mul(size)?;
    let row = bytes
        .as_mut_slice()
        .get_mut(start..start.checked_add(size)?)?;
    let mut encoded = Vec::with_capacity(size);
    crate::complex_abi::encode_packed(re, im, layout, false, &mut encoded)?;
    row.copy_from_slice(&encoded);
    Some(())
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

/// Validate range and byte length once, then write exact-width little-endian numeric bytes.
fn write_le_numeric<T: NumericElement>(items: &mut [T], range: Range<usize>, bytes: &[u8]) -> bool {
    let Some(part) = items.get_mut(range) else {
        return false;
    };
    let byte_len = std::mem::size_of_val(part);
    if bytes.len() != byte_len {
        return false;
    }
    if byte_len == 0 {
        return true;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `T: NumericElement` guarantees no padding bytes and that every bit pattern is
        // valid; `part` is exclusively borrowed so it cannot alias `bytes`, and
        // `bytes.len() == byte_len == size_of_val(part)`.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(part.as_mut_ptr().cast::<u8>(), byte_len) };
        dst.copy_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        T::decode_le_slice(part, bytes);
    }
    true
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
            return Err(StructLayoutRefusal::NotAClass);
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
                    MirDeviceViewElement::Record(nested) => {
                        // A nested aggregate has no dense scalar encoding; the
                        // refusal names which kind arrived: a nested genus or a
                        // structural record field.
                        let mut nested = nested;
                        while let Type::Alias(_, inner) = types.get(nested) {
                            nested = *inner;
                        }
                        return Err(match types.get(nested) {
                            Type::Struct(_) => StructLayoutRefusal::NestedClass,
                            _ => StructLayoutRefusal::Record,
                        });
                    }
                    // A bit-packed integer element is a tensor fact (prior work
                    // Phase 2); it is never a record field.
                    MirDeviceViewElement::PackedInt { .. } => {
                        return Err(StructLayoutRefusal::UnsupportedField);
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
        MirScalarLayout::I64 | MirScalarLayout::U64 | MirScalarLayout::D64 => 8,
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
        MirScalarLayout::I64 | MirScalarLayout::D64 => {
            Value::Int(i64::from_le_bytes(bytes.try_into().ok()?))
        }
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
        (MirScalarLayout::D64, v) => crate::decimal::parts(v)
            .and_then(|(carrier, scale)| crate::decimal::store_carrier(carrier, scale))
            .map(|n| n.to_le_bytes().to_vec()),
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
    #[must_use]
    pub fn len(&self) -> usize {
        self.read(DenseStorage::len)
    }

    /// Whether no logical elements exist; zero backing bytes alone do not imply emptiness.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element type, or `None` for boxed, vector and record storage.
    pub fn kind(&self) -> Option<DenseKind> {
        self.read(DenseStorage::kind)
    }

    /// Whether the backing is still deferred zeros ([`DenseStorage::is_deferred_zeros`]).
    #[must_use]
    pub fn is_deferred_zeros(&self) -> bool {
        self.read(DenseStorage::is_deferred_zeros)
    }

    /// Read [`DenseStorage::deferred_logical_bytes`] without materializing the backing.
    #[must_use]
    pub fn deferred_logical_bytes(&self) -> Option<usize> {
        self.read(DenseStorage::deferred_logical_bytes)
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

    /// Struct definition carried by record storage, without decoding a row or resolving views.
    /// `None` for other backings.
    pub fn record_def(&self) -> Option<DefId> {
        self.read(|storage| storage.record_layout().map(|layout| layout.def()))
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

    /// Return an already materialized FP64 allocation without borrowing its elements.
    /// As with Vec::as_ptr / as_mut_ptr, aliases may coexist. The caller of the generated
    /// loop must keep the allocation live and serialize writes until the last pointer use.
    /// Deferred zeros must not allocate just because a loop is entered.
    pub fn f64_loop_base(&self, writable: bool) -> Option<*mut f64> {
        if !writable {
            return self.read(|storage| match storage {
                DenseStorage::F64(values) => Some(values.as_ptr().cast_mut()),
                _ => None,
            });
        }
        if self.is_deferred_zeros() {
            return None;
        }
        self.write(|storage| match storage {
            DenseStorage::F64(values) => Some(values.as_mut_ptr()),
            _ => None,
        })
    }

    /// Add to one FP64 cell under the ordinary dense write discipline. Refuse a nonfinite
    /// result without storing so the caller can replay its original checked operation.
    /// The caller must establish FP64 layout and a host-current, exclusively writable backing.
    pub fn try_add_f64(&self, index: usize, delta: f64) -> bool {
        if !delta.is_finite() {
            return false;
        }
        self.write(|storage| {
            let DenseStorage::F64(values) = storage else {
                return false;
            };
            let Some(cell) = values.get_mut(index) else {
                return false;
            };
            let sum = *cell + delta;
            if !sum.is_finite() {
                return false;
            }
            *cell = sum;
            self.stored.fetch_add(1, Ordering::Relaxed);
            true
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

    /// Write little-endian packed words with the same validation and padding normalization as
    /// [`DenseStorage::packed_write_word_bytes_le`]. Bulk writes do not increment `element_stores`.
    #[must_use]
    pub fn packed_write_word_bytes_le(&self, word_start: usize, bytes: &[u8]) -> bool {
        self.write(|storage| storage.packed_write_word_bytes_le(word_start, bytes))
    }

    /// Ruled `[re, im]` layout of packed complex storage ([`DenseStorage::complex_layout`]);
    /// `None` for every other variant.
    pub fn complex_layout(&self) -> Option<crate::complex_abi::ComplexAbiLayout> {
        self.read(DenseStorage::complex_layout)
    }

    /// Packed-storage facts of the backing ([`DenseStorage::packed_facts`]);
    /// `None` for every other variant. Never materializes: packed storage has
    /// no deferred form.
    pub fn packed_facts(&self) -> Option<PackedFacts> {
        self.read(DenseStorage::packed_facts)
    }

    /// Borrow the packed word buffer for `f` ([`DenseStorage::to_words_b32`]);
    /// `None` for any other variant. The callback holds a shared backing
    /// borrow and must not re-enter a writing access on this cell.
    pub fn with_words_b32<R>(&self, f: impl FnOnce(&[u32]) -> R) -> Option<R> {
        self.read(|storage| storage.to_words_b32().map(f))
    }

    /// Borrow the packed little-endian word image when the host byte order permits it.
    /// The callback holds a shared backing borrow and must not re-enter a writing access.
    pub fn with_packed_word_bytes_le<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.read(|storage| storage.packed_word_bytes_le().map(f))
    }

    /// See [`DenseStorage::to_bytes_le_be`]; allocates the byte image under a
    /// shared borrow.
    pub fn to_bytes_le_be(&self, big_endian: bool) -> Option<Vec<u8>> {
        self.read(|storage| storage.to_bytes_le_be(big_endian))
    }

    /// See [`DenseStorage::to_packed_values`]; allocates under a shared borrow.
    pub fn read_packed_values(&self) -> Option<Vec<Value>> {
        self.read(DenseStorage::to_packed_values)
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

// Bit-packed word codec (`DenseStorage::PackedWords`), prior work Phase 2 wave 1.
//
// Layout: contiguous LSB-first 32-bit words; each inner row (the last axis)
// occupies `ceil(inner_cols * K / 32)` words with its trailing padding bits
// zero. Elements unpack/pack through a 64-bit two-word window; a `K >= 35`
// element straddling a third word slides the window once (the bit span of any
// element is at most `31 + 63 = 94` bits, covered by two windows).

/// The low `n` bits set (`n <= 64`).
fn low_bits_u64(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1_u64 << n) - 1 }
}

/// Whether `bits` is an admitted packed-integer width: unsigned `1..=63`,
/// signed `2..=63`. A `u64` cannot round-trip through the 63-bit carrier;
/// signed `i1` is not an admitted packed type.
pub(crate) fn packed_int_width_is_valid(bits: u8, signed: bool) -> bool {
    if signed {
        (2..=63).contains(&bits)
    } else {
        (1..=63).contains(&bits)
    }
}

/// Row-padded word count of one inner row: `ceil(inner_cols * bits / 32)`.
/// `None` on arithmetic overflow (no allocation of that shape can exist).
fn packed_row_words(inner_cols: u64, bits: u8) -> Option<u64> {
    let inner_bits = u128::from(inner_cols).checked_mul(u128::from(bits))?;
    u64::try_from(inner_bits.checked_add(31)? / 32).ok()
}

/// Read `bits` bits LSB-first starting at bit `off` of `words[word0]`,
/// through a 64-bit two-word window; a `K >= 35` straddler slides the window
/// once for the third word. The caller guarantees `word0 < words.len()`.
fn read_packed_bits(words: &[u32], word0: usize, off: usize, bits: u8) -> u64 {
    let next = words.get(word0 + 1).copied().unwrap_or(0);
    let window = u64::from(words[word0]) | (u64::from(next) << 32);
    let mut value = window >> off;
    let have = 64 - off;
    if usize::from(bits) > have {
        let tail = words.get(word0 + 2).copied().unwrap_or(0);
        let tail_bits = usize::from(bits) - have;
        value |= (u64::from(tail) & low_bits_u64(tail_bits)) << have;
    }
    value & low_bits_u64(usize::from(bits))
}

/// Write the low `bits` bits of `raw` LSB-first starting at bit `off` of
/// `words[word0]`, read-modify-write masked so neighbouring fields (and row
/// padding) keep their bits. The caller guarantees the field lies inside the
/// buffer. In the two-word branch `bits + off <= 64`, so no set bit shifts out.
fn write_packed_bits(words: &mut [u32], word0: usize, off: usize, bits: u8, raw: u64) {
    let mask = low_bits_u64(usize::from(bits));
    let raw = raw & mask;
    let have = 64 - off;
    if usize::from(bits) <= have {
        let next = words.get(word0 + 1).copied().unwrap_or(0);
        let window = u64::from(words[word0]) | (u64::from(next) << 32);
        let window = (window & !(mask << off)) | (raw << off);
        words[word0] = u32::try_from(window & u64::from(u32::MAX)).unwrap_or(0);
        if off + usize::from(bits) > 32
            && let Some(slot) = words.get_mut(word0 + 1)
        {
            *slot = u32::try_from(window >> 32).unwrap_or(0);
        }
    } else {
        // Three-word straddle (odd K >= 35 at a 31-bit offset): the low `have`
        // bits fill words[word0..=word0+1], the remainder starts words[word0+2].
        let tail_bits = usize::from(bits) - have;
        let low_mask = low_bits_u64(have);
        let window = u64::from(words[word0]) | (u64::from(words[word0 + 1]) << 32);
        let window = (window & !(low_mask << off)) | ((raw & low_mask) << off);
        words[word0] = u32::try_from(window & u64::from(u32::MAX)).unwrap_or(0);
        words[word0 + 1] = u32::try_from(window >> 32).unwrap_or(0);
        let tail_mask = low_bits_u64(tail_bits);
        let tail = u32::try_from((raw >> have) & tail_mask).unwrap_or(0);
        words[word0 + 2] = (words[word0 + 2] & !u32::try_from(tail_mask).unwrap_or(0)) | tail;
    }
}

/// Locate the word/bit address of element `index` and prove it in-bounds.
fn packed_element_address(
    bits: u8,
    inner_cols: u64,
    words: &[u32],
    index: usize,
) -> Option<(usize, usize)> {
    if inner_cols == 0 || words.is_empty() {
        return None;
    }
    let inner = usize::try_from(inner_cols).ok()?;
    let row_words = usize::try_from(packed_row_words(inner_cols, bits)?).ok()?;
    let rows = words.len() / row_words;
    if index >= inner.checked_mul(rows)? {
        return None;
    }
    let (row, col) = (index / inner, index % inner);
    let bit_start = col.checked_mul(usize::from(bits))?;
    let word0 = row.checked_mul(row_words)?.checked_add(bit_start / 32)?;
    Some((word0, bit_start % 32))
}

/// Read one packed element in its runner carrier: unsigned as a nonnegative
/// `Value::Int` (a `u63` fits), signed with two's-complement sign-extension.
fn packed_element(
    bits: u8,
    signed: bool,
    inner_cols: u64,
    words: &[u32],
    index: usize,
) -> Option<Value> {
    let (word0, off) = packed_element_address(bits, inner_cols, words, index)?;
    let raw = read_packed_bits(words, word0, off, bits);
    Some(if signed {
        // Sign-extend the K-bit two's-complement field; the widened value
        // always fits i64 because K <= 63.
        let magnitude = 1_i128 << bits;
        let value = i128::from(raw);
        let extended = if value >= magnitude / 2 {
            value - magnitude
        } else {
            value
        };
        Value::Int(i64::try_from(extended).ok()?)
    } else {
        Value::Int(i64::try_from(raw).ok()?)
    })
}

/// The exact K-bit encoding of an in-range element value; `None` for a wrong
/// carrier (`Int` only when signed) or a value outside
/// `[0, 2^K - 1]` / `[-2^(K-1), 2^(K-1) - 1]`.
fn packed_raw_value(bits: u8, signed: bool, value: &Value) -> Option<u64> {
    let mask = low_bits_u64(usize::from(bits));
    if signed {
        let Value::Int(v) = value else {
            return None;
        };
        let bound = 1_i128 << (bits - 1);
        let v = i128::from(*v);
        if v < -bound || v > bound - 1 {
            return None;
        }
        // Two's complement within K bits: the wrap of `as u64` keeps the low bits.
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "the range check above proves the two's-complement K-bit encoding fits"
        )]
        Some((v as u64) & mask)
    } else {
        let v = match value {
            Value::Int(v) if *v >= 0 => u64::try_from(*v).ok()?,
            Value::UInt(v) => *v,
            _ => return None,
        };
        if v > mask {
            return None;
        }
        Some(v)
    }
}

/// Store one element: range-check first (an out-of-range value changes
/// nothing), then the masked field write; padding bits are never touched.
fn packed_store(
    bits: u8,
    signed: bool,
    inner_cols: u64,
    words: &mut [u32],
    index: usize,
    value: &Value,
) -> Option<()> {
    let raw = packed_raw_value(bits, signed, value)?;
    let (word0, off) = packed_element_address(bits, inner_cols, words, index)?;
    write_packed_bits(words, word0, off, bits, raw);
    Some(())
}

/// Read one packed parameterized-float element, decoding its bit field to `Value::Float`.
fn packed_float_element(
    format: radix_types::FloatFormat,
    inner_cols: u64,
    words: &[u32],
    index: usize,
) -> Option<Value> {
    let bits = format.total_bits();
    let (word0, off) = packed_element_address(bits, inner_cols, words, index)?;
    let raw = read_packed_bits(words, word0, off, bits);
    Some(Value::Float(format.decode_to_f64(raw)))
}

/// Encode and store one parameterized-float element into packed word storage.
fn packed_float_store(
    format: radix_types::FloatFormat,
    inner_cols: u64,
    words: &mut [u32],
    index: usize,
    value: &Value,
) -> Option<()> {
    let Value::Float(v) = value else {
        return None;
    };
    let bits = format.total_bits();
    let (word0, off) = packed_element_address(bits, inner_cols, words, index)?;
    let raw = format.encode_f64(*v);
    write_packed_bits(words, word0, off, bits, raw);
    Some(())
}

/// Zero the trailing padding bits at the end of every inner row. `row_words`
/// is nonzero (the caller holds a nonempty buffer) and the pad is `0..=31`
/// bits, so the mask keeps the low bits of each row's last word.
fn zero_row_padding(words: &mut [u32], inner_cols: u64, row_words: u64, bits: u8) {
    let inner_bits = u128::from(inner_cols) * u128::from(bits);
    let pad = usize::try_from((32 - (inner_bits % 32)) % 32).unwrap_or(0);
    if pad == 0 || row_words == 0 {
        return;
    }
    let row_words = usize::try_from(row_words).unwrap_or(usize::MAX);
    let rows = words.len() / row_words;
    for row in 0..rows {
        let last = row
            .checked_mul(row_words)
            .and_then(|at| at.checked_add(row_words))
            .and_then(|end| end.checked_sub(1));
        if let Some(last) = last.and_then(|at| words.get_mut(at)) {
            *last &= u32::try_from(low_bits_u64(32 - pad)).unwrap_or(u32::MAX);
        }
    }
}

/// Packed-storage facts exposed to view and transport consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedFacts {
    /// Exact element bit width (1..=63 unsigned, 2..=63 signed).
    pub bits: u8,
    /// Two's-complement signed elements (`iK`) when `true`.
    pub signed: bool,
    /// Elements per inner row (the last axis's extent).
    pub inner_cols: u64,
}

impl PackedFacts {
    /// Row-padded word count of one inner row (`ceil(inner_cols * bits / 32)`);
    /// `None` on overflow (no allocation of that shape can exist).
    #[must_use]
    pub fn row_words(self) -> Option<u64> {
        packed_row_words(self.inner_cols, self.bits)
    }
}

impl DenseStorage {
    /// Zero-initialized packed storage for `dims` (rank >= 1; the last axis is
    /// the inner row, zero-extent shapes hold zero words). `None` for empty
    /// dims or an unrepresentable word count.
    #[must_use]
    pub fn packed_zeros(bits: u8, signed: bool, dims: &[u64]) -> Option<Self> {
        if !packed_int_width_is_valid(bits, signed) {
            return None;
        }
        let count = radix_types::packed_tensor_word_count(dims, bits)?;
        Some(Self::PackedWords {
            bits,
            signed,
            inner_cols: *dims.last()?,
            words: vec![0; usize::try_from(count).ok()?],
        })
    }

    /// Packed storage from a whole word buffer: `words.len()` must equal
    /// `packed_tensor_word_count(dims, bits)`. Trailing row padding bits are
    /// zeroed, so the storage's padding invariant holds whatever the buffer
    /// carried (a device download or a user-supplied `list<b32>`).
    #[must_use]
    pub fn packed_from_words(
        bits: u8,
        signed: bool,
        dims: &[u64],
        mut words: Vec<u32>,
    ) -> Option<Self> {
        if !packed_int_width_is_valid(bits, signed) {
            return None;
        }
        let count = radix_types::packed_tensor_word_count(dims, bits)?;
        if u64::try_from(words.len()).ok()? != count {
            return None;
        }
        let inner_cols = *dims.last()?;
        if !words.is_empty() {
            zero_row_padding(
                &mut words,
                inner_cols,
                packed_row_words(inner_cols, bits)?,
                bits,
            );
        }
        Some(Self::PackedWords {
            bits,
            signed,
            inner_cols,
            words,
        })
    }

    /// Packed storage from a byte image: `bytes.len()` must be exactly
    /// `4 * packed_tensor_word_count(dims, bits)`, each four-byte group one
    /// 32-bit word in the selected byte order (`le` when `big_endian` is
    /// false). Padding normalization is [`Self::packed_from_words`]'s.
    #[must_use]
    pub fn packed_from_bytes(
        bits: u8,
        signed: bool,
        dims: &[u64],
        bytes: &[u8],
        big_endian: bool,
    ) -> Option<Self> {
        if !packed_int_width_is_valid(bits, signed) {
            return None;
        }
        let count = radix_types::packed_tensor_word_count(dims, bits)?;
        if bytes.len() != usize::try_from(count).ok()?.checked_mul(4)? {
            return None;
        }
        let (chunks, _) = bytes.as_chunks::<4>();
        let words = chunks
            .iter()
            .map(|chunk| {
                Some(if big_endian {
                    u32::from_be_bytes(*chunk)
                } else {
                    u32::from_le_bytes(*chunk)
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Self::packed_from_words(bits, signed, dims, words)
    }

    /// Packed storage from element values in row-major order:
    /// `values.len()` must equal the element count and every value is
    /// range-checked exactly as [`Self::set`] does; trailing padding stays
    /// zero.
    #[must_use]
    pub fn packed_from_values(
        bits: u8,
        signed: bool,
        dims: &[u64],
        values: Vec<Value>,
    ) -> Option<Self> {
        if !packed_int_width_is_valid(bits, signed) {
            return None;
        }
        let elements = dims
            .iter()
            .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))?;
        if u64::try_from(values.len()).ok()? != elements {
            return None;
        }
        let mut storage = Self::packed_zeros(bits, signed, dims)?;
        let Self::PackedWords {
            inner_cols, words, ..
        } = &mut storage
        else {
            return None;
        };
        for (index, value) in values.iter().enumerate() {
            packed_store(bits, signed, *inner_cols, words, index, value)?;
        }
        Some(storage)
    }

    /// Zero-initialized packed parameterized-float storage for `dims`.
    #[must_use]
    pub fn packed_float_zeros(format: radix_types::FloatFormat, dims: &[u64]) -> Option<Self> {
        let count = radix_types::packed_tensor_word_count(dims, format.total_bits())?;
        Some(Self::PackedFloatWords {
            format,
            inner_cols: *dims.last()?,
            words: vec![0; usize::try_from(count).ok()?],
        })
    }

    /// Packed parameterized-float storage from a whole word buffer, normalizing trailing row
    /// padding bits to zero.
    #[must_use]
    pub fn packed_float_from_words(
        format: radix_types::FloatFormat,
        dims: &[u64],
        mut words: Vec<u32>,
    ) -> Option<Self> {
        let bits = format.total_bits();
        let count = radix_types::packed_tensor_word_count(dims, bits)?;
        if u64::try_from(words.len()).ok()? != count {
            return None;
        }
        let inner_cols = *dims.last()?;
        if !words.is_empty() {
            zero_row_padding(
                &mut words,
                inner_cols,
                packed_row_words(inner_cols, bits)?,
                bits,
            );
        }
        Some(Self::PackedFloatWords {
            format,
            inner_cols,
            words,
        })
    }

    /// Packed parameterized-float storage from row-major `Value::Float` elements.
    #[must_use]
    pub fn packed_float_from_values(
        format: radix_types::FloatFormat,
        dims: &[u64],
        values: Vec<Value>,
    ) -> Option<Self> {
        let elements = dims
            .iter()
            .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))?;
        if u64::try_from(values.len()).ok()? != elements {
            return None;
        }
        let mut storage = Self::packed_float_zeros(format, dims)?;
        let Self::PackedFloatWords {
            inner_cols, words, ..
        } = &mut storage
        else {
            return None;
        };
        for (index, value) in values.iter().enumerate() {
            packed_float_store(format, *inner_cols, words, index, value)?;
        }
        Some(storage)
    }

    /// Parameterized float format of packed float storage; `None` for every other variant.
    #[must_use]
    pub fn packed_float_format(&self) -> Option<radix_types::FloatFormat> {
        match self {
            Self::PackedFloatWords { format, .. } => Some(*format),
            _ => None,
        }
    }

    /// Overwrite a half-open word range of packed storage from whole words.
    ///
    /// `words` are copied at word offset `word_start`. Returns `false`
    /// without changing any word for non-packed storage or an out-of-bounds
    /// or overflowing range; every check completes before any word changes.
    /// A valid write re-zeroes the trailing padding bits of every row the
    /// range touches, so the invariant [`Self::packed_from_words`]
    /// establishes survives a dirty device download or user-supplied words.
    #[must_use]
    pub fn packed_write_words(&mut self, word_start: usize, words: &[u32]) -> bool {
        let (bits, inner_cols, buf) = match self {
            Self::PackedWords {
                bits,
                inner_cols,
                words: buf,
                ..
            } => (*bits, *inner_cols, buf),
            Self::PackedFloatWords {
                format,
                inner_cols,
                words: buf,
            } => (format.total_bits(), *inner_cols, buf),
            _ => return false,
        };
        let Some(row_words) =
            packed_row_words(inner_cols, bits).and_then(|count| usize::try_from(count).ok())
        else {
            return false;
        };
        let Some(end) = word_start.checked_add(words.len()) else {
            return false;
        };
        if end > buf.len() {
            return false;
        }
        if words.is_empty() {
            return true;
        }
        // Publicly constructed storage may have words despite a zero-width row.
        if row_words == 0 {
            return false;
        }
        buf[word_start..end].copy_from_slice(words);
        // Rows the range touches: `[word_start / row_words, (end - 1) / row_words]`.
        // `(start / row_words) * row_words <= start` keeps the slice start in
        // bounds; the end is clamped in case direct construction left a
        // partial trailing row.
        let from = word_start / row_words * row_words;
        let to = ((end - 1) / row_words + 1)
            .checked_mul(row_words)
            .unwrap_or(buf.len())
            .min(buf.len());
        zero_row_padding(
            &mut buf[from..to],
            inner_cols,
            u64::try_from(row_words).unwrap_or(0),
            bits,
        );
        true
    }

    /// Write little-endian device bytes into a packed word range. The byte
    /// length must be a multiple of four; validation and row-padding
    /// normalization are delegated to `packed_write_words`.
    #[must_use]
    pub fn packed_write_word_bytes_le(&mut self, word_start: usize, bytes: &[u8]) -> bool {
        let chunks = bytes.chunks_exact(4);
        if !chunks.remainder().is_empty()
            || self.to_words_b32().is_none_or(|words| {
                word_start
                    .checked_add(chunks.len())
                    .is_none_or(|end| end > words.len())
            })
        {
            return false;
        }
        let words: Vec<u32> = chunks
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        self.packed_write_words(word_start, &words)
    }

    /// Packed-storage facts; `None` for every other variant.
    #[must_use]
    pub fn packed_facts(&self) -> Option<PackedFacts> {
        match self {
            Self::PackedWords {
                bits,
                signed,
                inner_cols,
                ..
            } => Some(PackedFacts {
                bits: *bits,
                signed: *signed,
                inner_cols: *inner_cols,
            }),
            Self::PackedFloatWords {
                format, inner_cols, ..
            } => Some(PackedFacts {
                bits: format.total_bits(),
                signed: format.is_signed(),
                inner_cols: *inner_cols,
            }),
            _ => None,
        }
    }

    /// Zero-copy view of the word buffer (`words.len() ==
    /// packed_tensor_word_count`); trailing row padding bits are zero by the
    /// storage invariant. `None` for every other variant.
    #[must_use]
    pub fn to_words_b32(&self) -> Option<&[u32]> {
        match self {
            Self::PackedWords { words, .. } | Self::PackedFloatWords { words, .. } => Some(words),
            _ => None,
        }
    }

    /// Word-buffer export as bytes: each 32-bit word little- or big-endian
    /// per `big_endian` (`le|be` per word, not per element). `None` for every
    /// non-packed variant.
    #[must_use]
    pub fn to_bytes_le_be(&self, big_endian: bool) -> Option<Vec<u8>> {
        let words = self.to_words_b32()?;
        let mut out = Vec::with_capacity(words.len() * 4);
        for word in words {
            let bytes = if big_endian {
                word.to_be_bytes()
            } else {
                word.to_le_bytes()
            };
            out.extend_from_slice(&bytes);
        }
        Some(out)
    }

    /// Zero-copy little-endian byte view of the word buffer for device
    /// upload; `None` for non-packed storage or on big-endian hosts (use
    /// [`Self::to_bytes_le_be`] there).
    #[must_use]
    pub fn packed_word_bytes_le(&self) -> Option<&[u8]> {
        #[cfg(target_endian = "little")]
        {
            let words = self.to_words_b32()?;
            // SAFETY: `words` is a `&[u32]` with every byte initialised and no
            // padding; the borrow is tied to `words`, which outlives the
            // returned slice.
            Some(unsafe {
                std::slice::from_raw_parts(
                    words.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(words),
                )
            })
        }
        #[cfg(not(target_endian = "little"))]
        {
            None
        }
    }

    /// Every packed element in row-major order, sign-extended for `iK`;
    /// `None` for every non-packed variant.
    #[must_use]
    pub fn to_packed_values(&self) -> Option<Vec<Value>> {
        let facts = self.packed_facts()?;
        let words = self.to_words_b32()?;
        (0..self.len())
            .map(|index| packed_element(facts.bits, facts.signed, facts.inner_cols, words, index))
            .collect::<Option<Vec<_>>>()
    }
}

#[cfg(test)]
#[path = "packed_words_test.rs"]
mod packed_words_test;

#[cfg(test)]
#[path = "complex_storage_test.rs"]
mod complex_storage_test;

#[cfg(test)]
#[path = "register_store_test.rs"]
mod register_store_test;

#[cfg(test)]
#[path = "dense_record_test.rs"]
mod dense_record_test;

#[cfg(test)]
#[path = "dense_write_le_test.rs"]
mod dense_write_le_test;

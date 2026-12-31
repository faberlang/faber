//! Physical layout facts for MIR, target-neutral on purpose.
//!
//! Ownership: this module owns the layout vocabulary ([`MirLayoutKind`] and
//! its fact structs) and the resolver that maps a `radix-types` type table
//! onto rows of it ([`MirLayoutTable`]). A target spelling that is a pure
//! function of a fact (`wgsl_ty`, `metal_ty`, `llvm_ty`) is derived here;
//! what a backend does with a fact — placement, padding, buffers — lives in
//! that backend. Genus struct field layout deliberately lives in
//! `struct_layout`: resolving fields needs the struct definitions, which a
//! bare `TypeTable` cannot see (a record element carries only its type id;
//! see [`MirDeviceViewElement::Record`]).
//!
//! Boundary: the input is a `TypeTable` (queries take a [`MirType`] whose
//! semantic id and optional carried layout id select a row); the output is
//! rows and derived spellings. Building the table allocates memory and does
//! nothing else — no diagnostics, no files, no target probes.
//!
//! Invariants and failure policy: every data type resolves through a named
//! arm of the resolver or fails loudly (the "fallthrough law": nothing
//! reaches the opaque-handle fallback silently). A type with no layout row
//! for a legitimate reason (compiler-internal types such as params, inference
//! holes and errors) simply has no row, and [`MirLayoutTable::layout_for_type`]
//! reports a missing row or missing fact by stable issue name. The fact types
//! that derive `Serialize`/`Deserialize` are wire data: their variant order
//! is state, so new variants are appended, never inserted.
//!
//! Consumers: MIR validation (`validate::type`), the WGSL/Metal/LLVM
//! emitters, device-plan construction, and lowering, which builds the table
//! once per unit after analysis (`radix-mir-lower` and the package MIR
//! driver).

use crate::{MirLayoutId, MirType};
use handroll::{FxHashMap, FxHashSet};
use radix_types::{
    BitsWidth, IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable,
};
use serde::{Deserialize, Serialize};

/// The scalar carrier a MIR value can occupy, named target-neutrally.
///
/// The machine scalars map onto a backend's type by spelling ([`Self::spelling`],
/// the `wgsl_ty`/`metal_ty`/`llvm_ty` helpers on the vector and matrix
/// layouts); `Magnus` and `D64` are policy carriers that a consumer without
/// bignum or decimal support must refuse by name. The variant order is wire
/// state — the enum serializes into MIR images — so new variants are
/// appended, never inserted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirScalarLayout {
    /// Two-state boolean; one bit of storage.
    Bool,
    /// Signed 8-bit two's-complement integer.
    I8,
    /// Signed 16-bit two's-complement integer.
    I16,
    /// Signed 32-bit two's-complement integer.
    I32,
    /// Signed 64-bit two's-complement integer.
    I64,
    /// Signed 128-bit two's-complement integer; no unsigned 128-bit carrier
    /// exists.
    I128,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// IEEE-754 binary16.
    F16,
    /// IEEE-754 bfloat16 (top 16 bits of an f32). Native on Metal (`bfloat`);
    /// fail-closed on targets without a carrier.
    Bf16,
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary64.
    F64,
    /// The unbounded `inf` integer: an opaque, heap-resident bignum with no
    /// fixed size or device layout. Appended so the serde index of every
    /// earlier variant is unchanged. Every native emitter fails closed on it
    /// and every device gate rejects it; only the MIR runner carries a value
    /// of this layout.
    Magnus,
    /// `d64`: an `i64` mantissa at scale 10^-8. Eight bytes, eight-byte
    /// aligned, like `i64`, but never an integer: arithmetic on it is decimal
    /// arithmetic. Appended so the serde index of every earlier variant is
    /// unchanged. A consumer that does not carry decimals must refuse it by
    /// name.
    D64,
    /// Unsigned 128-bit integer (`u128` / `unsigned[65..=128]` / `bits[65..=128]`).
    /// Appended so the serde index of every earlier variant is unchanged.
    U128,
    /// Fixed-width wide integer or raw-bits value above 128 bits (`129..=65535`),
    /// carried as fixed-count `[u64; ceil(W / 64)]` value limbs. Appended so the
    /// serde index of every earlier variant is unchanged.
    WideLimbs,
    /// Opaque host-only arbitrary-precision rational.
    Rational,
}

/// One physical representation fact: the carrier a type occupies. The table
/// stores the fact target-neutrally; target spellings are derived from it, not
/// stored in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirLayoutKind {
    /// A fixed-size scalar cell.
    Scalar(MirScalarLayout),
    /// An aggregate; the layout names its family and carrier.
    Aggregate(MirAggregateLayout),
    /// A tensor-shaped view over host or device storage.
    DeviceView(MirDeviceViewLayout),
    /// A by-value register vector of one scalar element.
    DeviceVector(MirDeviceVectorLayout),
    /// A by-value register matrix of one scalar element.
    DeviceMatrix(MirDeviceMatrixLayout),
    /// An atomically accessed cell of one scalar element.
    Atomic(MirAtomicLayout),
    /// Sub-byte packed quantized storage.
    PackedNumeric(MirPackedNumericLayout),
    /// A runtime-owned handle: the compiler knows only that a value exists.
    OpaqueHandle,
    /// No value (`vacuum`).
    Void,
    /// The uninhabited type (`numquam`): a place of this layout exists but
    /// can hold nothing.
    Never,
}

/// The source-level family of an aggregate, so consumers can refuse or
/// handle families by name rather than by structural guesswork.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirAggregateFamily {
    /// A growable list (`list`).
    Array,
    /// A key/value map; a `ledger` shares this family.
    Map,
    /// A braced record value.
    Record,
    /// A value set.
    Set,
    /// A tensor carried by the tensor runtime, not a laid-out view.
    TensorRuntime,
    /// An optional value.
    Option,
    /// A genus struct (a declared field record).
    Struct,
    /// A genus enum: a tagged alternative.
    Enum,
    /// A union of types.
    Union,
    /// An anonymous ordered product.
    Tuple,
    /// A fixed-capacity `list<T, magnitudo N>` row.
    BoundedArray,
    /// A bounded `ascii<N>` byte string.
    BoundedAscii,
    /// A bounded `text<N>` text string.
    BoundedString,
    /// A 4 KiB page-aligned buffer (`p1`–`p32` / `pages[N]`).
    Pages,
    /// A complex value pair (`complex<T>`, `cf32`, `cf64`).
    Complex,
    /// Ordered coordinate tuple for a computational space point (`point<S>`).
    Point,
}

/// How an aggregate's storage is carried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirAggregateCarrier {
    /// The value lives behind a runtime-owned handle; MIR only passes the
    /// handle around.
    OpaqueRuntimeHandle,
    /// The value is physically laid out (inline storage); an emitter must
    /// place it itself.
    PhysicalValue,
}

/// One aggregate's representation: family, carrier and — for the bounded
/// families only — the scalar element and compile-time capacity facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirAggregateLayout {
    /// The source-level family, for refusing or handling by name.
    pub family: MirAggregateFamily,
    /// How the aggregate's storage is carried.
    pub carrier: MirAggregateCarrier,
    /// Scalar element fact for the bounded families: `Some(U8)` for the
    /// `ascii<N>`/`text<N>` byte storage; `Some(s)` when the `T` of
    /// `BoundedArray<T, N>` is itself scalar. `None` for every other family.
    pub element: Option<MirScalarLayout>,
    /// Compile-time capacity for the bounded families — `element × capacity`
    /// storage cells, plus the runtime length member on the byte families.
    /// `None` for every other family.
    pub capacity: Option<u64>,
}

/// Element of a device view: a scalar cell, one packed vector per cell
/// (`tensor<vector<f32, size 3>, [H, W]>` occupies 12 bytes per cell), or a
/// genus record per cell. Vector storage uses `width × lane bytes` with the
/// lane's natural alignment; register ABI alignment is a separate fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirDeviceViewElement {
    /// One scalar cell per element.
    Scalar(MirScalarLayout),
    /// One packed vector cell; storage is `width × lane bytes` and naturally
    /// aligned to the lane size, independent of register ABI alignment.
    Vector(MirDeviceVectorLayout),
    /// The element is a genus record; its byte size, alignment and field
    /// offsets come only from `resolve_struct_layout`. Device byte order is
    /// little-endian. The layout table is built from the `TypeTable` alone and
    /// cannot see struct fields, so the variant carries the element type id and
    /// consumers resolve it with the validation context.
    Record(TypeId),
    /// A non-native fixed-width integer element (`tensor<uK|iK, …>`,
    /// `u1`–`u63`/`i2`–`i63` excluding `{8, 16, 32}`): sub-word bit-packed
    /// storage, contiguous LSB-first 32-bit words row-padded to whole words
    /// (`radix_types::packed_tensor_word_count`). The scalar carrier such an
    /// element widens to is [`non_native_int_carrier`]; the exact K-bit store
    /// policy is enforced at lowering/runtime, not by this fact. Appended at
    /// the end so the serde index of every earlier variant is unchanged
    /// (prior work Phase 2 wave 1).
    PackedInt {
        /// Exact element bit width (1..=63).
        bits: u8,
        /// Two's-complement signed elements (`iK`) when `true`.
        signed: bool,
    },
}

impl MirDeviceViewElement {
    /// The scalar element, or `None` for a vector, record, or packed-integer
    /// element (a packed element is not one scalar cell per element).
    #[must_use]
    pub fn scalar(self) -> Option<MirScalarLayout> {
        match self {
            Self::Scalar(scalar) => Some(scalar),
            Self::Vector(_) | Self::Record(_) | Self::PackedInt { .. } => None,
        }
    }
}

impl From<MirScalarLayout> for MirDeviceViewElement {
    fn from(scalar: MirScalarLayout) -> Self {
        Self::Scalar(scalar)
    }
}

/// The physical facts of one tensor-shaped view: what an element is, the
/// rank, and how the cells sit in storage. Built by the layout resolver for
/// `tensor`, `sparsa` and `bytes<N>` types, and by consumers through the
/// constructors below (device plans bind their own device-side views).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirDeviceViewLayout {
    /// What one element of the view is.
    pub element: MirDeviceViewElement,
    /// Number of axes.
    pub rank: u8,
    /// The backing store the view reads.
    pub storage: MirTensorStorageLayout,
    /// Which side of the host/device boundary the storage lives on.
    pub locus: MirTensorLocusLayout,
    /// A whole materialized tensor or an axis-0 slice.
    pub view: MirTensorViewLayout,
    /// Elements between the base of the backing store and the view's first
    /// cell.
    pub offset_elements: u64,
    /// Whether the cells sit densely; `false` only for a strided axis-0
    /// slice.
    pub contiguous: bool,
    /// Row-major (C) element order — the only order produced today.
    pub row_major: bool,
    /// The stride fact; dense row-major rows need no per-axis stride.
    pub stride: MirTensorStrideLayout,
    /// Static element count when the view's extent is a compile-time bound.
    /// `None` for tensor views (runtime extent) — `bytes<N>` sets it to `N`.
    pub length: Option<u64>,
}

/// Static element-addressing facts for a tensor view. This is a lowering
/// building block; it is not attached to MIR values or a wire format yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirStridedView {
    dims: Vec<u64>,
    strides: Vec<u64>,
    offset: u64,
}

impl MirStridedView {
    /// Construct row-major element strides for a statically shaped backing store.
    /// Refuses shapes whose strides cannot be represented in `u64`.
    #[must_use]
    pub fn contiguous(dims: Vec<u64>, offset: u64) -> Option<Self> {
        let mut strides = vec![0; dims.len()];
        let mut stride = 1u64;
        for axis in (0..dims.len()).rev() {
            strides[axis] = stride;
            if axis > 0 {
                stride = stride.checked_mul(dims[axis])?;
            }
        }
        Some(Self {
            dims,
            strides,
            offset,
        })
    }

    /// Construct a row-major backing view and apply an already resolved axis map.
    #[must_use]
    pub fn resolved_permute(
        source_dims: Vec<u64>,
        permutation: &crate::MirTensorPermute,
        offset: u64,
    ) -> Option<Self> {
        Self::contiguous(source_dims, offset)?.permute(permutation)
    }

    /// Construct a view when shape and element-stride ranks agree.
    #[must_use]
    pub fn new(dims: Vec<u64>, strides: Vec<u64>, offset: u64) -> Option<Self> {
        (dims.len() == strides.len()).then_some(Self {
            dims,
            strides,
            offset,
        })
    }

    /// Logical extents in view-axis order.
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Element strides in view-axis order.
    #[must_use]
    pub fn strides(&self) -> &[u64] {
        &self.strides
    }

    /// Base offset in elements from the backing store.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Reorder logical axes without changing the backing storage or offset.
    #[must_use]
    pub fn permute(&self, permutation: &crate::MirTensorPermute) -> Option<Self> {
        if permutation.rank() != self.dims.len() {
            return None;
        }
        let axes = permutation.as_slice();
        Some(Self {
            dims: axes.iter().map(|&axis| self.dims[axis as usize]).collect(),
            strides: axes
                .iter()
                .map(|&axis| self.strides[axis as usize])
                .collect(),
            offset: self.offset,
        })
    }

    /// Map a row-major logical element index to its backing-store offset.
    /// Returns `None` for an empty view, an out-of-range index, or overflow.
    #[must_use]
    pub fn linear_element_offset(&self, mut index: u64) -> Option<u64> {
        let mut offset = self.offset;
        for (&dim, &stride) in self.dims.iter().zip(&self.strides).rev() {
            if dim == 0 {
                return None;
            }
            let coordinate = index % dim;
            index /= dim;
            offset = offset.checked_add(coordinate.checked_mul(stride)?)?;
        }
        (index == 0).then_some(offset)
    }

    /// Return the element offset for an in-bounds logical coordinate, refusing
    /// rank mismatches, out-of-bounds coordinates, and arithmetic overflow.
    #[must_use]
    pub fn element_offset(&self, indices: &[u64]) -> Option<u64> {
        if indices.len() != self.dims.len() {
            return None;
        }
        indices.iter().zip(&self.dims).zip(&self.strides).try_fold(
            self.offset,
            |offset, ((&index, &dim), &stride)| {
                if index >= dim {
                    return None;
                }
                offset.checked_add(index.checked_mul(stride)?)
            },
        )
    }
}

/// The backing store a view reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirTensorStorageLayout {
    /// Storage owned by the host (a runner value staged around a device
    /// launch).
    HostOwned,
    /// A device-resident buffer, named by handle.
    DeviceHandle,
    /// Sparse backing store (`sparsa` values) — a layout fact only; every
    /// kernel admission surface rejects it by name, fail-closed.
    Sparse,
}

/// Which side of the host/device boundary a view's storage lives on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirTensorLocusLayout {
    /// Host memory.
    Host,
    /// Device memory.
    Device,
}

/// Whether a view is a whole tensor or a slice of one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirTensorViewLayout {
    /// A whole, materialized tensor.
    Materialized,
    /// A slice along axis 0 (rows of the base).
    Axis0View,
}

/// The stride fact a view carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirTensorStrideLayout {
    /// Dense row-major storage; no explicit stride needed.
    RowMajor,
    /// Slice rows `stride_elements` apart.
    Axis0 { stride_elements: u64 },
    /// No stride fact; nothing constructs it today.
    Unknown,
}

/// A by-value register vector: `width` lanes of one scalar element.
/// `align` is register-ABI alignment only; it does not describe storage
/// buffers, whose packed size and alignment are exposed separately below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirDeviceVectorLayout {
    /// The lane type.
    pub element: MirScalarLayout,
    /// Lane count.
    pub width: u8,
    /// Register ABI alignment in bytes (16 for width three); storage consumers
    /// must use [`Self::storage_bytes`] and [`Self::storage_align`].
    pub align: u8,
}

impl MirDeviceVectorLayout {
    /// Packed storage size in bytes (`width × lane bytes`); an `f32×3` cell
    /// occupies 12 bytes even though its register alignment is 16.
    #[must_use]
    pub fn storage_bytes(self) -> u16 {
        u16::from(self.width) * u16::from(self.storage_align())
    }

    /// Natural lane alignment in bytes for packed storage, distinct from the
    /// register-only [`Self::align`].
    #[must_use]
    pub fn storage_align(self) -> u8 {
        match self.element {
            MirScalarLayout::Bool | MirScalarLayout::I8 | MirScalarLayout::U8 => 1,
            MirScalarLayout::I16
            | MirScalarLayout::U16
            | MirScalarLayout::F16
            | MirScalarLayout::Bf16 => 2,
            MirScalarLayout::I32 | MirScalarLayout::U32 | MirScalarLayout::F32 => 4,
            MirScalarLayout::I64
            | MirScalarLayout::U64
            | MirScalarLayout::F64
            | MirScalarLayout::D64 => 8,
            MirScalarLayout::I128 | MirScalarLayout::U128 => 16,
            MirScalarLayout::Magnus | MirScalarLayout::WideLimbs | MirScalarLayout::Rational => 0,
        }
    }
}

/// A by-value register matrix: `rows` × `columns` cells of one scalar
/// element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirDeviceMatrixLayout {
    /// The cell type.
    pub element: MirScalarLayout,
    /// Row count.
    pub rows: u8,
    /// Column count; WGSL spells the type `mat<columns>x<rows><element>`
    /// (column-major).
    pub columns: u8,
    /// Alignment in bytes: a row is a vector, so alignment follows the row
    /// count the way a vector's alignment follows its width.
    pub align: u8,
}

/// An atomically accessed cell of one scalar element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirAtomicLayout {
    /// The cell type; atomic accesses act on whole cells.
    pub element: MirScalarLayout,
}

/// The quantization format of packed sub-byte storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirPackedNumericFormat {
    /// Unsigned 4-bit "toy" quantization with per-block scale and zero
    /// point.
    ToyU4,
}

/// How sub-byte values sit inside one byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirPackedBitOrder {
    /// The first value of a byte occupies its low bits.
    LowNibbleFirst,
}

/// Facts of one packed numeric storage: what is stored, how densely, and the
/// block-level dequantization parameters. Packed storage is admitted for
/// transport and refused for execution through
/// [`Self::unsupported_execution_issue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirPackedNumericLayout {
    /// The quantization format.
    pub format: MirPackedNumericFormat,
    /// Bits per stored value.
    pub packed_element_width_bits: u8,
    /// Values sharing one byte.
    pub values_per_byte: u8,
    /// Values per dequantization block (the scale/zero-point granularity).
    pub block_values: u16,
    /// Order of values inside a byte.
    pub bit_order: MirPackedBitOrder,
    /// The scalar layout a dequantized value widens to.
    pub widened_element: MirScalarLayout,
    /// Whether each block carries a scale factor.
    pub has_scale: bool,
    /// Whether each block carries a zero point.
    pub has_zero_point: bool,
}

impl MirPackedNumericLayout {
    /// The toy U4 layout: 4-bit values, two per byte, eight per block,
    /// dequantized to `f32` with a per-block scale and zero point.
    #[must_use]
    pub const fn toy_u4() -> Self {
        Self {
            format: MirPackedNumericFormat::ToyU4,
            packed_element_width_bits: 4,
            values_per_byte: 2,
            block_values: 8,
            bit_order: MirPackedBitOrder::LowNibbleFirst,
            widened_element: MirScalarLayout::F32,
            has_scale: true,
            has_zero_point: true,
        }
    }

    /// The stable issue name every execution surface uses to refuse this
    /// format: validation, the kernel ABI and the target emitters all decline
    /// packed execution through this one string.
    #[must_use]
    pub const fn unsupported_execution_issue(self) -> &'static str {
        match self.format {
            MirPackedNumericFormat::ToyU4 => "mir_packed_numeric_toy_u4_execution_unsupported",
        }
    }
}

impl MirDeviceVectorLayout {
    /// The WGSL value type, `vec<width><element>` spelled like `vec4<f32>`.
    ///
    /// # Errors
    /// Names the element when WGSL has no lane type for it: narrow integers
    /// share `i32`/`u32`, and f16, bf16, f64, i128, u64, `magnus` and `d64`
    /// lanes are refused.
    pub fn wgsl_ty(self) -> Result<String, String> {
        let elem = wgsl_element_ty(self.element)?;
        Ok(format!("vec{}<{elem}>", self.width))
    }

    /// The MSL value type `<element><width>` (`float4`).
    ///
    /// # Errors
    /// Names the element when MSL has no lane type for it (f16, bf16, f64,
    /// i128, u64, `magnus`, `d64`).
    pub fn metal_ty(self) -> Result<String, String> {
        let elem = metal_vector_element_ty(self.element)?;
        Ok(format!("{elem}{}", self.width))
    }

    /// The LLVM IR vector type `<width x element>`.
    ///
    /// # Errors
    /// Names the element when LLVM has no scalar type string for it (f16,
    /// bf16, i128, `magnus`, `d64`).
    pub fn llvm_ty(self) -> Result<String, String> {
        let elem = llvm_element_ty(self.element)?;
        Ok(format!("<{} x {elem}>", self.width))
    }
}

impl MirDeviceMatrixLayout {
    /// WGSL matrix types are `mat<columns>x<rows><element>` (column-major).
    ///
    /// # Errors
    /// Names the element when WGSL admits no matrix of it: only `f32` cells
    /// form a WGSL matrix today.
    pub fn wgsl_ty(self) -> Result<String, String> {
        let elem = wgsl_matrix_element_ty(self.element)?;
        Ok(format!("mat{}x{}<{elem}>", self.columns, self.rows))
    }
}

// WGSL has no 8/16-bit scalar lane types: narrow integers share i32/u32 and
// only f32 (and bool) form value vectors.
fn wgsl_element_ty(element: MirScalarLayout) -> Result<&'static str, String> {
    match element {
        MirScalarLayout::Bool => Ok("bool"),
        MirScalarLayout::I8 | MirScalarLayout::I16 | MirScalarLayout::I32 => Ok("i32"),
        MirScalarLayout::U8 | MirScalarLayout::U16 | MirScalarLayout::U32 => Ok("u32"),
        MirScalarLayout::F32 => Ok("f32"),
        other => Err(format!("kernel vector element {}", other.spelling())),
    }
}

fn wgsl_matrix_element_ty(element: MirScalarLayout) -> Result<&'static str, String> {
    match element {
        MirScalarLayout::F32 => Ok("f32"),
        other => Err(format!("kernel matrix element {}", other.spelling())),
    }
}

fn metal_vector_element_ty(element: MirScalarLayout) -> Result<&'static str, String> {
    // MSL vector values use their actual lane storage width. `metal_element_ty`
    // intentionally widens narrow scalar buffer elements to int/uint, which
    // is not valid for a packed by-value vector ABI.
    match element {
        MirScalarLayout::Bool => Ok("bool"),
        MirScalarLayout::I8 => Ok("char"),
        MirScalarLayout::U8 => Ok("uchar"),
        MirScalarLayout::I16 => Ok("short"),
        MirScalarLayout::U16 => Ok("ushort"),
        MirScalarLayout::I32 => Ok("int"),
        MirScalarLayout::U32 => Ok("uint"),
        MirScalarLayout::F32 => Ok("float"),
        other => Err(format!("kernel vector element {}", other.spelling())),
    }
}

// LLVM scalar type strings for vector lanes; i128 and the sub-32-bit floats
// have no lane spelling here.
fn llvm_element_ty(element: MirScalarLayout) -> Result<&'static str, String> {
    match element {
        MirScalarLayout::Bool => Ok("i1"),
        MirScalarLayout::I8 | MirScalarLayout::U8 => Ok("i8"),
        MirScalarLayout::I16 | MirScalarLayout::U16 => Ok("i16"),
        MirScalarLayout::I32 | MirScalarLayout::U32 => Ok("i32"),
        MirScalarLayout::I64 | MirScalarLayout::U64 => Ok("i64"),
        MirScalarLayout::F32 => Ok("float"),
        MirScalarLayout::F64 => Ok("double"),
        other => Err(format!("kernel vector element {}", other.spelling())),
    }
}

/// One row of the layout table: a kind plus its size and alignment in bits,
/// when the kind has a fixed size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirLayout {
    /// Table-local row id; dense by construction (see
    /// [`MirLayoutTable::layout`]).
    pub id: MirLayoutId,
    /// The representation fact this row records.
    pub kind: MirLayoutKind,
    /// Storage size in bits; `None` for kinds without a fixed size (heap
    /// bignums, aggregates, views, handles, packed storage).
    pub size_bits: Option<u16>,
    /// Alignment in bits; `None` exactly when `size_bits` is, and equal to
    /// the size for every scalar today.
    pub align_bits: Option<u16>,
}

/// A layout refusal. Consumers identify the failure by `issue` plus the
/// named `args`, never by the prose `message`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirLayoutError {
    /// Human-readable text; for display only, never matched.
    pub message: String,
    /// Stable issue code: `mir_layout_missing_type_fact` or
    /// `mir_layout_missing_row`.
    pub issue: &'static str,
    /// The layout row that is missing, when the refusal is about a row.
    pub id: Option<MirLayoutId>,
    /// The semantic type that has no layout, when known.
    pub ty: Option<TypeId>,
    /// Named facts behind the message (`reason`, `width`, ...); consumers
    /// identify the failure by `issue` and these, never by the prose.
    pub args: LayoutFacts,
}

/// Named facts behind a layout refusal (`reason`, `width`, ...).
pub type LayoutFacts = Vec<(&'static str, String)>;

/// Resolution of one `Type` variant under the layout resolver.
///
/// Distinct from `Option<MirLayoutKind>` so an unmapped sized numeric is a
/// *loud* missing fact (the fallthrough law) instead of a silent no-row.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LayoutResolution {
    Resolved(MirLayoutKind),
    /// Compiler-internal type — no layout row and no error (`Param`, `Infer`,
    /// holes, `Error`).
    NoLayout,
    /// A type that fails the layout resolver loudly; the message names the
    /// offending family/width.
    MissingFact(String, LayoutFacts),
}

impl LayoutResolution {
    /// Continue with a resolved kind; `NoLayout` / `MissingFact` propagate.
    fn then(self, f: impl FnOnce(MirLayoutKind) -> LayoutResolution) -> LayoutResolution {
        match self {
            LayoutResolution::Resolved(kind) => f(kind),
            other => other,
        }
    }
}

/// The per-program table of layout rows, keyed by semantic type.
///
/// Lowering builds one table per unit from the analyzed type arena
/// ([`Self::from_types`]); consumers read it and never rebuild it. Rows are
/// append-only: ids are positions in the row vector, so a row id from another
/// table must not be looked up here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirLayoutTable {
    /// Layout rows in id order; a row id is its index here.
    layouts: Vec<MirLayout>,
    /// Semantic type to row; the last bind wins when a type is bound twice.
    by_type: FxHashMap<TypeId, MirLayoutId>,
    /// Named missing-fact rows (fallthrough law): an unmapped sized numeric
    /// records its width-named message here instead of a silent no-row, so
    /// resolving it fails loudly with `mir_layout_missing_type_fact`.
    missing_facts: FxHashMap<TypeId, (String, LayoutFacts)>,
}

#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirLayoutSnapshot {
    kinds: Vec<MirLayoutKind>,
    by_type: FxHashMap<TypeId, MirLayoutId>,
}

impl MirLayoutTable {
    #[doc(hidden)]
    pub fn snapshot(&self) -> MirLayoutSnapshot {
        MirLayoutSnapshot {
            kinds: self.layouts.iter().map(|row| row.kind).collect(),
            by_type: self.by_type.clone(),
        }
    }

    #[doc(hidden)]
    pub fn from_snapshot(types: &TypeTable, snapshot: MirLayoutSnapshot) -> Result<Self, String> {
        if snapshot.by_type.iter().any(|(ty, id)| {
            ty.0 as usize >= types.type_count() || id.0 as usize >= snapshot.kinds.len()
        }) {
            return Err("invalid layout binding".into());
        }
        let mut table = Self::from_types(types);
        table.layouts.clear();
        for kind in snapshot.kinds {
            table.insert_layout(kind);
        }
        table.by_type = snapshot.by_type;
        if table.invalid_type_reference(types.type_count()).is_some() {
            return Err("invalid layout type reference".into());
        }
        Ok(table)
    }

    #[doc(hidden)]
    pub fn layout_count(&self) -> usize {
        self.layouts.len()
    }

    // Layouts can be supplied independently of the type arena. Check every stored
    // type handle before a decoded document is allowed to use that context.
    #[doc(hidden)]
    pub fn invalid_type_reference(&self, type_count: usize) -> Option<TypeId> {
        self.by_type
            .keys()
            .chain(self.missing_facts.keys())
            .copied()
            .chain(self.layouts.iter().filter_map(|row| match row.kind {
                MirLayoutKind::DeviceView(MirDeviceViewLayout {
                    element: MirDeviceViewElement::Record(id),
                    ..
                }) => Some(id),
                _ => None,
            }))
            .filter(|id| id.0 as usize >= type_count)
            .min_by_key(|id| id.0)
    }

    /// Resolve a layout row for every type in the arena.
    ///
    /// Types that legitimately have no layout (compiler-internal types such
    /// as params, inference holes and errors) get no row; alias cycles
    /// resolve to no row as well. A sized numeric with no named arm records a
    /// loud missing fact instead, so a later query fails with the family and
    /// width named rather than a bare "no row".
    #[must_use]
    pub fn from_types(types: &TypeTable) -> Self {
        let mut table = Self::default();
        let mut memo = FxHashMap::default();
        let mut visiting = FxHashSet::default();
        for index in 0..types.type_count() {
            // TypeId is a u32 arena index by design (radix-types::types).
            #[expect(
                clippy::cast_possible_truncation,
                reason = "TypeId is a u32 arena index by design"
            )]
            let ty = TypeId(index as u32);
            match layout_kind_for_type(types, ty, &mut memo, &mut visiting) {
                LayoutResolution::Resolved(kind) => {
                    table.set_type_layout(ty, kind);
                }
                LayoutResolution::MissingFact(message, args) => {
                    table.missing_facts.insert(ty, (message, args));
                }
                LayoutResolution::NoLayout => {}
            }
        }
        table
    }

    /// The layout row for `ty`. A `MirType` carrying its own layout id uses
    /// that id first; otherwise the semantic id is looked up in the table.
    ///
    /// # Errors
    /// `mir_layout_missing_type_fact` when the semantic type has no row — a
    /// recorded missing fact names the offending family and width, anything
    /// else reports `no_layout_fact` — or `mir_layout_missing_row` when the
    /// mapped row id is not a row of this table.
    pub fn layout_for_type(&self, ty: MirType) -> Result<&MirLayout, MirLayoutError> {
        let semantic = ty.semantic_id();
        let id = ty
            .layout_id()
            .or_else(|| self.by_type.get(&semantic).copied())
            .ok_or_else(|| match self.missing_facts.get(&semantic) {
                // Fallthrough law: a named missing fact (an unmapped sized
                // numeric) is loud, with the family/width named in the message.
                Some((message, args)) => MirLayoutError {
                    message: message.clone(),
                    issue: "mir_layout_missing_type_fact",
                    id: None,
                    ty: Some(semantic),
                    args: args.clone(),
                },
                None => MirLayoutError {
                    message: format!("missing layout fact for ty#{}", semantic.0),
                    issue: "mir_layout_missing_type_fact",
                    id: None,
                    ty: Some(semantic),
                    args: vec![("reason", "no_layout_fact".to_owned())],
                },
            })?;
        self.layout(id).ok_or_else(|| MirLayoutError {
            message: format!("missing layout row #{}", id.0),
            issue: "mir_layout_missing_row",
            id: Some(id),
            ty: None,
            args: vec![("reason", "no_layout_row".to_owned())],
        })
    }

    /// The row a semantic type maps to, ignoring any layout id carried on a
    /// [`MirType`]. `None` when the type has no row in this table.
    #[must_use]
    pub fn layout_id_for_semantic_type(&self, ty: TypeId) -> Option<MirLayoutId> {
        self.by_type.get(&ty).copied()
    }

    /// The row with this id. Ids are dense positions, so `None` means the id
    /// was minted by another table or never minted at all.
    #[must_use]
    pub fn layout(&self, id: MirLayoutId) -> Option<&MirLayout> {
        self.layouts.get(id.0 as usize)
    }

    /// Append a row for `kind` without binding any type to it.
    pub fn insert_layout(&mut self, kind: MirLayoutKind) -> MirLayoutId {
        self.insert_layout_row(kind)
    }

    /// Append a row for `kind` and bind `ty` to it. Binding a type again
    /// replaces its mapping; the old row stays in the table.
    pub fn set_type_layout(&mut self, ty: TypeId, kind: MirLayoutKind) -> MirLayoutId {
        let id = self.insert_layout_row(kind);
        self.by_type.insert(ty, id);
        id
    }

    /// Append one row with size and alignment derived from the kind.
    fn insert_layout_row(&mut self, kind: MirLayoutKind) -> MirLayoutId {
        // MirLayoutId is a u32 backend handle by design; rows derive from the u32-bounded type arena.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirLayoutId is a u32 handle by design; row count derives from the u32-bounded type arena"
        )]
        let id = MirLayoutId(self.layouts.len() as u32);
        self.layouts.push(MirLayout {
            id,
            kind,
            size_bits: kind.size_bits(),
            align_bits: kind.align_bits(),
        });
        id
    }
}

impl MirLayoutKind {
    /// The scalar carrier of a fixed-size kind, or `None` for the unsized
    /// kinds: `Magnus` and `Rational` are heap carriers, aggregates/views/vectors/matrices and
    /// opaque handles have no fixed size, packed numerics are not a scalar,
    /// and void/never carry no value.
    fn fixed_scalar(self) -> Option<MirScalarLayout> {
        match self {
            Self::Scalar(
                MirScalarLayout::Magnus | MirScalarLayout::WideLimbs | MirScalarLayout::Rational,
            )
            | Self::Aggregate(_)
            | Self::DeviceView(_)
            | Self::DeviceVector(_)
            | Self::DeviceMatrix(_)
            | Self::OpaqueHandle
            | Self::PackedNumeric(_)
            | Self::Void
            | Self::Never => None,
            Self::Scalar(scalar) => Some(scalar),
            Self::Atomic(atomic) => Some(atomic.element),
        }
    }

    /// Storage size in bits for fixed scalar kinds; `None` for every other
    /// kind (see [`Self::fixed_scalar`]).
    fn size_bits(self) -> Option<u16> {
        self.fixed_scalar().map(MirScalarLayout::size_bits)
    }

    /// Alignment in bits; equal to the size for every scalar kind.
    fn align_bits(self) -> Option<u16> {
        self.fixed_scalar().map(MirScalarLayout::align_bits)
    }
}

impl MirScalarLayout {
    /// The target-neutral spelling used in diagnostics and type text
    /// (`i32`, `f32`, `magnus`, ...).
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::I128 => "i128",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Magnus => "magnus",
            Self::D64 => "d64",
            Self::U128 => "u128",
            Self::WideLimbs => "wide_limbs",
            Self::Rational => "rational",
        }
    }

    /// Storage size in bits. `Magnus`, `Rational` and `WideLimbs` report 0, not a native
    /// scalar width, so a device consumer can never mistake them for a fixed
    /// device register element: every device and native gate rejects them
    /// before reading this, and `MirLayoutKind::size_bits` is `None` for them.
    #[must_use]
    pub fn size_bits(self) -> u16 {
        match self {
            Self::Bool => 1,
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 | Self::D64 => 64,
            Self::I128 | Self::U128 => 128,
            // Unsized heap carrier or multi-limb wide carrier: no single scalar register size.
            Self::Magnus | Self::WideLimbs | Self::Rational => 0,
        }
    }

    /// Alignment in bits; equal to the size — no scalar kind needs padding
    /// inside itself.
    #[must_use]
    pub fn align_bits(self) -> u16 {
        self.size_bits()
    }

    /// A fixed-width integer carrier. `Bool`, the floats, the `Magnus`
    /// bignum, `Rational`, `WideLimbs` and the `D64` decimal cell are not sized scalar integers.
    #[must_use]
    pub fn is_integer(self) -> bool {
        self.integer_bits().is_some()
    }

    /// A signed fixed-width native scalar integer.
    #[must_use]
    pub fn is_signed_integer(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128
        )
    }

    /// An unsigned fixed-width native scalar integer.
    #[must_use]
    pub fn is_unsigned_integer(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::U128
        )
    }

    /// An IEEE float layout (bf16 included); `d64` is a decimal layout, not
    /// a float one.
    #[must_use]
    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }

    /// Bit width when a fixed-width native scalar integer; `None` for bool, the floats,
    /// `Magnus`, `Rational`, `WideLimbs`, and `D64`.
    #[must_use]
    pub fn integer_bits(self) -> Option<u16> {
        match self {
            Self::I8 | Self::U8 => Some(8),
            Self::I16 | Self::U16 => Some(16),
            Self::I32 | Self::U32 => Some(32),
            Self::I64 | Self::U64 => Some(64),
            Self::I128 | Self::U128 => Some(128),
            // `Magnus` and `WideLimbs` are not native single-register integers.
            Self::Bool
            | Self::F16
            | Self::Bf16
            | Self::F32
            | Self::F64
            | Self::Magnus
            | Self::D64
            | Self::WideLimbs
            | Self::Rational => None,
        }
    }

    /// Whether a value of layout `source` can be re-stored as `self` without
    /// loss: `self` has at least as many bits, and either the same signedness
    /// or a strictly wider signed target for an unsigned source (u8 → i16 is
    /// lossless, u8 → i8 is not).
    #[must_use]
    pub fn represents_integer(self, source: Self) -> bool {
        let Some(target_bits) = self.integer_bits() else {
            return false;
        };
        let Some(source_bits) = source.integer_bits() else {
            return false;
        };
        target_bits >= source_bits
            && (self.is_signed_integer() == source.is_signed_integer()
                || (self.is_signed_integer() && target_bits > source_bits))
    }
}

/// Resolve one arena type to a layout resolution, memoized across the walk.
///
/// `visiting` is path-local alias-cycle protection: a type met twice on one
/// path resolves to `NoLayout` for the cycle's members, and the entry is
/// removed after the recursive walk so a diamond (two paths reaching the
/// same type) still memoizes the real answer.
fn layout_kind_for_type(
    types: &TypeTable,
    ty: TypeId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    if let Some(cached) = memo.get(&ty) {
        return cached.clone();
    }
    // Alias-cycle guard: path-local membership; remove after the recursive walk.
    if !visiting.insert(ty) {
        memo.insert(ty, LayoutResolution::NoLayout);
        return LayoutResolution::NoLayout;
    }
    let kind = match types.get(ty) {
        Type::Primitive(Primitive::Bool) => {
            LayoutResolution::Resolved(MirLayoutKind::Scalar(MirScalarLayout::Bool))
        }
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            LayoutResolution::Resolved(MirLayoutKind::Scalar(MirScalarLayout::I64))
        }
        Type::Primitive(Primitive::Unsigned) => {
            LayoutResolution::Resolved(MirLayoutKind::Scalar(MirScalarLayout::U64))
        }
        Type::Primitive(Primitive::Float) => {
            LayoutResolution::Resolved(MirLayoutKind::Scalar(MirScalarLayout::F64))
        }
        Type::Primitive(Primitive::Decimal) => {
            LayoutResolution::Resolved(MirLayoutKind::Scalar(MirScalarLayout::D64))
        }
        // Fallthrough law: every sized-numeric combination resolves through a
        // named arm or errors loudly; nothing reaches `OpaqueHandle` silently.
        Type::SizedNumeric(prim, width) => sized_numeric_layout(*prim, *width),
        // A ranged integer is stored in its width; the range is a store rule.
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => int_layout(*width),
        // A bN is an unsigned N-bit scalar with the size and alignment of uN.
        Type::Bits(width) => bits_layout(*width),
        // A policy-float cell has the layout of the bare float of its width;
        // the policy only matters where a value is stored.
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => {
            sized_numeric_layout(Primitive::Float, *width)
        }
        Type::Rational => {
            LayoutResolution::Resolved(MirLayoutKind::Scalar(MirScalarLayout::Rational))
        }
        Type::TensorEdgePolicy(_) => LayoutResolution::MissingFact(
            "tensor edge-policy marker has no runtime layout".to_owned(),
            vec![("reason", "edge_policy_marker_no_layout".to_owned())],
        ),
        Type::Primitive(Primitive::Void) => LayoutResolution::Resolved(MirLayoutKind::Void),
        Type::Primitive(Primitive::Never) => LayoutResolution::Resolved(MirLayoutKind::Never),
        Type::Alias(_, target) => layout_kind_for_type(types, *target, memo, visiting),
        Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error
        | Type::Intersection(_) => LayoutResolution::NoLayout,
        Type::Array(_) => LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Array)),
        // A length range is a store rule over a heap list: the carrier is the
        // plain array, and the range is checked where the list is stored.
        Type::RangedArray { .. } => {
            LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Array))
        }
        // A ledger is a map underneath; any ledger-specific carrier lands
        // with the ledger operations, not the layout table.
        Type::Map(_, _) | Type::Ledger(_, _) => {
            LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Map))
        }
        Type::Record(_) => {
            LayoutResolution::Resolved(physical_aggregate(MirAggregateFamily::Record))
        }
        Type::Complex(_) => {
            LayoutResolution::Resolved(physical_aggregate(MirAggregateFamily::Complex))
        }
        Type::Set(_) => LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Set)),
        Type::Tensor(element, shape) => tensor_layout_kind(types, *element, *shape, memo, visiting),
        Type::Sparse(element, figura) => {
            sparsa_layout_kind(types, *element, *figura, memo, visiting)
        }
        Type::Vector(element, width) => vector_layout_kind(types, *element, *width, memo, visiting),
        Type::Matrix(element, shape) => matrix_layout_kind(types, *element, *shape, memo, visiting),
        Type::Atomic(element) => atomic_layout_kind(types, *element, memo, visiting),
        Type::BoundedBytes { capacity } => bounded_bytes_layout_kind(types, *capacity),
        Type::BoundedArray { element, capacity } => {
            bounded_array_layout_kind(types, *element, *capacity, memo, visiting)
        }
        Type::BoundedString { capacity } => {
            bounded_text_layout_kind(MirAggregateFamily::BoundedString, types, *capacity)
        }
        Type::BoundedAscii { capacity } => {
            bounded_text_layout_kind(MirAggregateFamily::BoundedAscii, types, *capacity)
        }
        Type::Pages { count } => pages_layout_kind(types, *count),
        Type::Option(_) => LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Option)),
        Type::Struct(_) => {
            LayoutResolution::Resolved(physical_aggregate(MirAggregateFamily::Struct))
        }
        Type::Enum(_) => LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Enum)),
        Type::Union(_) => LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::Union)),
        Type::Tuple(_) => LayoutResolution::Resolved(physical_aggregate(MirAggregateFamily::Tuple)),
        Type::Applied(base, _) => match types.get(*base) {
            Type::Struct(_) => {
                LayoutResolution::Resolved(physical_aggregate(MirAggregateFamily::Struct))
            }
            _ => LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle),
        },
        Type::Primitive(
            Primitive::Ascii
            | Primitive::String
            | Primitive::None
            | Primitive::Unknown
            | Primitive::Bytes
            | Primitive::Regex
            | Primitive::Match
            | Primitive::Json
            | Primitive::Value
            | Primitive::Instant,
        )
        | Type::SizedInstant(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::AsyncCursor(_, _)
        | Type::Cursor(_)
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::Range(..)
        | Type::Ref(_, _)
        | Type::Interface(_)
        | Type::Func(_)
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Space(_) => LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle),
        Type::Point(_) => LayoutResolution::Resolved(physical_aggregate(MirAggregateFamily::Point)),
        Type::Field { .. } => LayoutResolution::NoLayout,
    };
    visiting.remove(&ty);
    memo.insert(ty, kind.clone());
    kind
}

/// An `atomic<T>` whose element is an admissible atomic cell resolves to an
/// atomic layout of that element; every other element leaves the value an
/// opaque handle rather than guessing a cell the runtime could not honor.
fn atomic_layout_kind(
    types: &TypeTable,
    element_ty: TypeId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    if !radix_types::is_atomic_element_type(types, element_ty) {
        return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
    }
    layout_kind_for_type(types, element_ty, memo, visiting).then(|element_layout| {
        let MirLayoutKind::Scalar(scalar_element) = element_layout else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        LayoutResolution::Resolved(MirLayoutKind::Atomic(MirAtomicLayout {
            element: scalar_element,
        }))
    })
}

/// An aggregate carried by a runtime handle: no element or capacity fact.
fn opaque_aggregate(family: MirAggregateFamily) -> MirLayoutKind {
    MirLayoutKind::Aggregate(MirAggregateLayout {
        family,
        carrier: MirAggregateCarrier::OpaqueRuntimeHandle,
        element: None,
        capacity: None,
    })
}

/// An aggregate laid out as a physical value: no element or capacity fact
/// (the bounded families add those in their own arms).
fn physical_aggregate(family: MirAggregateFamily) -> MirLayoutKind {
    MirLayoutKind::Aggregate(MirAggregateLayout {
        family,
        carrier: MirAggregateCarrier::PhysicalValue,
        element: None,
        capacity: None,
    })
}

/// `BoundedArray<T, N>` — a fixed-capacity row of `T` is a physical
/// aggregate. The element fact records `T` when it is itself scalar
/// (`Some(s)`); a non-scalar member keeps the physical row with no scalar
/// element fact. A capacity that is not a compile-time literal has no
/// provable bounds and stays opaque (same law as `bytes<N>`).
fn bounded_array_layout_kind(
    types: &TypeTable,
    element_ty: TypeId,
    capacity: radix_types::IndexId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    let Some(length) = literal_capacity(types, capacity) else {
        return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
    };
    layout_kind_for_type(types, element_ty, memo, visiting).then(|element_layout| {
        let element = match element_layout {
            MirLayoutKind::Scalar(scalar) => Some(scalar),
            _ => None,
        };
        LayoutResolution::Resolved(MirLayoutKind::Aggregate(MirAggregateLayout {
            family: MirAggregateFamily::BoundedArray,
            carrier: MirAggregateCarrier::PhysicalValue,
            element,
            capacity: Some(length),
        }))
    })
}

/// `ascii<N>` / `text<N>` — a physical byte aggregate: `u8 × N` storage
/// plus a runtime length member. Non-literal capacities stay opaque.
fn bounded_text_layout_kind(
    family: MirAggregateFamily,
    types: &TypeTable,
    capacity: radix_types::IndexId,
) -> LayoutResolution {
    let Some(length) = literal_capacity(types, capacity) else {
        return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
    };
    LayoutResolution::Resolved(MirLayoutKind::Aggregate(MirAggregateLayout {
        family,
        carrier: MirAggregateCarrier::PhysicalValue,
        element: Some(MirScalarLayout::U8),
        capacity: Some(length),
    }))
}

/// `pN` / `pages[N]` — referential / owned 4096-byte aligned buffer of
/// `4096 * N` bytes (`1 <= N <= 65535`, `32 * N` `w32` blocks = `1024 * N` `b32` words).
/// Non-literal capacities stay opaque until monomorphization.
fn pages_layout_kind(types: &TypeTable, count: radix_types::IndexId) -> LayoutResolution {
    let Some(length) = literal_capacity(types, count) else {
        return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
    };
    if !(1..=radix_types::numeric_width::MAX_PAGES_COUNT).contains(&length) {
        return LayoutResolution::MissingFact(
            format!(
                "pages count {length} is outside 1..={}",
                radix_types::numeric_width::MAX_PAGES_COUNT
            ),
            vec![("reason", "pages_count_out_of_range".to_owned())],
        );
    }
    LayoutResolution::Resolved(MirLayoutKind::Aggregate(MirAggregateLayout {
        family: MirAggregateFamily::Pages,
        carrier: MirAggregateCarrier::OpaqueRuntimeHandle,
        element: None,
        capacity: Some(length),
    }))
}

/// The compile-time literal of a capacity index; a parametric or runtime
/// capacity yields `None` and its caller stays opaque.
fn literal_capacity(types: &TypeTable, capacity: radix_types::IndexId) -> Option<u64> {
    match types.get_index(capacity) {
        IndexExpr::Literal(length) => Some(*length),
        _ => None,
    }
}

/// A vector of a scalar element with a literal width is a by-value register
/// vector; a non-scalar element or a non-literal width has no register ABI to
/// describe and stays opaque.
fn vector_layout_kind(
    types: &TypeTable,
    element_ty: TypeId,
    width: IndexId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    // A non-native integer lane has no SIMD carrier (prior work Phase 2): refuse by
    // name rather than admitting the register carrier as a lane layout.
    if let Some((bits, signed)) = non_native_int_element_width(types, element_ty) {
        return non_native_int_family_refusal("vector", bits, signed);
    }
    layout_kind_for_type(types, element_ty, memo, visiting).then(|element_layout| {
        let MirLayoutKind::Scalar(scalar_element) = element_layout else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        if scalar_element == MirScalarLayout::Rational {
            return LayoutResolution::MissingFact(
                "rational has no device scalar layout".to_owned(),
                vec![("reason", "rational_device_unsupported".to_owned())],
            );
        }
        let Some(width) = crate::vector_width::literal_vector_width(width, types) else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        LayoutResolution::Resolved(MirLayoutKind::DeviceVector(MirDeviceVectorLayout {
            element: scalar_element,
            width,
            align: device_vector_align(scalar_element, width),
        }))
    })
}

/// A matrix of a scalar element with a literal `[rows, columns]` shape is a
/// by-value register matrix; anything less provable stays opaque.
fn matrix_layout_kind(
    types: &TypeTable,
    element_ty: TypeId,
    shape: IndexId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    // A non-native integer cell has no SIMD matrix carrier, exactly like a
    // vector lane (prior work Phase 2): refuse by name.
    if let Some((bits, signed)) = non_native_int_element_width(types, element_ty) {
        return non_native_int_family_refusal("matrix", bits, signed);
    }
    layout_kind_for_type(types, element_ty, memo, visiting).then(|element_layout| {
        let MirLayoutKind::Scalar(scalar_element) = element_layout else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        if scalar_element == MirScalarLayout::Rational {
            return LayoutResolution::MissingFact(
                "rational has no device scalar layout".to_owned(),
                vec![("reason", "rational_device_unsupported".to_owned())],
            );
        }
        let Some((rows, columns)) = crate::matrix_shape::literal_matrix_shape(shape, types) else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        LayoutResolution::Resolved(MirLayoutKind::DeviceMatrix(MirDeviceMatrixLayout {
            element: scalar_element,
            rows,
            columns,
            align: device_matrix_align(scalar_element, rows),
        }))
    })
}

/// Register alignment in bytes for `width` lanes: width 3 uses a 16-byte ABI
/// alignment even though only 12 bytes are occupied; every other width uses
/// the natural packed size (a bool lane occupies one byte).
fn device_vector_align(element: MirScalarLayout, width: u8) -> u8 {
    if width == 3 {
        16
    } else {
        // Scalar sizes are {1, 8, 16, 32, 64, 128} bits (exhaustive match above), so /8 <= 16 < 2^8.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirScalarLayout::size_bits is one of {1,8,16,32,64,128}, so /8 <= 16 < u8::MAX"
        )]
        let elem_bytes = if element == MirScalarLayout::Bool {
            1
        } else {
            (element.size_bits() / 8) as u8
        };
        elem_bytes.saturating_mul(width)
    }
}

/// A matrix row is a vector: a matrix's alignment is the row-vector
/// alignment of its row count.
fn device_matrix_align(element: MirScalarLayout, rows: u8) -> u8 {
    device_vector_align(element, rows)
}

/// `Sparsa<T, Figura>` — a scalar `T` with a resolvable figura rank resolves
/// to a host-locus `DeviceView` row carrying the sparse storage marker. A
/// non-scalar element or an unresolvable figura has no provable physical
/// facts and stays opaque (same law as `Tensor`).
fn sparsa_layout_kind(
    types: &TypeTable,
    element: TypeId,
    figura: radix_types::IndexId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    // A non-native integer element has no sparse carrier (prior work Phase 2):
    // refuse by name rather than admitting the register carrier per cell.
    if let Some((bits, signed)) = non_native_int_element_width(types, element) {
        return non_native_int_family_refusal("sparsa", bits, signed);
    }
    layout_kind_for_type(types, element, memo, visiting).then(|element| {
        let MirLayoutKind::Scalar(element) = element else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        let Some(rank) = tensor_rank(types, figura) else {
            return LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle);
        };
        LayoutResolution::Resolved(MirLayoutKind::DeviceView(
            MirDeviceViewLayout::sparse_row_major(element, rank),
        ))
    })
}

/// A tensor whose element is admissible for a device view — a scalar, a
/// non-native fixed-width integer (bit-packed, [`MirDeviceViewElement::PackedInt`]),
/// a packed width-2/3/4 vector with four-byte lanes, or a physically laid-out
/// genus struct — and whose shape resolves to a rank becomes a device view row;
/// every other tensor is a runtime-carried aggregate with no physical fact.
fn tensor_layout_kind(
    types: &TypeTable,
    element: TypeId,
    shape: radix_types::IndexId,
    memo: &mut FxHashMap<TypeId, LayoutResolution>,
    visiting: &mut FxHashSet<TypeId>,
) -> LayoutResolution {
    let element_ty = element;
    // A non-native integer element packs sub-word: the view element records
    // the exact K bits, not the standalone scalar's register carrier. The
    // check is semantic (not on the resolved layout) so the packed fact cannot
    // be lost behind the carrier mapping.
    if let Some((bits, signed)) = non_native_int_element_width(types, element_ty) {
        let Some(rank) = tensor_rank(types, shape) else {
            return LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::TensorRuntime));
        };
        let mut view = MirDeviceViewLayout::materialized_row_major(MirScalarLayout::U8, rank);
        view.element = MirDeviceViewElement::PackedInt { bits, signed };
        return LayoutResolution::Resolved(MirLayoutKind::DeviceView(view));
    }
    layout_kind_for_type(types, element, memo, visiting).then(|element| {
        let element = match element {
            MirLayoutKind::Scalar(MirScalarLayout::Rational) => {
                return LayoutResolution::MissingFact(
                    "rational has no device scalar layout".to_owned(),
                    vec![("reason", "rational_device_unsupported".to_owned())],
                );
            }
            MirLayoutKind::Scalar(scalar) => MirDeviceViewElement::Scalar(scalar),
            MirLayoutKind::DeviceVector(vector) => {
                // Device views are packed, unlike the register ABI: width-three
                // vectors are supported only for four-byte lanes (12-byte f32 cells).
                if !matches!(vector.width, 2..=4)
                    || (vector.width == 3 && vector.element.size_bits() != 32)
                {
                    return LayoutResolution::MissingFact(
                        format!(
                            "tensor of vector<{}, {}> has no device-view layout: packed width 3 requires a four-byte lane; supported widths are 2, 3 (four-byte lanes), and 4",
                            vector.element.spelling(), vector.width
                        ),
                        vec![
                            ("reason", "vector_width_unsupported".to_owned()),
                            ("width", vector.width.to_string()),
                        ],
                    );
                }
                MirDeviceViewElement::Vector(vector)
            }
            // The layout table cannot resolve a genus record's fields, so the
            // element carries its type id; consumers resolve the byte size,
            // alignment and field offsets with the validation context.
            MirLayoutKind::Aggregate(aggregate)
                if aggregate.family == MirAggregateFamily::Struct
                    && aggregate.carrier == MirAggregateCarrier::PhysicalValue =>
            {
                MirDeviceViewElement::Record(element_ty)
            }
            _ => {
                return LayoutResolution::Resolved(opaque_aggregate(
                    MirAggregateFamily::TensorRuntime,
                ));
            }
        };
        let Some(rank) = tensor_rank(types, shape) else {
            return LayoutResolution::Resolved(opaque_aggregate(MirAggregateFamily::TensorRuntime));
        };
        let mut view = MirDeviceViewLayout::materialized_row_major(MirScalarLayout::F32, rank);
        view.element = element;
        LayoutResolution::Resolved(MirLayoutKind::DeviceView(view))
    })
}

/// The admitted non-native integer width of an alias-peeled element type
/// (`tensor<uK|iK>`'s element); `None` for every other element, so the SIMD
/// and sparse families can refuse it by name and the tensor family can pack it.
///
/// # Panics
/// Panics for invalid type IDs; alias cycles are not detected.
#[must_use]
pub fn non_native_int_element_width(types: &TypeTable, element_ty: TypeId) -> Option<(u8, bool)> {
    let mut ty = element_ty;
    loop {
        match types.get(ty) {
            Type::Alias(_, target) => ty = *target,
            Type::SizedNumeric(Primitive::Int, width) => break non_native_int_width(*width),
            Type::Bits(BitsWidth::Width(bits)) if (1..=63).contains(bits) => {
                #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
                break Some((*bits as u8, false));
            }
            _ => break None,
        }
    }
}

/// A non-native integer element has no SIMD or sparse carrier (prior work Phase 2:
/// packed storage is a tensor fact only), so those families fail closed with
/// the width named — loudly, exactly as the element's own missing fact did
/// before the scalar carrier mapping landed.
fn non_native_int_family_refusal(family: &str, bits: u8, signed: bool) -> LayoutResolution {
    let marker = format!("{}{bits}", if signed { 'i' } else { 'u' });
    LayoutResolution::MissingFact(
        format!("{family}<{marker}> has no carrier for a non-native integer width"),
        vec![
            ("reason", "non_native_int_family_unsupported".to_owned()),
            ("family", family.to_owned()),
            ("width", marker),
        ],
    )
}

/// `octeti<N>` — a statically-bounded byte buffer is a rank-1 `u8` device
/// view with its static length. A capacity that is not a compile-time
/// literal has no provable bounds and stays opaque.
fn bounded_bytes_layout_kind(
    types: &TypeTable,
    capacity: radix_types::IndexId,
) -> LayoutResolution {
    match types.get_index(capacity) {
        IndexExpr::Literal(length) => LayoutResolution::Resolved(MirLayoutKind::DeviceView(
            MirDeviceViewLayout::static_byte_buffer(*length),
        )),
        _ => LayoutResolution::Resolved(MirLayoutKind::OpaqueHandle),
    }
}

impl MirDeviceViewLayout {
    /// A whole, dense, host-owned row-major view of `element` with `rank`
    /// axes and a runtime extent (`length` unset).
    #[must_use]
    pub fn materialized_row_major(element: MirScalarLayout, rank: u8) -> Self {
        Self {
            element: MirDeviceViewElement::Scalar(element),
            rank,
            storage: MirTensorStorageLayout::HostOwned,
            locus: MirTensorLocusLayout::Host,
            view: MirTensorViewLayout::Materialized,
            offset_elements: 0,
            contiguous: true,
            row_major: true,
            stride: MirTensorStrideLayout::RowMajor,
            length: None,
        }
    }

    /// `octeti<N>` byte view: a rank-1 `u8` host view whose static capacity
    /// is carried as the view length.
    #[must_use]
    pub fn static_byte_buffer(length: u64) -> Self {
        Self {
            length: Some(length),
            ..Self::materialized_row_major(MirScalarLayout::U8, 1)
        }
    }

    /// `sparsa` row — a host-locus materialized view with the sparse storage
    /// marker. A layout fact only; kernel admission rejects it by name.
    #[must_use]
    pub fn sparse_row_major(element: MirScalarLayout, rank: u8) -> Self {
        Self {
            storage: MirTensorStorageLayout::Sparse,
            ..Self::materialized_row_major(element, rank)
        }
    }

    /// A whole, dense view over device storage (a device-resident buffer
    /// handle), used when a device plan binds a view the resolver only knows
    /// from the runtime side.
    #[must_use]
    pub fn device_handle_row_major(element: MirScalarLayout, rank: u8) -> Self {
        Self {
            element: MirDeviceViewElement::Scalar(element),
            rank,
            storage: MirTensorStorageLayout::DeviceHandle,
            locus: MirTensorLocusLayout::Device,
            view: MirTensorViewLayout::Materialized,
            offset_elements: 0,
            contiguous: true,
            row_major: true,
            stride: MirTensorStrideLayout::RowMajor,
            length: None,
        }
    }

    /// A host-owned slice of rows starting `offset_elements` into the base,
    /// successive rows `stride_elements` apart; never contiguous.
    #[must_use]
    pub fn axis0_view(
        element: MirScalarLayout,
        rank: u8,
        offset_elements: u64,
        stride_elements: u64,
    ) -> Self {
        Self {
            element: MirDeviceViewElement::Scalar(element),
            rank,
            storage: MirTensorStorageLayout::HostOwned,
            locus: MirTensorLocusLayout::Host,
            view: MirTensorViewLayout::Axis0View,
            offset_elements,
            contiguous: false,
            row_major: true,
            stride: MirTensorStrideLayout::Axis0 { stride_elements },
            length: None,
        }
    }
}

/// The rank of a shape index: 1 for any single extent (literal, parametric,
/// runtime or affine), the tuple length for a tuple shape; `None` for an
/// inferred or unspecified shape, or a rank that does not fit a `u8`.
fn tensor_rank(types: &TypeTable, shape: radix_types::IndexId) -> Option<u8> {
    let rank = match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. } => 1,
        IndexExpr::Tuple(dims) => dims.len(),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
    };
    u8::try_from(rank).ok()
}

/// Named arms for the sized-numeric family — the fallthrough law.
///
/// Every `(family, width)` combination resolves through a named arm or fails
/// loudly with the width named; nothing reaches `OpaqueHandle` by fallthrough.
/// A new width must land a row here (or in `int_layout` for the word
/// families); the pin-table test fails first when one is missing.
fn sized_numeric_layout(prim: Primitive, width: NumericWidth) -> LayoutResolution {
    let scalar = match (prim, width) {
        (Primitive::Int, NumericWidth::I8) => MirScalarLayout::I8,
        (Primitive::Int, NumericWidth::I16) => MirScalarLayout::I16,
        (Primitive::Int, NumericWidth::I32) => MirScalarLayout::I32,
        (Primitive::Int, NumericWidth::I64) => MirScalarLayout::I64,
        (Primitive::Int, NumericWidth::U8) => MirScalarLayout::U8,
        (Primitive::Int, NumericWidth::U16) => MirScalarLayout::U16,
        (Primitive::Int, NumericWidth::U32) => MirScalarLayout::U32,
        (Primitive::Int, NumericWidth::U64) => MirScalarLayout::U64,
        (Primitive::Float, NumericWidth::F16) => MirScalarLayout::F16,
        (Primitive::Float, NumericWidth::BF16) => MirScalarLayout::Bf16,
        (Primitive::Float, NumericWidth::F32) => MirScalarLayout::F32,
        (Primitive::Float, NumericWidth::F64) => MirScalarLayout::F64,
        // Parameterized floats (`float[S, E, M]`) fit losslessly in binary64 as
        // standalone scalar values; format rounding and bit packing happen at stores,
        // conversions, and packed tensor boundaries.
        (Primitive::Float, NumericWidth::FloatBits(_)) => MirScalarLayout::F64,
        // `inf` is a heap-resident bignum (`Magnus`): an opaque scalar layout
        // no native or device emitter may read as an integer.
        (Primitive::Int, NumericWidth::Inf) => MirScalarLayout::Magnus,
        // A `d64` cell is an `i64` mantissa at scale 10^-8; parameterized
        // `decimal[W, S]` carries the same scalar layout while enforcing exact
        // `(W, S)` bounds at stores and conversions.
        (Primitive::Int, NumericWidth::D64 | NumericWidth::DecimalBits(_)) => MirScalarLayout::D64,
        // Standalone non-native sub-64 and wide fixed-width integers (prior work, prior work):
        // sub-64 occupies its next native register; 65..=128 occupies I128/U128;
        // 129..=65535 occupies fixed-count WideLimbs.
        (Primitive::Int, NumericWidth::SignedBits(bits)) if (2..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (2..=63)")]
            non_native_int_carrier(bits as u8, true)
        }
        (Primitive::Int, NumericWidth::SignedBits(bits)) if (65..=128).contains(&bits) => {
            MirScalarLayout::I128
        }
        (Primitive::Int, NumericWidth::SignedBits(bits)) if bits > 128 => {
            MirScalarLayout::WideLimbs
        }
        (Primitive::Int, NumericWidth::UnsignedBits(bits)) if (1..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
            non_native_int_carrier(bits as u8, false)
        }
        (Primitive::Int, NumericWidth::UnsignedBits(bits)) if (65..=128).contains(&bits) => {
            MirScalarLayout::U128
        }
        (Primitive::Int, NumericWidth::UnsignedBits(bits)) if bits > 128 => {
            MirScalarLayout::WideLimbs
        }
        (prim, width) => {
            let family = match prim {
                Primitive::Int => "signatus",
                Primitive::Float => "fractus",
                _ => "sized-numeric",
            };
            return LayoutResolution::MissingFact(
                format!("{family}<{}> has no named layout arm", width.faber_marker()),
                vec![
                    ("reason", "no_named_layout_arm".to_owned()),
                    ("family", family.to_owned()),
                    ("width", width.faber_marker().into_owned()),
                ],
            );
        }
    };
    LayoutResolution::Resolved(MirLayoutKind::Scalar(scalar))
}

/// The admitted non-native packed-integer width of `width` as `(bits, signed)`
/// (`u1`–`u63`, `i2`–`i63` excluding `{8, 16, 32}`); `None` for every other
/// width, including wide (`> 64`) or malformed out-of-range widths.
#[must_use]
pub fn non_native_int_width(width: NumericWidth) -> Option<(u8, bool)> {
    match width {
        NumericWidth::SignedBits(bits) if (2..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (2..=63)")]
            Some((bits as u8, true))
        }
        NumericWidth::UnsignedBits(bits) if (1..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
            Some((bits as u8, false))
        }
        _ => None,
    }
}

/// The next native register a standalone non-native integer scalar of `bits`
/// bits occupies (prior work ruling): `1..=8 → U8/I8`, `9..=16 → U16/I16`,
/// `17..=32 → U32/I32`, `33..=63 → U64/I64`. Callers pass only admitted
/// widths (`non_native_int_width`); the exact K-bit store policy is enforced
/// at lowering/runtime, never here.
#[must_use]
pub fn non_native_int_carrier(bits: u8, signed: bool) -> MirScalarLayout {
    match (signed, bits) {
        (true, 1..=8) => MirScalarLayout::I8,
        (true, 9..=16) => MirScalarLayout::I16,
        (true, 17..=32) => MirScalarLayout::I32,
        (true, _) => MirScalarLayout::I64,
        (false, 1..=8) => MirScalarLayout::U8,
        (false, 9..=16) => MirScalarLayout::U16,
        (false, 17..=32) => MirScalarLayout::U32,
        (false, _) => MirScalarLayout::U64,
    }
}

/// A `bits[W]` bit word occupies its next native unsigned carrier up to 128 bits
/// (`1..=8 → U8`, `9..=16 → U16`, `17..=32 → U32`, `33..=64 → U64`, `65..=128 → U128`)
/// and `WideLimbs` for `129..=65535`.
fn bits_layout(width: BitsWidth) -> LayoutResolution {
    let scalar = match width {
        BitsWidth::B8 => MirScalarLayout::U8,
        BitsWidth::B16 => MirScalarLayout::U16,
        BitsWidth::B32 => MirScalarLayout::U32,
        BitsWidth::B64 => MirScalarLayout::U64,
        BitsWidth::Width(bits) if (1..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
            non_native_int_carrier(bits as u8, false)
        }
        BitsWidth::Width(bits) if (65..=128).contains(&bits) => MirScalarLayout::U128,
        BitsWidth::Width(bits) if bits > 128 => MirScalarLayout::WideLimbs,
        BitsWidth::Width(bits) => {
            return LayoutResolution::MissingFact(
                format!("bits[{bits}] has no named layout arm"),
                vec![
                    ("reason", "no_named_layout_arm".to_owned()),
                    ("family", "bits".to_owned()),
                    ("width", format!("bits[{bits}]")),
                ],
            );
        }
    };
    LayoutResolution::Resolved(MirLayoutKind::Scalar(scalar))
}

/// The layout of a `modulus`/`saturating`/ranged word: the scalar of its
/// width. A non-native or wide width resolves to its carrier exactly like
/// the bare scalar (prior work, prior work); the exact K-bit store policy is a
/// store rule. A float width has no named word arm and fails loudly (the
/// fallthrough law).
fn int_layout(width: NumericWidth) -> LayoutResolution {
    let scalar = match width {
        NumericWidth::I8 => MirScalarLayout::I8,
        NumericWidth::I16 => MirScalarLayout::I16,
        NumericWidth::I32 => MirScalarLayout::I32,
        NumericWidth::I64 => MirScalarLayout::I64,
        NumericWidth::U8 => MirScalarLayout::U8,
        NumericWidth::U16 => MirScalarLayout::U16,
        NumericWidth::U32 => MirScalarLayout::U32,
        NumericWidth::U64 => MirScalarLayout::U64,
        NumericWidth::SignedBits(bits) if (2..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (2..=63)")]
            non_native_int_carrier(bits as u8, true)
        }
        NumericWidth::SignedBits(bits) if (65..=128).contains(&bits) => MirScalarLayout::I128,
        NumericWidth::SignedBits(bits) if bits > 128 => MirScalarLayout::WideLimbs,
        NumericWidth::UnsignedBits(bits) if (1..=63).contains(&bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
            non_native_int_carrier(bits as u8, false)
        }
        NumericWidth::UnsignedBits(bits) if (65..=128).contains(&bits) => MirScalarLayout::U128,
        NumericWidth::UnsignedBits(bits) if bits > 128 => MirScalarLayout::WideLimbs,
        NumericWidth::F16
        | NumericWidth::BF16
        | NumericWidth::F32
        | NumericWidth::F64
        | NumericWidth::FloatBits(_)
        | NumericWidth::D64
        | NumericWidth::DecimalBits(_)
        | NumericWidth::SignedBits(_)
        | NumericWidth::UnsignedBits(_) => {
            return LayoutResolution::MissingFact(
                format!("modulus<{}> has no named layout arm", width.faber_marker()),
                vec![
                    ("reason", "no_named_layout_arm".to_owned()),
                    ("family", "modulus".to_owned()),
                    ("width", width.faber_marker().into_owned()),
                ],
            );
        }
        // A word over `inf` is the bare `inf` type: the same `Magnus` layout,
        // never a fixed-width word.
        NumericWidth::Inf => MirScalarLayout::Magnus,
    };
    LayoutResolution::Resolved(MirLayoutKind::Scalar(scalar))
}

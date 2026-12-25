//! C-layout shapes of the Cranelift (`clif`) leaf route, written as Rust
//! `#[repr(C)]` declarations so the layout is pinned by a compiled test
//! (`clif_shapes_test.rs` checks size, alignment, and field offsets on a 64-bit
//! host). They specify the distinct raw-byte, headered-text, aggregate/record,
//! and fault representations shared by the runtime and generator-side ABI.
//! Runtime linker symbols and their scalar signatures are listed in
//! `RUNTIME_SYMBOLS` in `radix-mir-clif/src/abi.rs`.
//!
//! Two byte-carrying shapes cross this boundary and must not be confused: a
//! raw slice — a pointer plus an explicit byte count, with no header at the
//! pointer — and a text handle, whose pointer addresses an eight-byte length
//! header followed by the bytes. Aggregate reply descriptors have an explicit
//! item-count header and point at tagged values; record descriptors point at
//! text-keyed tagged values. These descriptors are the shared marshalling
//! contract used before replies become CLIF runtime values. Faber programs on
//! this target are single-threaded, so fault state can live in one runtime-owned
//! slot that the generated program reads only between the call that wrote it
//! and the next leaf call.
//!
//! Not verified: no runtime symbol handing a fault-slot pointer of this shape
//! to the generated program is registered in this tree. The current sermo
//! fault symbols in `radix-mir-clif/src/abi.rs`
//! (`__faber_clif_v1_sermo_fault_kind` / `_path` / `_record` / `_message`)
//! carry the kind and path facts per conversation handle instead.

/// Byte offset of the pointer-sized call-depth cell in the AOT root arena.
pub const ARENA_CALL_DEPTH_OFFSET: i32 = 0;
/// Maximum number of simultaneously entered Faber frames, including the entry.
pub const CALL_DEPTH_LIMIT: i64 = 10_000;

/// A raw pointer and explicit byte length, with no header at the pointer.
///
/// Use this shape when the callee reads the argument by its explicit length.
#[repr(C)]
pub struct FaberClifRawSlice {
    /// Pointer to the first byte; it is not preceded by a length header.
    pub ptr: *const u8,
    /// Number of bytes available at `ptr`, as a signed 64-bit integer to
    /// match the width of the text-handle length header.
    pub len: i64,
}

/// A pointer to a CLIF ABI text handle with a length header.
///
/// The pointer addresses `[length: i64][bytes...]`; the length occupies the
/// first eight bytes, as specified by `TEXT_HEADER` in the CLIF ABI
/// (`radix-mir-clif/src/abi.rs`). This is a distinct type from
/// [`FaberClifRawSlice`], whose pointer has no header.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FaberClifTextHandle {
    /// Pointer to the eight-byte length header followed by text bytes.
    pub ptr: *const u8,
}

/// One tagged value in the shared reply marshalling shape.
///
/// `tag` is the CLIF runtime's 32-bit value tag and `bits` is its 64-bit
/// payload. Handles are encoded in `bits` as pointer bits; scalar values use
/// their documented integer or IEEE representation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FaberClifReplyValue {
    /// CLIF runtime value tag.
    pub tag: i32,
    /// Integer, float-bit pattern, or encoded runtime handle.
    pub bits: i64,
}

/// Headered ordered aggregate reply: a count of tagged values and their
/// contiguous payload.
///
/// This is the shared intermediate shape for a `Reply::List`, including
/// `[columns, rows]` results. The count is an item count, not a byte count.
/// It is deliberately distinct from both [`FaberClifRawSlice`] (which has no
/// header) and [`FaberClifTextHandle`] (whose header counts UTF-8 bytes).
#[repr(C)]
pub struct FaberClifReplyAggregate {
    /// Number of tagged values in `values`.
    pub len: i64,
    /// Pointer to `len` contiguous tagged values.
    pub values: *const FaberClifReplyValue,
}

/// One field of a shared reply-record shape.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FaberClifReplyField {
    /// Headered CLIF text handle for the field name.
    pub key: FaberClifTextHandle,
    /// Tagged field value.
    pub value: FaberClifReplyValue,
}

/// Headered ordered record reply: a count of fields and their contiguous
/// key/value payload.
#[repr(C)]
pub struct FaberClifReplyRecord {
    /// Number of fields in `fields`.
    pub len: i64,
    /// Pointer to `len` contiguous key/value fields.
    pub fields: *const FaberClifReplyField,
}

/// Fault data written through a CLIF leaf fault out-slot.
///
/// A zero `code` means success. A nonzero `code` is the numeric suffix of the
/// registered `ERRnnn` for the `IoFault` family (see
/// [`crate::fault_codes::FAULT_CODES`]); it is never a platform message
/// string. The `kind` field contains the Norma `IoFault` variant word, and
/// `path` contains the route path fact. Both are raw slices with explicit
/// lengths and no text-handle header, so the platform message never crosses.
#[repr(C)]
pub struct FaberClifLeafFault {
    /// Zero on success; otherwise the numeric suffix of the registered code.
    pub code: i32,
    /// Norma `IoFault` variant word as an unheadered byte slice.
    pub kind: FaberClifRawSlice,
    /// Route path fact as an unheadered byte slice.
    pub path: FaberClifRawSlice,
}

/// One field slot inside a CLIF runtime record's contiguous field buffer.
///
/// `initialized` is `1` once the slot has been written by `__faber_clif_v1_record_set`
/// and registered in the record's display order; `0` marks an uninitialized resize gap
/// so inline field writes fall back to the runtime helper.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FaberClifRecordField {
    /// Headered CLIF text handle for the field name.
    pub name: *const u8,
    /// CLIF runtime value tag (`TAG_*`).
    pub tag: i32,
    /// Nonzero once the slot is initialized and registered in `display_order`.
    pub initialized: i32,
    /// Integer, float-bit pattern, or encoded runtime handle.
    pub bits: i64,
}

/// Prefix header of a CLIF runtime record (`Record` in `runtime/clif`).
///
/// Matches the leading `ArenaBuf<FaberClifRecordField>` of `Record` so generated
/// Cranelift code can load and update initialized field slots inline without an
/// FFI call.
#[repr(C)]
pub struct FaberClifRecordHeader {
    /// Pointer to `len` contiguous [`FaberClifRecordField`] slots.
    pub fields: *mut FaberClifRecordField,
    /// Number of slots currently allocated in `fields`.
    pub len: usize,
    /// Capacity of `fields`.
    pub capacity: usize,
}

/// One cell of a CLIF runtime list's contiguous cell buffer.
///
/// The runtime stores `(i32, i64)` cells; the compile-time assertions in
/// `runtime/clif/src/list.rs` pin those tuples to this shape's size, alignment
/// and offsets, so generated code may read `bits` at the offset below.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FaberClifListCell {
    /// CLIF runtime value tag.
    pub tag: i32,
    /// Reserved padding.
    pub _pad: i32,
    /// Scalar bits or encoded handle.
    pub bits: i64,
}

/// Prefix header of a CLIF runtime list (`List` in `runtime/clif`), including
/// owned wide-limb storage.
///
/// Matches the leading `ArenaBuf<cell>` and `ArenaBuf<u64>` of `List` so generated
/// Cranelift code can bounds-check and access cells inline without an FFI call.
#[repr(C)]
pub struct FaberClifListHeader {
    /// Contiguous cell storage.
    pub items: *mut FaberClifListCell,
    /// Number of initialized cells.
    pub len: usize,
    /// Cell capacity.
    pub capacity: usize,
    /// Contiguous wide-limb storage.
    pub wide_storage: *mut u64,
    /// Number of initialized limbs.
    pub wide_len: usize,
    /// Limb capacity.
    pub wide_capacity: usize,
}

/// Wrapper header for a `faber-rt-v1` array handle (`RtArray` in `runtime/clif`).
///
/// Preserves the declared `VALUE_KIND_*` element tag alongside the underlying
/// [`FaberClifListHeader`] pointer so native 64-bit generated code can load list
/// length and cells inline without an FFI call.
#[repr(C)]
pub struct FaberRtV1ArrayHeader {
    /// Declared `VALUE_KIND_*` element tag.
    pub elem_tag: i32,
    /// Reserved alignment padding.
    pub _pad: i32,
    /// Pointer to the underlying [`FaberClifListHeader`].
    pub list: *mut FaberClifListHeader,
}

/// Header of a CLIF runtime packed byte list (`PackedByteList` in `runtime/clif`).
///
/// Matches the 24-byte `#[repr(C)]` `ArenaBuf<u8>` header so generated Cranelift
/// code can bounds-check and access packed `b8` elements inline at 1 byte per element.
#[repr(C)]
pub struct FaberClifPackedByteListHeader {
    /// Contiguous raw byte storage (1 byte per element).
    pub items: *mut u8,
    /// Number of initialized bytes.
    pub len: usize,
    /// Byte capacity.
    pub capacity: usize,
}

/// Prefix header of a CLIF runtime register matrix (`Matrix` in `runtime/clif`).
///
/// Matches the leading scalar fields and `ArenaBuf<i64>` of `Matrix` so generated
/// Cranelift code can bounds-check and access the row-major cell block inline.
#[repr(C)]
pub struct FaberClifMatrixHeader {
    /// Tag of every cell in `cells`.
    pub element_tag: i32,
    /// Number of rows.
    pub rows: i32,
    /// Number of columns.
    pub columns: i32,
    /// Reserved padding.
    pub _pad: i32,
    /// Contiguous row-major cell payloads.
    pub cells: *mut i64,
    /// Number of initialized cells (`rows * columns`).
    pub len: usize,
    /// Cell capacity.
    pub capacity: usize,
}

#[cfg(test)]
#[path = "clif_shapes_test.rs"]
mod tests;

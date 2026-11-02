//! C-layout argument shapes of the Cranelift (`clif`) leaf route, written as
//! Rust `#[repr(C)]` declarations so the layout is pinned by a compiled test
//! (`clif_shapes_test.rs` checks size, alignment, and the leading field offset
//! on a 64-bit host). They are an executable layout spec, not values the
//! compiler constructs: the lowering builds the same shapes from raw CLIF
//! types, and the runtime exports the symbols the generated code imports
//! (see `RUNTIME_SYMBOLS` in `radix-mir-clif/src/abi.rs`).
//!
//! Two byte-carrying shapes cross this boundary and must not be confused: a
//! raw slice — a pointer plus an explicit byte count, with no header at the
//! pointer — and a text handle, whose pointer addresses an eight-byte length
//! header followed by the bytes. Faber programs on this target are
//! single-threaded, so fault state can live in one runtime-owned slot that
//! the generated program reads only between the call that wrote it and the
//! next leaf call.
//!
//! Not verified: no runtime symbol handing a fault-slot pointer of this shape
//! to the generated program is registered in this tree. The current sermo
//! fault symbols in `radix-mir-clif/src/abi.rs`
//! (`__faber_clif_v1_sermo_fault_kind` / `_path` / `_record` / `_message`)
//! carry the kind and path facts per conversation handle instead.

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
pub struct FaberClifTextHandle {
    /// Pointer to the eight-byte length header followed by text bytes.
    pub ptr: *const u8,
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

#[cfg(test)]
#[path = "clif_shapes_test.rs"]
mod tests;

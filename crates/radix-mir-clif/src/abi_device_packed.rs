//! Packed-byte and packed-integer tensor device-bridge ABI symbols.
//!
//! Extracted from `abi.rs` so that file stays below its hygiene ceiling.
//! Re-exported from `abi::device`.

use crate::abi::AbiTy::{I32, I64, Ptr};
use crate::abi::RuntimeSymbol;

/// Decode a compact 1 B/byte `PackedByteList` directly into a dense tensor:
/// `(packed byte list, shape list of TAG_INT cells, element kind code, flags) -> handle`.
///
/// Flag bit 0 selects big-endian wide elements. Returns zero on a byte-count mismatch;
/// a malformed shape terminates the run.
pub const TENSOR_FROM_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_tensor_from_packed_bytes",
    params: &[Ptr, Ptr, I64, I32],
    ret: Some(I64),
};

/// Encode a dense `i32`, `u32` or `f32` tensor's logical cells directly into an exact-sized
/// 1 B/byte `PackedByteList`: `(handle, byte width, flags) -> packed byte list handle`.
///
/// Flags follow [`crate::abi::LIST_ENCODE_BYTES`] (bit 0 big-endian, bit 2 float).
/// Contiguous row-major dense storage is read without intermediate value vectors, typed
/// lists, tagged byte vectors, or list-to-packed repacking. Reads of device-resident cells
/// make the required host range current first, and download failures end the run with the
/// device error.
pub const TENSOR_TO_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_tensor_to_packed_bytes",
    params: &[I64, I32, I32],
    ret: Some(Ptr),
};

/// Build a packed tensor from a byte stream: (byte list, shape list of
/// `TAG_INT` cells, element width, signed flag, big-endian flag) -> handle.
/// The bridge returns the zero handle when the byte count is not
/// `4 * word_count`; a bad shape, a non-`b8` carrier or a shape with no
/// representable packed layout ends the run. Each word is decoded in the
/// hinted byte order and the row padding is zeroed on import.
pub const PACKED_TENSOR_FROM_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_from_bytes",
    params: &[Ptr, Ptr, I64, I32, I32],
    ret: Some(I64),
};

/// Build a packed tensor directly from a compact 1 B/byte `PackedByteList`:
/// `(packed byte list, shape list, element width, signed flag, big-endian flag) -> handle`.
pub const PACKED_TENSOR_FROM_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_from_packed_bytes",
    params: &[Ptr, Ptr, I64, I32, I32],
    ret: Some(I64),
};

/// Decode fixed-layout little-endian record rows directly from a compact 1 B/byte `PackedByteList`:
/// `(packed byte list, shape list, semantic element type id) -> handle`.
pub const TENSOR_FROM_RECORD_PACKED_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_tensor_from_record_packed_bytes",
    params: &[Ptr, Ptr, I64],
    ret: Some(I64),
};

/// Copy a packed tensor's row-padded words into a fresh `list<b8>`, each
/// word encoded in the hinted byte order: (handle, big-endian flag) -> list
/// handle. The export has no failure mode: the handle names a packed tensor
/// and the bytes are taken at its snapshot shape.
pub const PACKED_TENSOR_TO_BYTES: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_to_bytes",
    params: &[I64, I32],
    ret: Some(Ptr),
};

/// Shared-backing packed reshape: (handle, shape list) -> handle.
pub const PACKED_TENSOR_RESHAPE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_reshape",
    params: &[I64, Ptr],
    ret: Some(I64),
};

/// Packed axis-0 slice: (handle, start, end, step) -> handle.
pub const PACKED_TENSOR_SLICE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_slice",
    params: &[I64, I64, I64, I64],
    ret: Some(I64),
};

/// Packed multi-axis slice: (handle, starts, ends, steps, keeps, inclusives) -> handle.
pub const PACKED_TENSOR_SLICE_ND: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_slice_nd",
    params: &[I64, Ptr, Ptr, Ptr, Ptr, Ptr],
    ret: Some(I64),
};

/// Packed transpose: (handle) -> handle, trapping when the layout cannot be viewed.
pub const PACKED_TENSOR_TRANSPOSE: RuntimeSymbol = RuntimeSymbol {
    name: "__faber_clif_v1_packed_tensor_transpose",
    params: &[I64],
    ret: Some(I64),
};

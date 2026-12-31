//! Direct zero-expansion decoding of compact `PackedByteList` and `ByteListCarrier` values into
//! CLIF device-bridge tensors.
//!
//! Companion to `clif_device_cells.rs`, kept separate so that file remains below its hygiene cap.

use std::borrow::Cow;

use faber_rt_clif::{ByteCarrierError, PackedByteList};
use radix_mir_values::decode_dense_tensor_slice;

use super::cells::{collect_if_due, extents_from_list, kind_from_code, tensor_handle};
use super::packed_image::{packed_image_layout, packed_image_width};
use super::*;

/// Decode a byte image of `i8`, `i16` or `u16` elements into the widened `i64` backing.
///
/// A byte count that is not the shape's element count times the element width is a length error,
/// the same as the dense decoder's.
pub(super) fn decode_small_tensor_slice(
    image: &[u8],
    code: i64,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    let width: usize = if code == device::TENSOR_KIND_I8 { 1 } else { 2 };
    shape
        .iter()
        .try_fold(width, |acc, dim| {
            usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
        })
        .filter(|expected| *expected == image.len())
        .ok_or(DenseDecodeError::Length)?;
    let values: Vec<i64> = image
        .chunks_exact(width)
        .map(|chunk| match code {
            device::TENSOR_KIND_I8 => i64::from(i8::from_ne_bytes([chunk[0]])),
            _ => {
                let pair = [chunk[0], chunk[1]];
                let bits = if big_endian {
                    u16::from_be_bytes(pair)
                } else {
                    u16::from_le_bytes(pair)
                };
                if code == device::TENSOR_KIND_I16 {
                    i64::from(bits.cast_signed())
                } else {
                    i64::from(bits)
                }
            }
        })
        .collect();
    TensorValue::try_contiguous_typed(DenseStorage::I64(values), shape)
        .ok_or(DenseDecodeError::Strides)
}

/// Shared dense / small-width decoder over either an owned `Vec<u8>` or a borrowed `&[u8]`.
pub(super) fn decode_dense_image(
    arena: &Arena,
    image: Cow<'_, [u8]>,
    shape: Vec<i64>,
    small_kind: i64,
    kind: DenseKind,
    flags: i32,
) -> i64 {
    let big_endian = flags & 1 != 0;
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        // `i8`, `i16` and `u16` decode into the widened `i64` backing: their stored width is a
        // checked-store property, not a storage one.
        let decoded = match (small_kind, image) {
            (device::TENSOR_KIND_I8 | device::TENSOR_KIND_I16 | device::TENSOR_KIND_U16, bytes) => {
                decode_small_tensor_slice(&bytes, small_kind, big_endian, shape)
            }
            (_, Cow::Owned(bytes)) => decode_dense_tensor(bytes, kind, big_endian, shape),
            (_, Cow::Borrowed(bytes)) => decode_dense_tensor_slice(bytes, kind, big_endian, shape),
        };
        match decoded {
            Ok(tensor) => tensor_handle(state, &Rc::new(RefCell::new(tensor))),
            Err(DenseDecodeError::Length) => 0,
            Err(DenseDecodeError::Strides) => {
                trap(arena, "tensor shape has unrepresentable strides")
            }
        }
    })
}

/// Shared record-row decoder over either an owned `Vec<u8>` or a borrowed `&[u8]`.
///
/// Validates byte count before cloning a borrowed slice so mismatches allocate nothing.
pub(super) fn decode_record_image(
    arena: &Arena,
    image: Cow<'_, [u8]>,
    shape: Vec<i64>,
    element_type: i64,
) -> i64 {
    with_bridge(arena, move |state| {
        let Ok(element_type) = u32::try_from(element_type) else {
            return 0;
        };
        let Some(layout) = state
            .value_specs
            .record_layouts
            .get(&radix_types::TypeId(element_type))
            .cloned()
        else {
            trap(arena, "device bridge record tensor layout");
        };
        let size = layout.size();
        let rows = shape.iter().try_fold(1_usize, |acc, dim| {
            usize::try_from(*dim)
                .ok()
                .and_then(|dim| acc.checked_mul(dim))
        });
        let expected = rows.and_then(|rows| rows.checked_mul(size));
        if size == 0 || !image.len().is_multiple_of(size) || expected != Some(image.len()) {
            return 0;
        }
        collect_if_due(arena, state, &[]);
        let Some(storage) = DenseStorage::from_record_bytes(layout, image.into_owned()) else {
            return 0;
        };
        let Some(tensor) = TensorValue::try_contiguous_typed(storage, shape) else {
            return 0;
        };
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

/// Decode a compact 1 B/byte [`PackedByteList`] directly into a dense tensor without expanding
/// through a 16 B/byte polymorphic `List`.
///
/// # Safety
/// `bytes` and `shape` are live runtime handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_from_packed_bytes(
    arena: *const Arena,
    bytes: *const PackedByteList,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let small_kind = kind;
    let kind = kind_from_code(arena, kind);
    let shape = extents_from_list(arena, shape);
    // SAFETY: caller holds the packed byte list live for the call.
    let image = unsafe { faber_rt_clif::packed_bytes(bytes) };
    decode_dense_image(arena, Cow::Borrowed(image), shape, small_kind, kind, flags)
}

/// Decode a compact 1 B/byte [`PackedByteList`] directly into a packed integer tensor without
/// expanding through a 16 B/byte polymorphic `List`.
///
/// # Safety
/// `bytes` and `shape` are live runtime handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn packed_tensor_from_packed_bytes(
    arena: *const Arena,
    bytes: *const PackedByteList,
    shape: *mut List,
    width: i64,
    signed: i32,
    big_endian: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let (bits, signed) = packed_image_width(arena, width, signed);
    let shape = extents_from_list(arena, shape);
    let (dims, expected_words) = packed_image_layout(arena, &shape, bits);
    let expected_bytes = expected_words
        .checked_mul(4)
        .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
    // SAFETY: caller holds the packed byte list live for the call.
    let image = unsafe { faber_rt_clif::packed_bytes(bytes) };
    if u64::try_from(image.len()).ok() != Some(expected_bytes) {
        return 0;
    }
    let storage = DenseStorage::packed_from_bytes(bits, signed, &dims, image, big_endian != 0)
        .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let tensor = TensorValue::try_contiguous_typed(storage, shape)
            .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

/// Decode fixed-layout little-endian record rows directly from a compact 1 B/byte
/// [`PackedByteList`]. Invalid byte counts return the zero handle without allocating.
///
/// # Safety
/// `bytes` and `shape` are live runtime handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_from_record_packed_bytes(
    arena: *const Arena,
    bytes: *const PackedByteList,
    shape: *mut List,
    element_type: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let shape = extents_from_list(arena, shape);
    // SAFETY: caller holds the packed byte list live for the call.
    let image = unsafe { faber_rt_clif::packed_bytes(bytes) };
    decode_record_image(arena, Cow::Borrowed(image), shape, element_type)
}

/// Decode a borrowed byte-list carrier directly through the device bridge without expanding
/// compact `TEXT` or `PACKED` carriers through a polymorphic `List`.
///
/// # Safety
/// `carrier_kind` and `handle` identify a live immutable byte-list backing; `shape` is live.
pub(super) unsafe extern "C" fn byte_list_tensor(
    arena: *const Arena,
    carrier_kind: i64,
    handle: *const u8,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let small_kind = kind;
    let kind = kind_from_code(arena, kind);
    let shape = extents_from_list(arena, shape);
    // SAFETY: `carrier_kind` and `handle` identify a live immutable byte-list backing.
    let image = match unsafe { faber_rt_clif::byte_list_carrier_bytes(carrier_kind, handle) } {
        Ok(bytes) => bytes,
        Err(ByteCarrierError::InvalidCarrier) => trap(arena, "invalid byte-list carrier"),
        Err(ByteCarrierError::NotAByte) => trap(
            arena,
            radix_runtime_contract::trap::text::BYTES_ELEMENT_NOT_A_BYTE,
        ),
    };
    decode_dense_image(arena, image, shape, small_kind, kind, flags)
}

/// Bridge symbol entries owned by this companion module.
pub(super) fn bridge_symbols() -> [(&'static str, *const u8); 4] {
    [
        (device::BYTE_LIST_TENSOR.name, byte_list_tensor as *const u8),
        (
            device::TENSOR_FROM_PACKED_BYTES.name,
            tensor_from_packed_bytes as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_PACKED_BYTES.name,
            packed_tensor_from_packed_bytes as *const u8,
        ),
        (
            device::TENSOR_FROM_RECORD_PACKED_BYTES.name,
            tensor_from_record_packed_bytes as *const u8,
        ),
    ]
}

#[cfg(test)]
#[path = "clif_device_packed_bytes_test.rs"]
mod packed_bytes_test;

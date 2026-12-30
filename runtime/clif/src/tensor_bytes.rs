//! Direct dense `u32` and `f32` tensor byte serialization and packed-byte decoding for CLIF executables.

use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_ELEMENT_COUNT_OVERFLOW, tensor_shape_element_count,
};
use radix_runtime_contract::trap::TrapKind;

use crate::tensor::{
    Cells, PackedStorage, PackedTensor, TensorSlot, allocator, encoded_element_width, host,
    index_list, kind_from_code, packed_layout, packed_shape, packed_width, tensor_from_image,
};
use crate::{Arena, List, PackedByteList, exit_trap};

/// Encode a dense `u32` or `f32` tensor's logical cells directly into an exact-sized
/// `list<b8>`, skipping intermediate value vectors, typed lists, and tagged byte vectors.
///
/// Flags follow `LIST_ENCODE_BYTES` (bit 0 big-endian, bit 2 float).
///
/// # Safety
///
/// `arena` is live and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    width: i32,
    flags: i32,
) -> *mut List {
    if width != 4 || flags & !(1 | 4) != 0 {
        exit_trap("invalid dense tensor byte encoding", TrapKind::ProgramLogic);
    }
    let big_endian = flags & 1 != 0;
    let is_float = flags & 4 != 0;
    // SAFETY: live arena; the handle names a registry tensor.
    let arena_ref = unsafe { &*arena };
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        let cells = tensor.cells.borrow();
        let encoded = match (is_float, &*cells) {
            (false, Cells::U32(values, _)) => Some(crate::list::list_from_u32_bytes(
                arena_ref,
                values.as_slice(),
                big_endian,
            )),
            (true, Cells::F32(values, _)) => Some(crate::list::list_from_f32_bytes(
                arena_ref,
                values.as_slice(),
                big_endian,
            )),
            _ => None,
        };
        if let Some(result) = encoded {
            return result.unwrap_or_else(|| {
                exit_trap("tensor byte list size overflow", TrapKind::ProgramLogic)
            });
        }
    }
    let len = tensor.logical_len();
    crate::list::list_from_four_byte_words(
        arena_ref,
        len,
        big_endian,
        (0..len).map(|logical| {
            let bits = tensor.load_cell(logical).cast_unsigned();
            if is_float {
                crate::numeric::f32_bits_from_carrier(bits)
            } else {
                u32::try_from(bits & u64::from(u32::MAX)).unwrap_or_default()
            }
        }),
    )
    .unwrap_or_else(|| exit_trap("tensor byte list size overflow", TrapKind::ProgramLogic))
}

/// Encode a dense `i32`, `u32` or `f32` tensor's logical cells directly into an exact-sized
/// 1 B/byte [`PackedByteList`], skipping intermediate value vectors, typed lists, tagged byte
/// vectors, and list-to-packed repacking.
///
/// Flags follow `LIST_ENCODE_BYTES` (bit 0 big-endian, bit 2 float).
///
/// # Safety
///
/// `arena` is live and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_to_packed_bytes(
    arena: *const Arena,
    handle: i64,
    width: i32,
    flags: i32,
) -> *mut PackedByteList {
    if width != 4 || flags & !(1 | 4) != 0 {
        exit_trap("invalid dense tensor byte encoding", TrapKind::ProgramLogic);
    }
    let big_endian = flags & 1 != 0;
    let is_float = flags & 4 != 0;
    // SAFETY: live arena; the handle names a registry tensor.
    let arena_ref = unsafe { &*arena };
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        let cells = tensor.cells.borrow();
        let encoded = match (is_float, &*cells) {
            (false, Cells::U32(values, _)) => {
                Some(crate::packed_byte_list::packed_byte_list_from_u32_bytes(
                    arena_ref,
                    values.as_slice(),
                    big_endian,
                ))
            }
            (false, Cells::I32(values, _)) => {
                Some(crate::packed_byte_list::packed_byte_list_from_i32_bytes(
                    arena_ref,
                    values.as_slice(),
                    big_endian,
                ))
            }
            (true, Cells::F32(values, _)) => {
                Some(crate::packed_byte_list::packed_byte_list_from_f32_bytes(
                    arena_ref,
                    values.as_slice(),
                    big_endian,
                ))
            }
            _ => None,
        };
        if let Some(result) = encoded {
            return result.unwrap_or_else(|| {
                exit_trap("tensor byte list size overflow", TrapKind::ProgramLogic)
            });
        }
    }
    let len = tensor.logical_len();
    crate::packed_byte_list::packed_byte_list_from_four_byte_words(
        arena_ref,
        len,
        big_endian,
        (0..len).map(|logical| {
            let bits = tensor.load_cell(logical).cast_unsigned();
            if is_float {
                crate::numeric::f32_bits_from_carrier(bits)
            } else {
                u32::try_from(bits & u64::from(u32::MAX)).unwrap_or_default()
            }
        }),
    )
    .unwrap_or_else(|| exit_trap("tensor byte list size overflow", TrapKind::ProgramLogic))
}

/// Decode a compact 1 B/byte [`PackedByteList`] directly into a dense tensor without
/// expanding it through a polymorphic `List`.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_from_packed_bytes(
    arena: *const Arena,
    bytes: *const PackedByteList,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let encoded_kind = kind;
    let kind = kind_from_code(kind);
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    // SAFETY: caller holds the packed byte list live for the call.
    let image = unsafe { crate::packed_byte_list::packed_bytes(bytes) };
    if count.checked_mul(encoded_element_width(Some(encoded_kind), kind)) != Some(image.len()) {
        return 0;
    }
    // SAFETY: live arena for the call.
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| image[index],
            shape,
            kind,
            Some(encoded_kind),
            flags,
        )
    }
}

/// Decode a compact 1 B/byte [`PackedByteList`] directly into a packed integer tensor without
/// expanding it through a polymorphic `List`.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_packed_bytes(
    arena: *const Arena,
    bytes: *const PackedByteList,
    shape: *mut List,
    width: i64,
    signed: i32,
    big_endian: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    let layout = packed_layout(&shape, width, signed);
    // SAFETY: caller holds the packed byte list live for the call.
    let raw = unsafe { crate::packed_byte_list::packed_bytes(bytes) };
    let expected_bytes = layout
        .words
        .checked_mul(4)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if expected_bytes != raw.len() {
        return 0;
    }
    let big_endian = big_endian != 0;
    let (chunks, remainder) = raw.as_chunks::<4>();
    if !remainder.is_empty() {
        return 0;
    }
    let words: Vec<u32> = chunks
        .iter()
        .map(|chunk| {
            if big_endian {
                u32::from_be_bytes(*chunk)
            } else {
                u32::from_le_bytes(*chunk)
            }
        })
        .collect();
    // SAFETY: live arena for the call.
    let alloc = unsafe { allocator(arena) };
    let packed = PackedTensor {
        shape: crate::arena_region::collect(alloc, shape),
        storage: PackedStorage::from_image(alloc, layout, width, signed, &words),
        view: None,
    };
    // SAFETY: live arena for the call.
    unsafe { host(arena) }.collect_if_due(&[]);
    unsafe { host(arena) }.register(TensorSlot::Packed(packed))
}

#[cfg(test)]
#[path = "tensor_bytes_test.rs"]
mod tensor_bytes_test;

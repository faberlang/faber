//! Packed word and byte image marshalling for the CLIF-JIT device bridge.

use super::cells::extents_from_list;
use super::*;

/// Decode the packed image ABI's `(width, signed)` pair into the shared storage's pair.
///
/// The storage carries unsigned widths 1..=63 and signed widths 2..=63, the widths its
/// packed codec and the packed element-kind encoding admit; anything else is unrepresentable.
fn packed_image_width(arena: &Arena, width: i64, signed: i32) -> (u8, bool) {
    let signed = match signed {
        0 => false,
        1 => true,
        _ => trap(
            arena,
            radix_runtime_contract::trap::text::clif::TENSOR_ELEMENT_KIND,
        ),
    };
    let bits = u8::try_from(width)
        .ok()
        .filter(|bits| (1..=63).contains(bits))
        .filter(|bits| !signed || *bits > 1)
        .unwrap_or_else(|| {
            trap(
                arena,
                radix_runtime_contract::trap::text::clif::TENSOR_ELEMENT_KIND,
            )
        });
    (bits, signed)
}

/// The packed layout's `u64` dims and row-padded word count for a decoded shape.
///
/// A rank-zero shape or a word count no `u64` can hold has no packed image, so the run ends
/// with the shared element-count overflow trap before any list is read.
fn packed_image_layout(arena: &Arena, shape: &[i64], bits: u8) -> (Vec<u64>, u64) {
    let dims: Vec<u64> = shape
        .iter()
        .map(|dim| u64::try_from(*dim).unwrap_or_else(|_| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW)))
        .collect();
    let words = radix_types::packed_tensor_word_count(&dims, bits)
        .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
    (dims, words)
}

/// The logical word image of a tensor snapshot: the dense whole-tensor backing directly, or a
/// repack of its logical cells at the snapshot's own shape, so a view never leaks the base's
/// padding rows.
fn packed_image_words(arena: &Arena, snapshot: &TensorValue) -> Vec<u32> {
    let Some(facts) = snapshot.data.packed_facts() else {
        trap(arena, "packed tensor word export met non-packed storage");
    };
    if snapshot.is_dense_row_major()
        && snapshot
            .logical_len()
            .is_some_and(|len| len == snapshot.data.len())
    {
        return snapshot
            .data
            .with_words_b32(|words| words.to_vec())
            .unwrap_or_else(|| trap(arena, "packed tensor word export met non-packed storage"));
    }
    let values = packed_image_values(arena, snapshot);
    let dims = packed_image_snapshot_dims(arena, snapshot);
    let storage = DenseStorage::packed_from_values(facts.bits, facts.signed, &dims, values)
        .unwrap_or_else(|| trap(arena, "packed tensor word export shape is invalid"));
    storage
        .to_words_b32()
        .unwrap_or_else(|| trap(arena, "packed tensor word export met non-packed storage"))
        .to_vec()
}

/// The logical byte image of a tensor snapshot: the dense whole-tensor backing directly, or a
/// repack of its logical cells at the snapshot's own shape in the hinted per-word byte order.
fn packed_image_bytes(arena: &Arena, snapshot: &TensorValue, big_endian: bool) -> Vec<u8> {
    let Some(facts) = snapshot.data.packed_facts() else {
        trap(arena, "packed tensor byte export met non-packed storage");
    };
    if snapshot.is_dense_row_major()
        && snapshot
            .logical_len()
            .is_some_and(|len| len == snapshot.data.len())
        && let Some(bytes) = snapshot.data.to_bytes_le_be(big_endian)
    {
        return bytes;
    }
    let values = packed_image_values(arena, snapshot);
    let dims = packed_image_snapshot_dims(arena, snapshot);
    let storage = DenseStorage::packed_from_values(facts.bits, facts.signed, &dims, values)
        .unwrap_or_else(|| trap(arena, "packed tensor byte export shape is invalid"));
    storage
        .to_bytes_le_be(big_endian)
        .unwrap_or_else(|| trap(arena, "packed tensor byte export met non-packed storage"))
}

/// The snapshot shape as packed-storage dims, or the unrepresentable-shape trap.
fn packed_image_snapshot_dims(arena: &Arena, snapshot: &TensorValue) -> Vec<u64> {
    snapshot
        .shape
        .iter()
        .map(|dim| {
            u64::try_from(*dim)
                .unwrap_or_else(|_| trap(arena, "packed tensor export shape is invalid"))
        })
        .collect()
}

/// Read a packed snapshot's logical cells, keeping a custom edge or residency failure on the
/// same failure channel the flatten symbol uses.
fn packed_image_values(arena: &Arena, snapshot: &TensorValue) -> Vec<Value> {
    match snapshot.logical_values_checked() {
        Ok(Some(values)) => values,
        Ok(None) => with_bridge(arena, |state| match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(
                arena,
                "packed tensor export could not read the tensor elements",
            ),
        }),
        Err(error) => with_bridge(arena, |state| {
            let error = radix_mir_values::tensor_edge::custom_edge_error(error, Span::default());
            fail_run(arena, state, &error)
        }),
    }
}

/// Build a packed tensor from a row-padded `list<b32>` word image, the bridge's word import.
///
/// A word count that is not the shape's padded layout returns the zero handle, which generated
/// code routes as the conversion's recoverable failure; a bad shape, a shape with no
/// representable packed layout, a non-`b32` cell or a non-word payload ends the run. The shared
/// codec zeroes every inner row's trailing padding bits.
///
/// # Safety
///
/// `words` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn packed_tensor_from_words(
    arena: *const Arena,
    words: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let (bits, signed) = packed_image_width(arena, width, signed);
    let shape = extents_from_list(arena, shape);
    let (dims, expected) = packed_image_layout(arena, &shape, bits);
    // SAFETY: caller holds the word list live for the call.
    let cells = unsafe { list_cells(arena, words) };
    let word_tag = i32::try_from(abi::TAG_BITS + 2).unwrap_or_default();
    let mut image = Vec::with_capacity(cells.len());
    for (tag, payload) in cells {
        if tag != word_tag {
            trap(arena, "list<b32> element is not a word");
        }
        image.push(u32::try_from(payload).unwrap_or_else(|_| {
            trap(arena, "list<b32> element is not a word");
        }));
    }
    if u64::try_from(image.len()).ok() != Some(expected) {
        return 0;
    }
    let storage = DenseStorage::packed_from_words(bits, signed, &dims, image)
        .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let tensor = TensorValue::try_contiguous_typed(storage, shape)
            .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

/// Build a packed tensor from a byte image, the bridge's endian byte import.
///
/// A byte count that is not four bytes per padded word returns the zero handle; a bad shape, a
/// shape with no representable packed layout, a non-`b8` cell or a non-byte payload ends the run.
/// The shared codec decodes each word in the hinted byte order and zeroes the row padding.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn packed_tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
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
    // SAFETY: caller holds the byte list live for the call.
    let cells = unsafe { list_cells(arena, bytes) };
    let byte_tag = i32::try_from(abi::TAG_BITS).unwrap_or_default();
    let image: Vec<u8> = cells
        .into_iter()
        .map(|(tag, payload)| {
            if tag != byte_tag {
                trap(
                    arena,
                    radix_runtime_contract::trap::text::BYTES_ELEMENT_NOT_A_BYTE,
                );
            }
            u8::try_from(payload).unwrap_or_else(|_| {
                trap(
                    arena,
                    radix_runtime_contract::trap::text::BYTES_ELEMENT_NOT_A_BYTE,
                )
            })
        })
        .collect();
    if u64::try_from(image.len()).ok() != Some(expected_bytes) {
        return 0;
    }
    let storage = DenseStorage::packed_from_bytes(bits, signed, &dims, &image, big_endian != 0)
        .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let tensor = TensorValue::try_contiguous_typed(storage, shape)
            .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

/// Copy a packed tensor's row-padded words into a fresh `list<b32>` at the snapshot's dims.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn packed_tensor_to_words(
    arena: *const Arena,
    handle: i64,
) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let words = packed_image_words(arena, &snapshot);
    let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
    let tag = i32::try_from(abi::TAG_BITS + 2).unwrap_or_default();
    for word in words {
        // SAFETY: fresh live list handle.
        unsafe { push_cell(arena, list, tag, i64::from(word)) };
    }
    list
}

/// Copy a packed tensor's row-padded words into a fresh `list<b8>` in the hinted byte order.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn packed_tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    big_endian: i32,
) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let bytes = packed_image_bytes(arena, &snapshot, big_endian != 0);
    let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
    let tag = i32::try_from(abi::TAG_BITS).unwrap_or_default();
    for byte in bytes {
        // SAFETY: fresh live list handle.
        unsafe { push_cell(arena, list, tag, i64::from(byte)) };
    }
    list
}

//! Host loop backing, fixed-coordinate fallback, and compact field view symbols for the JIT.
use super::{Arena, cells, device, with_bridge};
use radix_mir_values::dense::DenseKind;

pub(super) fn symbols() -> [(&'static str, *const u8); 6] {
    [
        (
            device::TENSOR_F64_LOOP_BASE.name,
            tensor_f64_loop_base as *const u8,
        ),
        (
            device::TENSOR_GET_COORDS.name,
            cells::tensor_get_coords as *const u8,
        ),
        (
            device::TENSOR_SET_COORDS.name,
            cells::tensor_set_coords as *const u8,
        ),
        (
            device::TENSOR_TRY_ADD_F64_COORDS.name,
            cells::tensor_try_add_f64_coords as *const u8,
        ),
        (
            device::TENSOR_VALIDATE_COMPACT_FIELD.name,
            tensor_validate_compact_field as *const u8,
        ),
        (
            device::COMPACT_FIELD_FAILURE.name,
            compact_field_failure as *const u8,
        ),
    ]
}

fn dense_scalar_kind(code: i64) -> Option<DenseKind> {
    match code {
        x if x == device::DENSE_KIND_F32 => Some(DenseKind::F32),
        x if x == device::DENSE_KIND_F64 => Some(DenseKind::F64),
        x if x == device::DENSE_KIND_I32 => Some(DenseKind::I32),
        x if x == device::DENSE_KIND_I64 => Some(DenseKind::I64),
        x if x == device::DENSE_KIND_U8 => Some(DenseKind::U8),
        x if x == device::DENSE_KIND_U32 => Some(DenseKind::U32),
        x if x == device::DENSE_KIND_U64 => Some(DenseKind::U64),
        x if x == device::DENSE_KIND_BOOL => Some(DenseKind::Bool),
        _ => None,
    }
}

/// Validate a rank-1 contiguous dense scalar tensor backing for a zero-copy compact
/// field view without allocating:
/// `(handle, expected_kind, expected_len, elem_bytes, elem_align) -> handle` (or `0` on failure).
///
/// # Safety
/// The arena is live. Invalid or stale handles return `0` with a failure message.
pub(super) unsafe extern "C" fn tensor_validate_compact_field(
    arena: *const Arena,
    handle: i64,
    expected_kind: i64,
    expected_len: i64,
    elem_bytes: i64,
    elem_align: i64,
) -> i64 {
    // SAFETY: arena is live for this call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let fail = |state: &mut super::BridgeState, msg: &'static str| -> i64 {
            state.compact_field_failure = Some(msg);
            0
        };
        let Some(expected_len_usize) = usize::try_from(expected_len).ok() else {
            return fail(state, "compact field length overflows host index range");
        };
        let Some(elem_bytes_usize) = usize::try_from(elem_bytes).ok().filter(|&b| b > 0) else {
            return fail(state, "compact field element size is invalid");
        };
        let Some(elem_align_usize) = usize::try_from(elem_align)
            .ok()
            .filter(|&a| a.is_power_of_two())
        else {
            return fail(state, "compact field element alignment is invalid");
        };
        let Some(total_bytes) = expected_len_usize.checked_mul(elem_bytes_usize) else {
            return fail(state, "compact field byte count overflows");
        };
        if isize::try_from(total_bytes).is_err() {
            return fail(
                state,
                "compact field byte count overflows host address range",
            );
        }
        let Some(want_kind) = dense_scalar_kind(expected_kind) else {
            return fail(state, "compact field element kind is unsupported");
        };
        let Some(tensor_rc) = state.tensors.get(handle) else {
            return fail(
                state,
                "compact field backing tensor is not initialized or live",
            );
        };
        let Ok(tensor) = tensor_rc.try_borrow() else {
            return fail(state, "compact field backing tensor is mutably borrowed");
        };
        if !tensor.is_dense_row_major()
            || tensor.shape.as_slice() != [expected_len]
            || tensor.strides.as_slice() != [1]
            || tensor.offset != 0
        {
            return fail(
                state,
                "compact field backing tensor extent or stride mismatch",
            );
        }
        if tensor.data.kind() != Some(want_kind) {
            return fail(state, "compact field backing tensor element kind mismatch");
        }
        let aligned_and_sized = match want_kind {
            DenseKind::F32 => tensor.data.with_slice::<f32, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::F64 => tensor.data.with_slice::<f64, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::I32 => tensor.data.with_slice::<i32, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::I64 => tensor.data.with_slice::<i64, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::U8 => tensor.data.with_slice::<u8, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::U32 => tensor.data.with_slice::<u32, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::U64 => tensor.data.with_slice::<u64, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            DenseKind::Bool => tensor.data.with_slice::<bool, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
            }),
            _ => None,
        }
        .unwrap_or(false);
        if !aligned_and_sized {
            return fail(
                state,
                "compact field backing storage failed length, alignment, or value check",
            );
        }
        handle
    })
}

/// The message of the latest compact field view validation failure: () -> text handle.
///
/// # Safety
/// The arena is live for this call.
pub(super) unsafe extern "C" fn compact_field_failure(arena: *const Arena) -> i64 {
    // SAFETY: arena is live for this call.
    let arena = unsafe { &*arena };
    let message = with_bridge(arena, |state| {
        state
            .compact_field_failure
            .take()
            .unwrap_or("compact field backing validation failed")
    });
    super::text_cell(message.as_bytes())
}

/// Borrow the existing contiguous FP64 allocation for a checked host loop.
/// # Safety
/// The arena and rank extents are live. Generated code may only use this result
/// while the handle is rooted and no effect can change storage or residency.
pub(super) unsafe extern "C" fn tensor_f64_loop_base(
    arena: *const Arena,
    handle: i64,
    dims: *const i64,
    rank: u64,
    writable: i32,
) -> *mut f64 {
    // SAFETY: the shape is a compiler-owned stack array for this call.
    let (arena, dims) = unsafe { (&*arena, std::slice::from_raw_parts(dims, rank as usize)) };
    with_bridge(arena, |state| {
        let tensor = state.tensors.get(handle)?;
        let tensor = tensor.try_borrow().ok()?;
        if tensor.shape != dims
            || tensor.device_residency().is_some()
            || !tensor.is_dense_row_major()
            || tensor.data.is_empty()
            || tensor.logical_len()? != tensor.data.len()
        {
            return None;
        }
        tensor.data.f64_loop_base(writable != 0)
    })
    .unwrap_or(std::ptr::null_mut())
}

//! Host loop backing, fixed-coordinate fallback, and compact/masked field view symbols for the JIT.
use super::{Arena, cells, device, with_bridge};
use radix_mir_values::dense::DenseKind;

pub(super) fn symbols() -> [(&'static str, *const u8); 8] {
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
        (
            device::TENSOR_VALIDATE_MASKED_FIELD.name,
            tensor_validate_masked_field as *const u8,
        ),
        (
            device::MASKED_FIELD_FAILURE.name,
            masked_field_failure as *const u8,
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

/// Validate a rank-1 contiguous dense tensor backing for a zero-copy compact
/// field view without allocating:
/// `(handle, expected_kind, expected_len, elem_bytes, elem_align, cardinality_limit) -> handle`
/// (or `0` on failure).
/// When `cardinality_limit` is nonzero, the backing must be `u8`, `u32`, or `u64` and
/// every stored ordinal must be strictly less than `cardinality_limit as u64`.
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
    cardinality_limit: i64,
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
        if expected_kind == device::TENSOR_KIND_OPT {
            if cardinality_limit != 0 {
                return fail(
                    state,
                    "compact field cardinality limit requires unsigned integer backing",
                );
            }
            let Some(tensor_rc) = state.tensors.get(handle) else {
                return fail(
                    state,
                    "compact field backing tensor is not initialized or live",
                );
            };
            let Ok(tensor) = tensor_rc.try_borrow() else {
                return fail(state, "compact field backing tensor is mutably borrowed");
            };
            if tensor.shape.as_slice() != [expected_len]
                || tensor.strides.as_slice() != [1]
                || tensor.offset != 0
            {
                return fail(
                    state,
                    "compact field backing tensor extent or stride mismatch",
                );
            }
            if !tensor.optional_elements || tensor.data.len() != expected_len_usize {
                return fail(state, "compact field backing tensor element kind mismatch");
            }
            return handle;
        }
        let Some(want_kind) = dense_scalar_kind(expected_kind) else {
            return fail(state, "compact field element kind is unsupported");
        };
        let limit = cardinality_limit as u64;
        if limit != 0 && !matches!(want_kind, DenseKind::U8 | DenseKind::U32 | DenseKind::U64) {
            return fail(
                state,
                "compact field cardinality limit requires unsigned integer backing",
            );
        }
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
                    && (limit == 0 || values.iter().all(|&v| u64::from(v) < limit))
            }),
            DenseKind::U32 => tensor.data.with_slice::<u32, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
                    && (limit == 0 || values.iter().all(|&v| u64::from(v) < limit))
            }),
            DenseKind::U64 => tensor.data.with_slice::<u64, _>(|values| {
                values.len() == expected_len_usize
                    && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
                    && (limit == 0 || values.iter().all(|&v| v < limit))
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

fn check_contiguous_row_major_strides(shape: &[i64], strides: &[isize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1_isize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if stride != expected {
            return false;
        }
        let Ok(dim_isize) = isize::try_from(dim) else {
            return false;
        };
        let Some(next) = expected.checked_mul(dim_isize) else {
            return false;
        };
        expected = next;
    }
    true
}

fn check_dense_scalar_data(
    data: &radix_mir_values::dense::DenseCell,
    want_kind: DenseKind,
    expected_len: usize,
    elem_align: usize,
) -> bool {
    match want_kind {
        DenseKind::F32 => data.with_slice::<f32, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::F64 => data.with_slice::<f64, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::I32 => data.with_slice::<i32, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::I64 => data.with_slice::<i64, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::U8 => data.with_slice::<u8, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::U32 => data.with_slice::<u32, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::U64 => data.with_slice::<u64, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        DenseKind::Bool => data.with_slice::<bool, _>(|values| {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }),
        _ => None,
    }
    .unwrap_or(false)
}

/// Validate an observation record's `(values, valid)` dense scalar tensors for a
/// zero-copy rectangular masked field view without allocating:
/// `(values_handle, valid_handle, expected_kind, elem_bytes, elem_align, shape_ptr, shape_len, mask_ptr, mask_len) -> 1|0`.
///
/// # Safety
/// The arena is live. When `shape_len > 0`, `shape_ptr` points to `shape_len` initialized
/// `i64` words. When `mask_len > 0`, `mask_ptr` points to `mask_len` initialized bytes.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn tensor_validate_masked_field(
    arena: *const Arena,
    values_handle: i64,
    valid_handle: i64,
    expected_kind: i64,
    elem_bytes: i64,
    elem_align: i64,
    shape_ptr: *const i64,
    shape_len: i64,
    mask_ptr: *const u8,
    mask_len: i64,
) -> i64 {
    // SAFETY: arena is live for this call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let fail = |state: &mut super::BridgeState, msg: &'static str| -> i64 {
            state.masked_field_failure = Some(msg);
            0
        };
        let Some(rank) = usize::try_from(shape_len).ok().filter(|&r| r > 0) else {
            return fail(state, "masked field rank must be at least 1");
        };
        if shape_ptr.is_null() {
            return fail(state, "masked field shape pointer is null");
        }
        // SAFETY: caller guarantees `shape_ptr` covers `rank` initialized `i64` words.
        let expected_shape = unsafe { std::slice::from_raw_parts(shape_ptr, rank) };
        let mut expected_capacity: usize = 1;
        for &dim in expected_shape {
            let Some(dim_usize) = usize::try_from(dim).ok() else {
                return fail(
                    state,
                    "masked field extent is negative or overflows host index range",
                );
            };
            let Some(next) = expected_capacity.checked_mul(dim_usize) else {
                return fail(state, "masked field capacity overflows host index range");
            };
            expected_capacity = next;
        }
        let Some(elem_bytes_usize) = usize::try_from(elem_bytes).ok().filter(|&b| b > 0) else {
            return fail(state, "masked field element size is invalid");
        };
        let Some(elem_align_usize) = usize::try_from(elem_align)
            .ok()
            .filter(|&a| a.is_power_of_two())
        else {
            return fail(state, "masked field element alignment is invalid");
        };
        let Some(total_bytes) = expected_capacity.checked_mul(elem_bytes_usize) else {
            return fail(state, "masked field byte count overflows");
        };
        if isize::try_from(total_bytes).is_err() {
            return fail(
                state,
                "masked field byte count overflows host address range",
            );
        }
        let expected_mask_len = expected_capacity.div_ceil(8);
        let Some(mask_len_usize) = usize::try_from(mask_len).ok() else {
            return fail(state, "masked field mask length is invalid");
        };
        if mask_len_usize != expected_mask_len {
            return fail(state, "masked field mask length mismatch");
        }
        let expected_mask: &[u8] = if mask_len_usize == 0 {
            &[]
        } else {
            if mask_ptr.is_null() {
                return fail(state, "masked field mask pointer is null");
            }
            // SAFETY: caller guarantees `mask_ptr` covers `mask_len_usize` initialized bytes.
            unsafe { std::slice::from_raw_parts(mask_ptr, mask_len_usize) }
        };
        let Some(want_kind) = dense_scalar_kind(expected_kind) else {
            return fail(state, "masked field element kind is unsupported");
        };
        let Some(values_rc) = state.tensors.get(values_handle) else {
            return fail(
                state,
                "masked field values tensor is not initialized or live",
            );
        };
        let Ok(values_tensor) = values_rc.try_borrow() else {
            return fail(state, "masked field values tensor is mutably borrowed");
        };
        if !values_tensor.is_dense_row_major()
            || values_tensor.offset != 0
            || values_tensor.shape.as_slice() != expected_shape
            || !check_contiguous_row_major_strides(expected_shape, values_tensor.strides.as_slice())
        {
            return fail(state, "masked field values tensor shape or stride mismatch");
        }
        if values_tensor.data.kind() != Some(want_kind) {
            return fail(state, "masked field values tensor element kind mismatch");
        }
        if !check_dense_scalar_data(
            &values_tensor.data,
            want_kind,
            expected_capacity,
            elem_align_usize,
        ) {
            return fail(
                state,
                "masked field values storage failed length, alignment, or value check",
            );
        }
        let Some(valid_rc) = state.tensors.get(valid_handle) else {
            return fail(
                state,
                "masked field valid mask tensor is not initialized or live",
            );
        };
        let Ok(valid_tensor) = valid_rc.try_borrow() else {
            return fail(state, "masked field valid mask tensor is mutably borrowed");
        };
        if !valid_tensor.is_dense_row_major()
            || valid_tensor.offset != 0
            || valid_tensor.shape.as_slice() != expected_shape
            || !check_contiguous_row_major_strides(expected_shape, valid_tensor.strides.as_slice())
        {
            return fail(
                state,
                "masked field valid mask tensor shape or stride mismatch",
            );
        }
        if valid_tensor.data.kind() != Some(DenseKind::Bool) {
            return fail(
                state,
                "masked field valid mask tensor element kind must be bool",
            );
        }
        let mask_ok = valid_tensor
            .data
            .with_slice::<bool, _>(|valid_values| {
                valid_values.len() == expected_capacity
                    && valid_values.iter().enumerate().all(|(pos, &actual)| {
                        let expected = ((expected_mask[pos >> 3] >> (pos & 7)) & 1) != 0;
                        actual == expected
                    })
            })
            .unwrap_or(false);
        if !mask_ok {
            return fail(
                state,
                "masked field validity mask does not agree with domain membership",
            );
        }
        1
    })
}

/// The message of the latest masked field view validation failure: () -> text handle.
///
/// # Safety
/// The arena is live for this call.
pub(super) unsafe extern "C" fn masked_field_failure(arena: *const Arena) -> i64 {
    // SAFETY: arena is live for this call.
    let arena = unsafe { &*arena };
    let message = with_bridge(arena, |state| {
        state
            .masked_field_failure
            .take()
            .unwrap_or("masked field backing validation failed")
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

//! Host loop backing and fixed-coordinate fallback symbols for the JIT.
use super::{Arena, cells, device, with_bridge};

pub(super) fn symbols() -> [(&'static str, *const u8); 4] {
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
    ]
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

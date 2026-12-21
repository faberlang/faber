//! Core CPU tensor `faber-rt-v1` facade exports over `runtime/clif/src/tensor*.rs`.
//!
//! Every exported function that returns a tensor handle pins that handle on the
//! active run [`Arena`] via [`pin_handle`] so direct-ISA (`radix-lir-lower`)
//! callers need no shadow root stack: `TensorHost` lives on the root arena and
//! drops cleanly on arena teardown.
//!
//! List-shaped parameters and results use [`RtArray`] (unwrapping `(*arr).list`
//! on input and wrapping `arena.put(RtArray { elem_tag, list })` on output), and
//! byte buffers use the standard 8-byte-aligned `[len: i64 LE, bytes...]` handle.

use crate::arena::{Arena, ArenaPointer, arena_ref};
use crate::dynamic::__faber_clif_v1_dyn_box;
use crate::list::{List, list_new_from, list_ref};
use crate::rt_v1::{RtArray, length_prefixed_bytes};
use crate::tensor::{
    __faber_clif_v1_sparse_nonzero_count, __faber_clif_v1_tensor_arithmetic,
    __faber_clif_v1_tensor_copy_into, __faber_clif_v1_tensor_create,
    __faber_clif_v1_tensor_create_lanes, __faber_clif_v1_tensor_duplicate,
    __faber_clif_v1_tensor_empty, __faber_clif_v1_tensor_expand, __faber_clif_v1_tensor_extent,
    __faber_clif_v1_tensor_extremum, __faber_clif_v1_tensor_fill, __faber_clif_v1_tensor_fill_row,
    __faber_clif_v1_tensor_flat_failure, __faber_clif_v1_tensor_flatten,
    __faber_clif_v1_tensor_fma, __faber_clif_v1_tensor_from_bytes,
    __faber_clif_v1_tensor_from_flat, __faber_clif_v1_tensor_get, __faber_clif_v1_tensor_get_opt,
    __faber_clif_v1_tensor_index, __faber_clif_v1_tensor_index_unchecked,
    __faber_clif_v1_tensor_ldexp_scalar, __faber_clif_v1_tensor_ldexp_tensor,
    __faber_clif_v1_tensor_length, __faber_clif_v1_tensor_lift,
    __faber_clif_v1_tensor_limes_builtin, __faber_clif_v1_tensor_map, __faber_clif_v1_tensor_map2,
    __faber_clif_v1_tensor_materialize, __faber_clif_v1_tensor_matmul, __faber_clif_v1_tensor_mean,
    __faber_clif_v1_tensor_method, __faber_clif_v1_tensor_narrow_checked,
    __faber_clif_v1_tensor_narrow_failure, __faber_clif_v1_tensor_pin, __faber_clif_v1_tensor_rank,
    __faber_clif_v1_tensor_reshape, __faber_clif_v1_tensor_rows, __faber_clif_v1_tensor_select,
    __faber_clif_v1_tensor_set, __faber_clif_v1_tensor_set_index_unchecked,
    __faber_clif_v1_tensor_shape, __faber_clif_v1_tensor_shape_check,
    __faber_clif_v1_tensor_shape_size, __faber_clif_v1_tensor_shaped_compare,
    __faber_clif_v1_tensor_shift, __faber_clif_v1_tensor_slice, __faber_clif_v1_tensor_slice_nd,
    __faber_clif_v1_tensor_slice_view_copy_into, __faber_clif_v1_tensor_store,
    __faber_clif_v1_tensor_sum, __faber_clif_v1_tensor_transpose,
    __faber_clif_v1_tensor_unbacked_seed, __faber_clif_v1_tensor_whole_eq, DenseKind, host,
};
use crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes;
use crate::tensor_routed::__faber_clif_v1_tensor_routed_contraction;
use crate::tensor_scaled::__faber_clif_v1_tensor_scaled_contraction;
use crate::tensor_topk::__faber_clif_v1_tensor_topk;
use crate::text::text_new;
use crate::values::{
    Present, TAG_BITS, TAG_BOOL, TAG_COMPLEX, TAG_FLOAT, TAG_FLOAT32, TAG_INT, TAG_OPT, TAG_TENSOR,
    TAG_TENSOR_VALUE, TAG_TEXT, TAG_U64, list_text_with,
};
use crate::with_tokens;

#[inline]
fn pin_handle(arena: *const Arena, handle: i64) -> i64 {
    if handle != 0 {
        // SAFETY: `arena` is the live root arena for the active run.
        unsafe { __faber_clif_v1_tensor_pin(arena, handle) };
    }
    handle
}

#[inline]
unsafe fn unwrap_list(arena: *const Arena, array: *mut RtArray) -> *mut List {
    match unsafe { array.as_ref() } {
        Some(rt) if !rt.list.is_null() => rt.list,
        _ => list_new_from(arena, &[]),
    }
}

#[inline]
fn wrap_array(arena: *const Arena, elem_tag: i32, list: *mut List) -> *mut RtArray {
    arena.put(RtArray { elem_tag, list })
}

fn alloc_bytes_handle(arena: *const Arena, raw: &[u8]) -> *const u8 {
    let total = size_of::<i64>().saturating_add(raw.len());
    let ptr = arena_ref(arena).alloc_raw(total, align_of::<i64>());
    let len_i64 = i64::try_from(raw.len()).unwrap_or(i64::MAX);
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<i64>(), len_i64);
        if !raw.is_empty() {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr.add(size_of::<i64>()), raw.len());
        }
    }
    ptr.cast_const()
}

fn bytes_handle_to_list(arena: *const Arena, bytes: *const u8) -> *mut List {
    let raw = unsafe { length_prefixed_bytes(bytes) };
    let cells: Vec<(i32, i64)> = raw.iter().map(|&b| (TAG_BITS, i64::from(b))).collect();
    list_new_from(arena, &cells)
}

fn list_to_bytes_handle(arena: *const Arena, list: *const List) -> *const u8 {
    if list.is_null() {
        return alloc_bytes_handle(arena, &[]);
    }
    let items = unsafe { list_ref(list) }.items.as_slice();
    let raw: Vec<u8> = items
        .iter()
        .map(|&(_, bits)| bits.to_le_bytes()[0])
        .collect();
    alloc_bytes_handle(arena, &raw)
}

fn dense_kind_tag(kind: DenseKind) -> i32 {
    match kind {
        DenseKind::F32 => TAG_FLOAT32,
        DenseKind::F64 => TAG_FLOAT,
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => TAG_INT,
        DenseKind::U64 => TAG_U64,
        DenseKind::Bool => TAG_BOOL,
        DenseKind::Text => TAG_TEXT,
        DenseKind::Opt => TAG_OPT,
        DenseKind::Cf32 | DenseKind::Cf64 => TAG_COMPLEX,
    }
}

// ---------------------------------------------------------------------------
// 1. Creation & conversion
// ---------------------------------------------------------------------------

/// Allocate and pin an empty rank-zero tensor: `(arena) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_empty(arena: *const Arena) -> i64 {
    pin_handle(arena, unsafe { __faber_clif_v1_tensor_empty(arena) })
}

/// Create and pin a tensor filled from one tagged cell:
/// `(arena, fill_tag, fill_bits, shape: *mut RtArray, kind) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `shape` is null or a live [`RtArray`] of `TAG_INT` extents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_create(
    arena: *const Arena,
    fill_tag: i32,
    fill_bits: i64,
    shape: *mut RtArray,
    kind: i64,
) -> i64 {
    let shape_list = unsafe { unwrap_list(arena, shape) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_create(arena, fill_tag, fill_bits, shape_list, kind)
    })
}

/// Fill a tensor in place (`copy == 0`) or return a filled copy (`copy != 0`):
/// `(arena, handle, value_tag, value_bits, copy) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_fill(
    arena: *const Arena,
    handle: i64,
    value_tag: i32,
    value_bits: i64,
    copy: i32,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_fill(arena, handle, value_tag, value_bits, copy)
    })
}

/// Create and pin a vector-lane tensor:
/// `(arena, fill: *mut RtArray, shape: *mut RtArray, lane_kind, lanes) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `fill`/`shape` are null or live [`RtArray`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_create_lanes(
    arena: *const Arena,
    fill: *mut RtArray,
    shape: *mut RtArray,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    let fill_list = unsafe { unwrap_list(arena, fill) };
    let shape_list = unsafe { unwrap_list(arena, shape) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_create_lanes(arena, fill_list, shape_list, lane_kind, lanes)
    })
}

/// Build and pin a tensor from a flat [`RtArray`] of cells and a shape [`RtArray`]:
/// `(arena, flat, shape, kind, fill_tag, fill_bits, flags) -> handle`.
///
/// Returns `0` on exact element-count mismatch (call
/// [`__faber_rt_v1_tensor_flat_failure`] for the message). Bit 0 of `flags`
/// selects padded mode using `(fill_tag, fill_bits)`.
///
/// # Safety
///
/// `arena` is the live root arena and `flat`/`shape` are null or live [`RtArray`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_from_flat_cells(
    arena: *const Arena,
    flat: *mut RtArray,
    shape: *mut RtArray,
    kind: i64,
    fill_tag: i32,
    fill_bits: i64,
    flags: i32,
) -> i64 {
    let flat_list = unsafe { unwrap_list(arena, flat) };
    let shape_list = unsafe { unwrap_list(arena, shape) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena, flat_list, shape_list, kind, fill_tag, fill_bits, flags,
        )
    })
}

/// Decode a length-prefixed `[len: i64 LE, bytes...]` handle into a dense tensor:
/// `(arena, bytes, shape: *mut RtArray, kind, flags) -> handle`.
///
/// Returns `0` on byte-count mismatch.
///
/// # Safety
///
/// `arena` is the live root arena, `bytes` is null or a length-prefixed byte handle,
/// and `shape` is null or a live [`RtArray`] of `TAG_INT` extents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_from_bytes(
    arena: *const Arena,
    bytes: *const u8,
    shape: *mut RtArray,
    kind: i64,
    flags: i32,
) -> i64 {
    let byte_list = bytes_handle_to_list(arena, bytes);
    let shape_list = unsafe { unwrap_list(arena, shape) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_from_bytes(arena, byte_list, shape_list, kind, flags)
    })
}

/// Encode a dense `u32` or `f32` tensor into an 8-byte-aligned `[len: i64 LE, bytes...]` handle:
/// `(arena, handle, width, flags) -> bytes_ptr`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    width: i32,
    flags: i32,
) -> *const u8 {
    let list = unsafe { __faber_clif_v1_tensor_to_bytes(arena, handle, width, flags) };
    list_to_bytes_handle(arena, list)
}

/// Validate a tensor seed handle (`0` on the backed object runtime):
/// `(arena, handle) -> i64`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_unbacked_seed(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_unbacked_seed(arena, handle)
    })
}

/// Deep-copy and pin a tensor handle: `(arena, handle) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_duplicate(arena: *const Arena, handle: i64) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_duplicate(arena, handle)
    })
}

/// Materialize a view into contiguous dense storage and pin it: `(arena, handle) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_materialize(arena: *const Arena, handle: i64) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_materialize(arena, handle)
    })
}

/// Copy a tensor's logical cells into a fresh [`RtArray`] tagged with `tag`:
/// `(arena, handle, tag) -> *mut RtArray`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_flatten(
    arena: *const Arena,
    handle: i64,
    tag: i32,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, tag) };
    let elem_tag = unsafe { list_ref(list) }
        .items
        .as_slice()
        .first()
        .map_or(tag, |&(t, _)| t);
    wrap_array(arena, elem_tag, list)
}

/// Broadcast-expand a tensor to `shape` and pin the view:
/// `(arena, handle, shape: *mut RtArray) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena, `handle` names a registered tensor, and
/// `shape` is null or a live [`RtArray`] of `TAG_INT` extents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_expand(
    arena: *const Arena,
    handle: i64,
    shape: *mut RtArray,
) -> i64 {
    let shape_list = unsafe { unwrap_list(arena, shape) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_expand(arena, handle, shape_list)
    })
}

// ---------------------------------------------------------------------------
// 2. Metadata & shape
// ---------------------------------------------------------------------------

/// Return the total logical element count: `(arena, handle) -> count`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_length(arena: *const Arena, handle: i64) -> i64 {
    unsafe { __faber_clif_v1_tensor_length(arena, handle) }
}

/// Return the tensor rank (number of axes): `(arena, handle) -> rank`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_rank(arena: *const Arena, handle: i64) -> i64 {
    unsafe { __faber_clif_v1_tensor_rank(arena, handle) }
}

/// Return the extent along `axis`: `(arena, handle, axis) -> extent`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_extent(
    arena: *const Arena,
    handle: i64,
    axis: i32,
) -> i64 {
    unsafe { __faber_clif_v1_tensor_extent(arena, handle, axis) }
}

/// Return the tensor's extents as an [`RtArray`] of `TAG_INT` cells:
/// `(arena, handle) -> *mut RtArray`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_shape(
    arena: *const Arena,
    handle: i64,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_tensor_shape(arena, handle) };
    wrap_array(arena, TAG_INT, list)
}

/// Check tensor shape constraints described by `(descriptor, length)` against `arguments`:
/// `(arena, descriptor, length, arguments: *mut RtArray) -> i64`.
///
/// # Safety
///
/// `arena` is live, `descriptor` addresses `length` readable bytes, and
/// `arguments` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_shape_check(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut RtArray,
) -> i64 {
    let args_list = unsafe { unwrap_list(arena, arguments) };
    unsafe { __faber_clif_v1_tensor_shape_check(arena, descriptor, length, args_list) }
}

/// Compute the element count for shape descriptor `(descriptor, length)` with `arguments`:
/// `(arena, descriptor, length, arguments: *mut RtArray) -> u64`.
///
/// # Safety
///
/// `arena` is live, `descriptor` addresses `length` readable bytes, and
/// `arguments` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_shape_size(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut RtArray,
) -> u64 {
    let args_list = unsafe { unwrap_list(arena, arguments) };
    unsafe { __faber_clif_v1_tensor_shape_size(arena, descriptor, length, args_list) }
}

/// Reshape a tensor to `shape` and pin the resulting handle:
/// `(arena, handle, shape: *mut RtArray) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `shape` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_reshape(
    arena: *const Arena,
    handle: i64,
    shape: *mut RtArray,
) -> i64 {
    let shape_list = unsafe { unwrap_list(arena, shape) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_reshape(arena, handle, shape_list)
    })
}

/// Transpose a rank-2 tensor and pin the resulting handle: `(arena, handle) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_transpose(arena: *const Arena, handle: i64) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_transpose(arena, handle)
    })
}

// ---------------------------------------------------------------------------
// 3. Element access, indexing & slicing
// ---------------------------------------------------------------------------

/// Read one element by multi-axis coordinate [`RtArray`]:
/// `(arena, handle, index: *mut RtArray) -> raw_bits`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `index` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_get(
    arena: *const Arena,
    handle: i64,
    index: *mut RtArray,
) -> i64 {
    let index_list = unsafe { unwrap_list(arena, index) };
    unsafe { __faber_clif_v1_tensor_get(arena, handle, index_list) }
}

/// Checked optional element read by multi-axis coordinate [`RtArray`]:
/// `(arena, handle, index: *mut RtArray) -> opt_handle_bits`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `index` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_get_opt(
    arena: *const Arena,
    handle: i64,
    index: *mut RtArray,
) -> i64 {
    let index_list = unsafe { unwrap_list(arena, index) };
    unsafe { __faber_clif_v1_tensor_get_opt(arena, handle, index_list) }
}

/// Read one element by flat logical index with bounds checking:
/// `(arena, handle, index) -> raw_bits`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    unsafe { __faber_clif_v1_tensor_index(arena, handle, index) }
}

/// Read one element by flat logical index without bounds checking:
/// `(arena, handle, index) -> raw_bits`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `index` is in bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    unsafe { __faber_clif_v1_tensor_index_unchecked(arena, handle, index) }
}

/// Write one element by multi-axis coordinate [`RtArray`]:
/// `(arena, handle, index: *mut RtArray, value_tag, value_bits) -> ()`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `index` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut RtArray,
    value_tag: i32,
    value_bits: i64,
) {
    let index_list = unsafe { unwrap_list(arena, index) };
    unsafe { __faber_clif_v1_tensor_set(arena, handle, index_list, value_tag, value_bits) };
}

/// Write one element by flat logical index without bounds checking:
/// `(arena, handle, index, value_bits) -> ()`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `index` is in bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_set_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
    value_bits: i64,
) {
    unsafe { __faber_clif_v1_tensor_set_index_unchecked(arena, handle, index, value_bits) };
}

/// Checked narrowing/storage conversion into target kind `code`:
/// `(arena, handle, code, suffix, length) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `suffix` addresses
/// `length` readable bytes (or is null when `length == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_store(
    arena: *const Arena,
    handle: i64,
    code: i64,
    suffix: *const u8,
    length: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_store(arena, handle, code, suffix, length)
    })
}

/// Slice a tensor along its leading axis and pin the view:
/// `(arena, handle, start, end, step) -> handle`.
///
/// # Safety
///
/// `arena` is the live root arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_slice(
    arena: *const Arena,
    handle: i64,
    start: i64,
    end: i64,
    step: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_slice(arena, handle, start, end, step)
    })
}

/// Multi-axis slice producing a pinned view:
/// `(arena, handle, starts, ends, steps, keeps, inclusives) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and descriptor arguments
/// are null or live [`RtArray`] handles.
#[unsafe(no_mangle)]
#[expect(
    clippy::too_many_arguments,
    reason = "C ABI mirror of __faber_clif_v1_tensor_slice_nd"
)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_slice_nd(
    arena: *const Arena,
    handle: i64,
    starts: *mut RtArray,
    ends: *mut RtArray,
    steps: *mut RtArray,
    keeps: *mut RtArray,
    inclusives: *mut RtArray,
) -> i64 {
    let starts = unsafe { unwrap_list(arena, starts) };
    let ends = unsafe { unwrap_list(arena, ends) };
    let steps = unsafe { unwrap_list(arena, steps) };
    let keeps = unsafe { unwrap_list(arena, keeps) };
    let inclusives = unsafe { unwrap_list(arena, inclusives) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_slice_nd(arena, handle, starts, ends, steps, keeps, inclusives)
    })
}

/// Row-wise operation (softmax, RMSNorm, LayerNorm, gather, etc.) returning a pinned tensor:
/// `(arena, handle, operation, axis, epsilon, gamma, beta) -> handle`.
///
/// # Safety
///
/// `arena` is live and `handle` (plus any nonzero `gamma`/`beta`) names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_rows(
    arena: *const Arena,
    handle: i64,
    operation: i64,
    axis: i64,
    epsilon: f64,
    gamma: i64,
    beta: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_rows(arena, handle, operation, axis, epsilon, gamma, beta)
    })
}

/// Fill a tensor from a row tensor in place (`copy == 0`) or into a pinned copy (`copy != 0`):
/// `(arena, handle, fill, copy) -> handle`.
///
/// # Safety
///
/// `arena` is live and both `handle` and `fill` name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_fill_row(
    arena: *const Arena,
    handle: i64,
    fill: i64,
    copy: i32,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_fill_row(arena, handle, fill, copy)
    })
}

/// Copy `source` cells into matching `destination` storage in place:
/// `(arena, destination, source) -> ()`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_copy_into(
    arena: *const Arena,
    destination: i64,
    source: i64,
) {
    unsafe { __faber_clif_v1_tensor_copy_into(arena, destination, source) };
}

/// Copy `source` cells into a leading-axis window of `base`:
/// `(arena, base, leading_index, leading_extent, source) -> ()`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_slice_view_copy_into(
    arena: *const Arena,
    base: i64,
    leading_index: i64,
    leading_extent: i64,
    source: i64,
) {
    unsafe {
        __faber_clif_v1_tensor_slice_view_copy_into(
            arena,
            base,
            leading_index,
            leading_extent,
            source,
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Arithmetic, lift, compare, reductions & contractions
// ---------------------------------------------------------------------------

/// Elementwise tensor arithmetic producing a pinned tensor handle:
/// `(arena, op, left_tag, left_bits, right_tag, right_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and any `TAG_TENSOR` operand names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_arithmetic(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_arithmetic(
            arena, op, left_tag, left_bits, right_tag, right_bits, kind,
        )
    })
}

/// Elementwise binary/broadcast lift producing a pinned tensor handle:
/// `(arena, op, left_tag, left_bits, right_tag, right_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and any `TAG_TENSOR` operand names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_lift(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_lift(arena, op, left_tag, left_bits, right_tag, right_bits, kind)
    })
}

/// Shaped comparison across tensor/scalar operands:
/// `(arena, op_code, left_tag, left_bits, right_tag, right_bits) -> i8`.
///
/// # Safety
///
/// `arena` is live and any `TAG_TENSOR` operand names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_shaped_compare(
    arena: *const Arena,
    op_code: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
) -> i8 {
    unsafe {
        __faber_clif_v1_tensor_shaped_compare(
            arena, op_code, left_tag, left_bits, right_tag, right_bits,
        )
    }
}

/// Elementwise fused multiply-add producing a pinned tensor handle:
/// `(arena, a_handle, b_handle, c_handle, code) -> handle`.
///
/// # Safety
///
/// `arena` is live and all three handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_fma(
    arena: *const Arena,
    a_handle: i64,
    b_handle: i64,
    c_handle: i64,
    code: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_fma(arena, a_handle, b_handle, c_handle, code)
    })
}

/// Conditional elementwise select (`mask ? then : else`) producing a pinned tensor handle:
/// `(arena, mask_tag, mask_bits, then_tag, then_bits, else_tag, else_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and any `TAG_TENSOR` operand names a registered tensor.
#[unsafe(no_mangle)]
#[expect(
    clippy::too_many_arguments,
    reason = "C ABI mirror of __faber_clif_v1_tensor_select"
)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_select(
    arena: *const Arena,
    mask_tag: i32,
    mask_bits: i64,
    then_tag: i32,
    then_bits: i64,
    else_tag: i32,
    else_bits: i64,
    kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_select(
            arena, mask_tag, mask_bits, then_tag, then_bits, else_tag, else_bits, kind,
        )
    })
}

/// Create a shifted tensor view with offsets from `shift` and pin it:
/// `(arena, handle, shift: *mut RtArray) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `shift` is null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_shift(
    arena: *const Arena,
    handle: i64,
    shift: *mut RtArray,
) -> i64 {
    let shift_list = unsafe { unwrap_list(arena, shift) };
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_shift(arena, handle, shift_list)
    })
}

/// Scale a floating tensor by a scalar power of two and pin the result:
/// `(arena, left_handle, k_bits, unsigned_exp, code) -> handle`.
///
/// # Safety
///
/// `arena` is live and `left_handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_ldexp_scalar(
    arena: *const Arena,
    left_handle: i64,
    k_bits: i64,
    unsigned_exp: i32,
    code: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_ldexp_scalar(arena, left_handle, k_bits, unsigned_exp, code)
    })
}

/// Scale a floating tensor by a tensor of integer exponents and pin the result:
/// `(arena, left_handle, right_handle, unsigned_exp, code) -> handle`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_ldexp_tensor(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    unsigned_exp: i32,
    code: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_ldexp_tensor(arena, left_handle, right_handle, unsigned_exp, code)
    })
}

/// Apply unary tensor math op `op` with result kind `code` and pin the result:
/// `(arena, handle, op, code) -> handle`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_map(
    arena: *const Arena,
    handle: i64,
    op: i64,
    code: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_map(arena, handle, op, code)
    })
}

/// Apply binary tensor math op `op` with result kind `code` and pin the result:
/// `(arena, left_handle, right_handle, op, code) -> handle`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_map2(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    op: i64,
    code: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_map2(arena, left_handle, right_handle, op, code)
    })
}

/// Rank-extending tensor method lift producing a pinned tensor handle:
/// `(arena, op, left_tag, left_bits, right_tag, right_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and any `TAG_TENSOR` operand names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_method(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_method(arena, op, left_tag, left_bits, right_tag, right_bits, kind)
    })
}

/// Matrix multiplication producing a pinned tensor handle:
/// `(arena, left, right, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_matmul(
    arena: *const Arena,
    left: i64,
    right: i64,
    kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_matmul(arena, left, right, kind)
    })
}

/// Sum all elements of a tensor under result kind `kind`:
/// `(arena, handle, kind) -> raw_bits`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_sum(
    arena: *const Arena,
    handle: i64,
    kind: i64,
) -> i64 {
    unsafe { __faber_clif_v1_tensor_sum(arena, handle, kind) }
}

/// Mean of all logical elements as `f64` (empty yields `NaN`):
/// `(arena, handle) -> f64`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_mean(arena: *const Arena, handle: i64) -> f64 {
    unsafe { __faber_clif_v1_tensor_mean(arena, handle) }
}

/// Maximum (`maximum != 0`) or minimum (`maximum == 0`) element as an optional [`Present`]:
/// `(arena, handle, maximum, identity) -> *const Present`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `identity` is null or a live [`Present`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_extremum(
    arena: *const Arena,
    handle: i64,
    maximum: i32,
    identity: *const Present,
) -> *const Present {
    unsafe { __faber_clif_v1_tensor_extremum(arena, handle, maximum, identity) }
}

/// Select top-`k` values and `u32` axis-local indices along `axis`:
/// `(arena, handle, k, axis, descending) -> *mut RtArray` (`elem_tag = TAG_TENSOR`).
///
/// Both returned tensor handles `[values, indices]` are pinned on `arena`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_topk(
    arena: *const Arena,
    handle: i64,
    k: i64,
    axis: i64,
    descending: i8,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_tensor_topk(arena, handle, k, axis, descending) };
    for &(tag, bits) in unsafe { list_ref(list) }.items.as_slice() {
        if tag == TAG_TENSOR {
            pin_handle(arena, bits);
        }
    }
    wrap_array(arena, TAG_TENSOR, list)
}

/// Attach a built-in edge policy (`0 = Clamp`, `1 = Reflect`, `2 = Wrap`) and pin the view:
/// `(arena, handle, policy) -> handle`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_limes_builtin(
    arena: *const Arena,
    handle: i64,
    policy: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_limes_builtin(arena, handle, policy)
    })
}

/// Checked narrowing conversion returning a pinned handle or `0` on failure:
/// `(arena, handle, code) -> handle`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_narrow_checked(
    arena: *const Arena,
    handle: i64,
    code: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_narrow_checked(arena, handle, code)
    })
}

/// Return the message from the most recent failed `narrow_checked` as a text handle:
/// `(arena) -> text_ptr`.
///
/// # Safety
///
/// `arena` is the live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_narrow_failure(arena: *const Arena) -> *const u8 {
    let raw = unsafe { __faber_clif_v1_tensor_narrow_failure(arena) };
    std::ptr::with_exposed_provenance(usize::try_from(raw).unwrap_or(0))
}

/// Return the message from the most recent failed `from_flat_cells` as a text handle:
/// `(arena) -> text_ptr`.
///
/// # Safety
///
/// `arena` is the live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_flat_failure(arena: *const Arena) -> *const u8 {
    let raw = unsafe { __faber_clif_v1_tensor_flat_failure(arena) };
    std::ptr::with_exposed_provenance(usize::try_from(raw).unwrap_or(0))
}

/// Fused block-scaled contraction producing a pinned tensor handle:
/// `(arena, peer, weights, scales, biases, orientation, groups, expected_group_width, result_kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and operand handles (with `biases == 0` for absent bias) name registered tensors.
#[unsafe(no_mangle)]
#[expect(
    clippy::too_many_arguments,
    reason = "C ABI mirror of __faber_clif_v1_tensor_scaled_contraction"
)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_scaled_contraction(
    arena: *const Arena,
    peer: i64,
    weights: i64,
    scales: i64,
    biases: i64,
    orientation: i64,
    groups: i64,
    expected_group_width: i64,
    result_kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_scaled_contraction(
            arena,
            peer,
            weights,
            scales,
            biases,
            orientation,
            groups,
            expected_group_width,
            result_kind,
        )
    })
}

/// Routed expert contraction producing a pinned tensor handle:
/// `(arena, bank, ids, gates, x, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live and all four handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_routed_contraction(
    arena: *const Arena,
    bank: i64,
    ids: i64,
    gates: i64,
    x: i64,
    kind: i64,
) -> i64 {
    pin_handle(arena, unsafe {
        __faber_clif_v1_tensor_routed_contraction(arena, bank, ids, gates, x, kind)
    })
}

// ---------------------------------------------------------------------------
// 5. Sparse count, equality, display & valor boxing
// ---------------------------------------------------------------------------

/// Count nonzero logical cells (dense or packed): `(arena, handle) -> count`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_sparse_nonzero_count(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    unsafe { __faber_clif_v1_sparse_nonzero_count(arena, handle) }
}

/// Whole-tensor shape and element equality: `(arena, left, right) -> i8`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_whole_eq(
    arena: *const Arena,
    left: i64,
    right: i64,
) -> i8 {
    unsafe { __faber_clif_v1_tensor_whole_eq(arena, left, right) }
}

/// Format a dense tensor handle as text matching CLIF display output:
/// `(arena, handle) -> text_ptr`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_tensor_format(
    arena: *const Arena,
    handle: i64,
) -> *const u8 {
    let elem_tag = dense_kind_tag(unsafe { host(arena) }.get(handle).kind());
    let flat = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, elem_tag) };
    let rendered = with_tokens(arena, |tokens| {
        list_text_with(unsafe { list_ref(flat) }, false, tokens)
    });
    text_new(arena, rendered.as_bytes())
}

/// Box a dense tensor handle into an arena-owned `Present` tagged `TAG_TENSOR_VALUE`
/// (with open-data flattened cell list, matching `dynamic.rs`):
/// `(arena, handle) -> *mut Present`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_valor_tensor(
    arena: *const Arena,
    handle: i64,
) -> *mut Present {
    let elem_tag = dense_kind_tag(unsafe { host(arena) }.get(handle).kind());
    let flat = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, elem_tag) };
    let normalized: Vec<(i32, i64)> = unsafe { list_ref(flat) }
        .items
        .as_slice()
        .iter()
        .map(|&(t, b)| match t {
            TAG_FLOAT32 => (TAG_FLOAT, b),
            TAG_U64 if b >= 0 => (TAG_INT, b),
            _ => (t, b),
        })
        .collect();
    let boxed_list = list_new_from(arena, &normalized);
    unsafe { __faber_clif_v1_dyn_box(arena, TAG_TENSOR_VALUE, boxed_list as i64) }.cast_mut()
}

#[cfg(test)]
#[path = "rt_v1_tensor_test.rs"]
mod tests;

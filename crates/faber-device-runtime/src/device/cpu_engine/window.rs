//! CPU tensor views and write capture for private shard and halo windows.
//!
//! A launch binds only a resident byte interval but supplies the full logical tensor shape.
//! Decoding checks element alignment and logical bounds, copies only the resident bytes, and
//! gives the runner global row-major coordinates through a negative element offset. Coordinates
//! outside the allocation remain inaccessible; no full-logical-size allocation is made here.
//!
//! Capture requires the original shape, strides and origin, then diffs whole elements against
//! the launch snapshot. Halo bytes may be read, but changed elements must lie in the launch's
//! owned lane interval. Returned `BufferedWrite` offsets are relative to the resident binding,
//! not the logical tensor. The parent `cpu_engine` executes lanes and publishes these writes
//! through `workspace::record_buffered_writes`; ordinary full-buffer launches use `workspace`.
//!
//! Missing descriptors, invalid extents, rebinding and out-of-ownership writes return `String`
//! errors to the chunk executor. This module allocates runner storage but does not publish
//! writes, emit diagnostics, access files or launch processes.

// The interpreted lane path of the CPU engine is retired (the native executor is the only
// launch path), and the cluster client ran the host program on the interpreter; their scaffolding
// is unreachable until it is deleted.
#![allow(dead_code)]

use super::{
    BufferedWrite, CpuKernel, CpuParam, DenseStorage, ElementKind, LaunchContext, Rc, RefCell,
    TensorValue, Value, changed_element_ranges, dense_kind_of, encode_backing,
    tensor_element_count,
};

/// Decode one resident binding as a globally indexed tensor with the supplied logical `shape`.
///
/// `argument` is the kernel parameter/binding index. The caller must supply a nonzero-width
/// element kind and the matching window descriptor and shape from this launch. The result owns
/// a copy of the resident bytes, with logical strides and an origin adjusted to the window.
///
/// # Errors
/// Returns an error for an absent window/buffer, a negative or overflowing shape, inconsistent
/// logical byte size, partial elements, an interval outside the logical tensor, or a runner
/// storage/stride/offset that cannot be represented.
///
/// # Panics
/// A zero-width kind violates the codec precondition and can panic in alignment checks.
pub(super) fn decode_window_tensor(
    context: &LaunchContext,
    argument: usize,
    kind: ElementKind,
    shape: Vec<i64>,
) -> Result<Value, String> {
    let window = context
        .buffer_window(argument)
        .ok_or_else(|| format!("tensor argument {argument} has no private window"))?;
    decode_window_bytes(context.buffer(argument)?, window, argument, kind, shape)
}

/// Check the descriptor against the logical shape before constructing a permissive runner view.
/// The binding selects the resident slice; the descriptor's origin is in logical tensor bytes.
fn decode_window_bytes(
    bytes: &[u8],
    window: &radix_device_core::runtime::BufferWindow,
    argument: usize,
    kind: ElementKind,
    shape: Vec<i64>,
) -> Result<Value, String> {
    let width = kind.width();
    let logical = tensor_element_count(&shape)
        .map_err(str::to_owned)?
        .checked_mul(width)
        .ok_or_else(|| "private tensor logical extent overflows".to_owned())?;
    let origin =
        usize::try_from(window.origin_bytes).map_err(|_| "private tensor origin overflows")?;
    if u64::try_from(logical).ok() != Some(window.logical_bytes)
        || !origin.is_multiple_of(width)
        || !bytes.len().is_multiple_of(width)
        || origin
            .checked_add(bytes.len())
            .is_none_or(|end| end > logical)
    {
        return Err(format!(
            "tensor argument {argument} has invalid private extent"
        ));
    }
    let storage = match dense_kind_of(kind) {
        Some(dense) => {
            let len = bytes.len() / width;
            let mut storage = DenseStorage::zeros(dense, len);
            if !storage.write_le_bytes(0..len, bytes) {
                return Err(format!("tensor argument {argument} does not decode"));
            }
            storage
        }
        None => DenseStorage::Values(
            kind.decode(bytes)
                .map_err(|refusal| format!("tensor argument {argument}: {}", refusal.message))?,
        ),
    };
    let physical_len =
        i64::try_from(bytes.len() / width).map_err(|_| "private tensor length overflows")?;
    let tensor = TensorValue::try_contiguous_typed(storage, vec![physical_len])
        .ok_or_else(|| "private tensor backing does not construct".to_owned())?;
    let strides = TensorValue::try_contiguous_strides(&shape)
        .ok_or_else(|| "private tensor strides overflow".to_owned())?;
    // A normal bounded view would reject the global shape over a small allocation. Subtracting
    // the resident origin makes global coordinates address local storage without materializing
    // the missing prefix; runner element accesses still check the physical backing bounds.
    let offset = isize::try_from(origin / width)
        .ok()
        .and_then(isize::checked_neg)
        .ok_or_else(|| "private tensor origin exceeds runner offsets".to_owned())?;
    let view = tensor
        .view_allowing_out_of_bounds(shape, strides, offset)
        .ok_or_else(|| "private tensor view does not construct".to_owned())?;
    Ok(Value::Tensor(Rc::new(RefCell::new(view))))
}

/// Capture changed whole elements of writable tensor parameters in a private-window launch.
///
/// `args` must be the executed values decoded for this kernel and launch; `shapes` is indexed by
/// parameter and retains the original logical shapes. Read-only parameters are ignored. Empty
/// output means no resident element changed. Successful capture does not mutate the snapshot or
/// publish writes; each returned offset is local to its bound resident buffer.
///
/// # Errors
/// Returns an error for missing windows/values, changed tensor descriptors or allocation sizes,
/// codec/offset failures, or a changed element outside `lane_start..lane_end`. A failure returns
/// no partial write list. Halo changes are refused even when they fit in the resident buffer.
pub(super) fn capture_window_writes(
    kernel: &CpuKernel,
    context: &LaunchContext,
    args: &[Value],
    shapes: &[Option<Vec<i64>>],
) -> Result<Vec<BufferedWrite>, String> {
    let launch = context
        .window()
        .ok_or_else(|| "private launch window is absent".to_owned())?;
    let mut writes = Vec::new();
    for (argument, param) in kernel.params.iter().enumerate() {
        let CpuParam::Tensor {
            kind,
            written: true,
            ..
        } = param
        else {
            continue;
        };
        let window = context
            .buffer_window(argument)
            .ok_or_else(|| "private tensor window is absent".to_owned())?;
        let Some(Value::Tensor(value)) = args.get(argument) else {
            return Err("private written argument is not a tensor".to_owned());
        };
        let tensor = value.borrow();
        let offset = isize::try_from(
            window.origin_bytes
                / u64::try_from(kind.width()).map_err(|_| "element width overflows")?,
        )
        .ok()
        .and_then(isize::checked_neg)
        .ok_or_else(|| "private tensor origin overflows".to_owned())?;
        if shapes.get(argument).and_then(Option::as_ref) != Some(&tensor.shape)
            || tensor.offset != offset
            || TensorValue::try_contiguous_strides(&tensor.shape).as_ref() != Some(&tensor.strides)
        {
            return Err(
                "private kernel rebound its written tensor outside the declared window".to_owned(),
            );
        }
        let mut after = Vec::new();
        encode_backing(*kind, &tensor.data, &mut after)
            .ok_or_else(|| "private tensor does not encode".to_owned())?;
        let before = context.buffer(argument)?;
        if before.len() != after.len() {
            return Err("private tensor changed allocation extent".to_owned());
        }
        for range in changed_element_ranges(before, &after, kind.width()) {
            // The diff addresses the resident binding, but ownership is expressed in global
            // element coordinates. Add the halo/shard origin for the check, not for writeback.
            let start = window
                .origin_bytes
                .checked_add(
                    u64::try_from(range.start).map_err(|_| "private write offset overflows")?,
                )
                .ok_or_else(|| "private write origin overflows".to_owned())?;
            let end = window
                .origin_bytes
                .checked_add(u64::try_from(range.end).map_err(|_| "private write end overflows")?)
                .ok_or_else(|| "private write end overflows".to_owned())?;
            let width = u64::try_from(kind.width()).map_err(|_| "element width overflows")?;
            if start / width < launch.lane_start || end / width > launch.lane_end {
                return Err("private kernel wrote outside its owned lanes".to_owned());
            }
            writes.push(BufferedWrite {
                argument,
                offset: range.start,
                bytes: after[range].to_vec(),
            });
        }
    }
    Ok(writes)
}

#[cfg(test)]
#[path = "window_test.rs"]
mod tests;

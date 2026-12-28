use super::*;

/// Create one tensor of the given element kind, filled from one tagged cell.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_create(
    arena: *const Arena,
    fill_tag: i32,
    fill_bits: i64,
    shape: *mut List,
    kind: i64,
) -> i64 {
    let (kind, fill_bits) = if let Some(packed_fmt) = float_format_from_code(kind) {
        let rounded = if fill_tag == TAG_FLOAT {
            crate::param_float::round(f64::from_bits(fill_bits as u64), packed_fmt).to_bits() as i64
        } else {
            fill_bits
        };
        (DenseKind::F64, rounded)
    } else {
        (kind_from_code(kind), fill_bits)
    };
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    if shape.iter().any(|&extent| extent < 0) {
        exit_trap(ERR_CREA_INVALID_SHAPE, TrapKind::ProgramLogic);
    }
    match Tensor::filled(
        unsafe { allocator(arena) },
        kind,
        (fill_tag, fill_bits),
        collect(unsafe { allocator(arena) }, shape),
    ) {
        Ok(tensor) => unsafe { register(arena, tensor, &[]) },
        Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
    }
}

/// The empty tensor: register one rank-zero tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_empty(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    unsafe { register(arena, Tensor::empty(allocator(arena)), &[]) }
}

/// The object runtime's empty aggregate has a backed default cell, not an unbacked seed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_unbacked_seed(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    // SAFETY: the live arena owns the tensor registry; validate the handle.
    unsafe { host(arena) }.slot(handle);
    0
}

/// Checked read: the element bits carry the value form of the call site's type.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_get(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: live index list handle and arena for the call.
    let index = unsafe { index_list(index, ERR_ACCIPE_INVALID_INDEX) };
    // SAFETY: the arena remains live.
    unsafe { tensor_get_at(arena, handle, &index) }
}

/// Borrow a dense FP64 base for an effect-free host loop, or return null.
/// # Safety
/// The arena and rank extents are live. The caller must keep the tensor rooted,
/// exclude backing changes and honor the requested access mode throughout use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_f64_loop_base(
    arena: *const Arena,
    handle: i64,
    dims: *const i64,
    rank: u64,
    writable: i32,
) -> *mut f64 {
    // SAFETY: the arena and stack shape are live for the call.
    let (registry, dims) =
        unsafe { (host(arena), std::slice::from_raw_parts(dims, rank as usize)) };
    let null = std::ptr::null_mut();
    let Some(index) = registry.live(handle) else {
        return null;
    };
    let Some(TensorSlot::Dense(tensor)) = registry.entries[index].tensor.as_deref() else {
        return null;
    };
    if tensor.edges.is_some()
        || tensor.lanes.is_some()
        || tensor.offset != 0
        || tensor.shape.as_slice() != dims
        || tensor.strides.len() != dims.len()
    {
        return null;
    }
    let mut count = 1isize;
    for (&extent, &stride) in dims.iter().zip(&tensor.strides).rev() {
        if stride != count || extent <= 0 {
            return null;
        }
        let Some(next) = count.checked_mul(extent as isize) else {
            return null;
        };
        count = next;
    }
    let Ok(mut cells) = tensor.cells.try_borrow_mut() else {
        return null;
    };
    let Cells::F64(values, shadows) = &mut *cells else {
        return null;
    };
    if !shadows.is_empty() || values.len() != count as usize {
        return null;
    }
    if writable != 0 {
        values.as_mut_ptr()
    } else {
        values.as_ptr().cast_mut()
    }
}

/// Checked read of a coordinate array owned by the caller.
/// # Safety
/// The arena is live and `index` points to `count` initialized i64s for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_get_coords(
    arena: *const Arena,
    handle: i64,
    index: *const i64,
    count: u64,
) -> i64 {
    // SAFETY: the arena and coordinates remain live for the call.
    unsafe {
        tensor_get_at(
            arena,
            handle,
            std::slice::from_raw_parts(index, count as usize),
        )
    }
}

unsafe fn tensor_get_at(arena: *const Arena, handle: i64, index: &[i64]) -> i64 {
    let tensor = unsafe { host(arena) }.get(handle);
    let offset = tensor.physical_offset_for_coords(index);
    match (tensor.lanes.as_ref(), offset) {
        // A lane cell crosses as one fresh list of its lane cells.
        (Some(lanes), Some(offset)) => list_new_from(arena, &lanes.borrow()[offset]) as i64,
        (None, Some(offset)) => tensor.load_physical(offset),
        _ => exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic),
    }
}

/// Checked linear logical read, sharing the coordinate read's scalar carrier contract.
/// No index list or shape decoding is needed for a scalar MIR projection.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: the live arena owns the registry and tensor handle.
    let tensor = unsafe { host(arena) }.get(handle);
    let offset = usize::try_from(index)
        .ok()
        .and_then(|logical| tensor.physical_offset(logical))
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    match tensor.lanes.as_ref() {
        Some(lanes) => list_new_from(arena, &lanes.borrow()[offset]) as i64,
        None => tensor.load_physical(offset),
    }
}

/// Unchecked linear logical read for a MIR-proven index into a statically known dense scalar
/// tensor. Contiguous tensors skip bounds checks completely; strided views retain affine offset
/// resolution.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered dense tensor, and `0 <= index < logical_len`
/// was proved by MIR for this access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: the live arena owns the registry and tensor handle.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        // SAFETY: MIR proved `0 <= index < logical_len == backing_len`.
        return unsafe { tensor.load_physical_unchecked(index as usize) };
    }
    let offset = usize::try_from(index)
        .ok()
        .and_then(|logical| tensor.physical_offset(logical))
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    match tensor.lanes.as_ref() {
        Some(lanes) => list_new_from(arena, &lanes.borrow()[offset]) as i64,
        None => tensor.load_physical(offset),
    }
}

/// Optional read: a wrong-rank or out-of-range coordinate returns null.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_get_opt(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: live index list handle and arena for the call.
    let index = unsafe { index_list(index, ERR_ACCIPE_INVALID_INDEX) };
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_some() {
        return 0;
    }
    match tensor.physical_offset_for_coords(&index) {
        Some(offset) => {
            let (tag, bits) = (tensor.value_tag(), tensor.load_physical(offset));
            crate::__faber_clif_v1_opt_some(arena, tag, bits) as i64
        }
        None => 0,
    }
}

/// Write one element by coordinate list.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: live index list handle and arena for the call. A negative coordinate is a
    // store failure, so it traps with the store's text rather than the read's.
    let index = unsafe { index_list(index, ERR_PONDE_INVALID_INDEX) };
    // SAFETY: the arena remains live.
    unsafe { tensor_set_at(arena, handle, &index, value_tag, value_bits) };
}

/// Checked store at coordinates in an array owned by the caller.
/// # Safety
/// The arena is live and `index` points to `count` initialized i64s for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_set_coords(
    arena: *const Arena,
    handle: i64,
    index: *const i64,
    count: u64,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: the caller keeps the coordinates live.
    let index = unsafe { std::slice::from_raw_parts(index, count as usize) };
    if index.iter().any(|coordinate| *coordinate < 0) {
        exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic);
    }
    // SAFETY: the arena remains live.
    unsafe { tensor_set_at(arena, handle, index, value_tag, value_bits) };
}

/// Attempt one finite FP64 add at caller-owned coordinates.
/// # Safety
/// The arena is live and `index` points to `count` initialized i64s for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_try_add_f64_coords(
    arena: *const Arena,
    handle: i64,
    index: *const i64,
    count: u64,
    delta: f64,
) -> i32 {
    // SAFETY: the caller supplies a live arena and coordinate array.
    let (tensor, index) = unsafe {
        (
            host(arena).get(handle),
            std::slice::from_raw_parts(index, count as usize),
        )
    };
    if tensor.edges.is_some()
        || tensor.lanes.is_some()
        || index.len() != tensor.shape.len()
        || index.len() != tensor.strides.len()
    {
        return 0;
    }
    let Some(offset) = tensor.raw_physical_offset_for_coords(index) else {
        return 0;
    };
    let mut backing = tensor.cells.borrow_mut();
    let Cells::F64(values, shadows) = &mut *backing else {
        return 0;
    };
    if !shadows.is_empty() {
        return 0;
    }
    let cell = &mut values[offset];
    let sum = *cell + delta;
    if !sum.is_finite() {
        return 0;
    }
    *cell = sum;
    1
}

unsafe fn tensor_set_at(
    arena: *const Arena,
    handle: i64,
    index: &[i64],
    value_tag: i32,
    value_bits: i64,
) {
    // A lane tensor stores one whole lane vector per element, by copy: the value
    // is a list of lane cells, and the stored cells never share its buffer.
    // SAFETY: live arena; the handle names a registry tensor.
    if unsafe { host(arena) }.get(handle).lanes.is_some() {
        // SAFETY: a list-tagged value cell carries a live list handle.
        unsafe { store_lane_vector(arena, handle, index, value_tag, value_bits) };
        return;
    }
    // SAFETY: live arena; the handle names a registry tensor.
    let (cell, offset) = {
        let tensor = unsafe { host(arena) }.get(handle);
        let cell = Tensor::store_cell(tensor.kind(), (value_tag, value_bits))
            .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic));
        let offset = tensor.physical_offset_for_coords(index);
        (cell, offset)
    };
    match offset {
        Some(offset) => {
            // SAFETY: live arena; the handle names the same registry tensor.
            unsafe { host(arena) }
                .get(handle)
                .cells
                .borrow_mut()
                .set_raw(offset, cell);
        }
        None => exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic),
    }
}

/// Unchecked linear logical write for a MIR-proven index into a statically known dense scalar
/// tensor. Skips coordinate-list construction, contiguous bounds checks, and runtime tag checks,
/// while preserving view strides and narrow element-width validation.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered dense tensor, and `0 <= index < logical_len`
/// was proved by MIR for this access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_set_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
    value_bits: i64,
) {
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let cell = Tensor::store_cell_untagged(tensor.kind(), value_bits)
        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic));
    if tensor.lanes.is_none() && tensor.is_contiguous() {
        // SAFETY: MIR proved `0 <= index < logical_len == backing_len`.
        unsafe {
            tensor
                .cells
                .borrow_mut()
                .set_raw_unchecked(index as usize, cell)
        };
        return;
    }
    let offset = usize::try_from(index)
        .ok()
        .and_then(|logical| tensor.physical_offset(logical))
        .unwrap_or_else(|| exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic));
    tensor.cells.borrow_mut().set_raw(offset, cell);
}

/// Store one lane vector into a lane tensor's element, copying its cells.
///
/// The value must be a list of exactly the element's lane count; a scalar or a
/// list of another width is a kind mismatch, never a partial write.
unsafe fn store_lane_vector(
    arena: *const Arena,
    handle: i64,
    index: &[i64],
    value_tag: i32,
    value_bits: i64,
) {
    if value_tag != TAG_LIST {
        exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic);
    }
    // SAFETY: a list-tagged cell carries a live list handle for the call.
    let incoming = unsafe { cells_of(value_bits as *mut List) };
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let offset = tensor
        .physical_offset_for_coords(index)
        .unwrap_or_else(|| exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic));
    let Some(lanes) = tensor.lanes.as_ref() else {
        exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic);
    };
    let mut lanes = lanes.borrow_mut();
    let slot = &mut lanes[offset];
    if slot.len() != incoming.len() {
        exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic);
    }
    slot.copy_from_slice(&incoming);
}

/// Swap the last two axes of a dense tensor as a zero-copy shared-storage view.
/// Packed tensors cross row-padding boundaries on transpose and fail closed.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_transpose(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena for the call.
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }.slot(handle) {
        TensorSlot::Dense(tensor) => tensor.transposed_view(alloc),
        TensorSlot::Packed(_) => exit_trap(ERR_TENSOR_TRANSPOSE_INVALID, TrapKind::ProgramLogic),
    };
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Decode a packed creation shape: a live list of nonnegative integer extents,
/// rank at least one (the last axis is the packed inner row). A non-integer or
/// negative cell is a read failure, an empty list an invalid shape.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
pub(crate) unsafe fn packed_shape(shape: *mut List) -> Vec<i64> {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    if shape.is_empty() {
        exit_trap(ERR_CREA_INVALID_SHAPE, TrapKind::ProgramLogic);
    }
    shape
}

/// Decode a packed element width and signedness: unsigned widths 1..=64 and
/// signed widths 2..=64, the packed creation contract.
pub(crate) fn packed_width(signed: i32, width: i64) -> (bool, u8) {
    let signed = match signed {
        0 => false,
        1 => true,
        _ => exit_trap(trap_text::clif::TENSOR_ELEMENT_KIND, TrapKind::ProgramLogic),
    };
    let width = u8::try_from(width)
        .ok()
        .filter(|width| (1..=64).contains(width))
        .filter(|width| !signed || *width > 1)
        .unwrap_or_else(|| exit_trap(trap_text::clif::TENSOR_ELEMENT_KIND, TrapKind::ProgramLogic));
    (signed, width)
}

/// The checked packed layout of a decoded shape: the run ends with the
/// element-count overflow trap when no packed buffer can represent it.
pub(crate) fn packed_layout(shape: &[i64], width: u8, signed: bool) -> PackedLayout {
    PackedLayout::new(shape, width, signed)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic))
}

/// Create one zero-initialized packed tensor: (shape list, element width, signed
/// flag) -> handle. Rank must be at least one (the last axis is the packed inner
/// row), extents nonnegative, unsigned widths 1..=64 and signed widths 2..=64. A
/// shape no packed buffer can represent ends the run with the element-count
/// overflow trap, before any allocation is requested.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_create(
    arena: *const Arena,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    match PackedTensor::new(
        unsafe { allocator(arena) },
        collect(unsafe { allocator(arena) }, shape),
        width,
        signed,
    ) {
        Some(packed) => unsafe { register_packed(arena, packed, &[]) },
        None => exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic),
    }
}

/// Create a shared-backing packed reshape. The inner row extent must stay fixed;
/// viewed tensors may only retain their current grouping of outer axes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_reshape(
    arena: *const Arena,
    handle: i64,
    shape: *mut List,
) -> i64 {
    let shape = unsafe { index_list(shape, ERR_NEGATIVE_DIM) };
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }
        .get_packed(handle)
        .reshape(alloc, &shape)
    {
        Ok(view) => view,
        Err(error) => exit_trap(error, TrapKind::ProgramLogic),
    };
    unsafe { register_packed(arena, view, &[handle]) }
}

/// Create an affine axis-0 packed slice (start, end, positive step).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_slice(
    arena: *const Arena,
    handle: i64,
    start: i64,
    end: i64,
    step: i64,
) -> i64 {
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }
        .get_packed(handle)
        .slice_axis0(alloc, start, end, step)
    {
        Ok(view) => view,
        Err(error) => exit_trap(error, TrapKind::ProgramLogic),
    };
    unsafe { register_packed(arena, view, &[handle]) }
}

/// Create an affine multi-axis row view. The inner axis is kept whole; each
/// list has one entry per axis and flags cross as TAG_BOOL cells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_slice_nd(
    arena: *const Arena,
    handle: i64,
    starts: *mut List,
    ends: *mut List,
    steps: *mut List,
    keeps: *mut List,
    inclusives: *mut List,
) -> i64 {
    let starts = unsafe { index_list(starts, ERR_SECTIO_INVALID_SLICE_BOUNDS) };
    let ends = unsafe { index_list(ends, ERR_SECTIO_INVALID_SLICE_BOUNDS) };
    let steps = unsafe { index_list(steps, ERR_SECTIO_INVALID_SLICE_BOUNDS) };
    let flags = |list: *mut List| -> Vec<bool> {
        unsafe { cells_of(list) }
            .into_iter()
            .map(|(tag, value)| {
                if tag == crate::TAG_BOOL && matches!(value, 0 | 1) {
                    value != 0
                } else {
                    exit_trap(ERR_SECTIO_INVALID_SLICE_BOUNDS, TrapKind::ProgramLogic)
                }
            })
            .collect()
    };
    let keeps = flags(keeps);
    let inclusives = flags(inclusives);
    let alloc = unsafe { allocator(arena) };
    let view = match unsafe { host(arena) }.get_packed(handle).slice_nd(
        alloc,
        &starts,
        &ends,
        &steps,
        &keeps,
        &inclusives,
    ) {
        Ok(view) => view,
        Err(error) => exit_trap(error, TrapKind::ProgramLogic),
    };
    unsafe { register_packed(arena, view, &[handle]) }
}

/// Transposition moves the packed inner row and always requires repacking.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_transpose(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    unsafe { host(arena) }.get_packed(handle);
    exit_trap(ERR_FORMA_LAYOUT_NOT_VIEWABLE, TrapKind::ProgramLogic)
}

/// Checked packed read by coordinate list: the element's bits in the carrier
/// form of its width, signed values sign-extended and unsigned values
/// zero-extended. The failure contract matches the dense coordinate read.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_get(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: live index list handle and arena for the call.
    let index = unsafe { index_list(index, ERR_ACCIPE_INVALID_INDEX) };
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let offset =
        tensor_flat_offset(&packed.shape, &index).filter(|&offset| offset < packed.logical_len());
    match offset.and_then(|offset| packed.get(offset)) {
        Some(bits) => bits,
        None => exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic),
    }
}

/// Checked packed linear read: one row-major logical index at any rank, sharing
/// the coordinate read's storage and carrier contract. The failure contract
/// matches the dense linear read.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let offset = usize::try_from(index)
        .ok()
        .filter(|&offset| offset < packed.logical_len())
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    packed
        .get(offset)
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic))
}

/// Checked packed store by coordinate list: (handle, index list, value tag, value
/// bits). The whole element is validated before any word is touched, so a
/// rejected value leaves every neighbor untouched. The failure contract matches
/// the dense coordinate store.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: live index list handle and arena for the call. A negative coordinate is a
    // store failure, so it traps with the store's text rather than the read's.
    let index = unsafe { index_list(index, ERR_PONDE_INVALID_INDEX) };
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed_mut(handle);
    let offset = tensor_flat_offset(&packed.shape, &index)
        .filter(|&offset| offset < packed.logical_len())
        .unwrap_or_else(|| exit_trap(ERR_PONDE_INVALID_INDEX, TrapKind::ProgramLogic));
    if let Err(message) = packed.set(offset, value_tag, value_bits) {
        exit_trap(message, TrapKind::ProgramLogic);
    }
}

/// Checked packed linear store: one row-major logical index at any rank, sharing
/// the coordinate store's storage and validation contract.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_set_index(
    arena: *const Arena,
    handle: i64,
    index: i64,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed_mut(handle);
    let offset = usize::try_from(index)
        .ok()
        .filter(|&offset| offset < packed.logical_len())
        .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
    if let Err(message) = packed.set(offset, value_tag, value_bits) {
        exit_trap(message, TrapKind::ProgramLogic);
    }
}

/// Build a packed tensor from a flat list of element cells: (flat list, shape
/// list, element width, signed flag) -> handle. The list must fill the shape
/// exactly (a mismatch ends the run with the Rust carrier's count text) and
/// every cell must carry an in-range element in the width's own carrier form
/// (`TAG_INT` for signed widths, nonnegative `TAG_INT` or `TAG_U64` for
/// unsigned ones), the packed store's contract.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_flat(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    // SAFETY: live flat list handle for the call.
    let cells = unsafe { cells_of(flat) };
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if cells.len() != count {
        exit_trap(ERR_TENSOR_COUNT_MISMATCH, TrapKind::ProgramLogic);
    }
    let mut packed = match PackedTensor::new(
        unsafe { allocator(arena) },
        collect(unsafe { allocator(arena) }, shape),
        width,
        signed,
    ) {
        Some(packed) => packed,
        None => exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic),
    };
    for (offset, &(tag, bits)) in cells.iter().enumerate() {
        if let Err(message) = packed.set(offset, tag, bits) {
            exit_trap(message, TrapKind::ProgramLogic);
        }
    }
    // SAFETY: live arena for the call.
    unsafe { register_packed(arena, packed, &[]) }
}

/// Copy a packed tensor's logical elements into a fresh list tagged as the call
/// names, row-major over every axis: the flat-list export.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_flatten(
    arena: *const Arena,
    handle: i64,
    tag: i32,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let cells: Vec<(i32, i64)> = (0..packed.logical_len())
        .map(|offset| {
            (
                tag,
                packed
                    .get(offset)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)),
            )
        })
        .collect();
    list_new_from(arena, &cells)
}

/// Build a packed tensor from a row-padded `list<b32>` word stream: (word list,
/// shape list, element width, signed flag) -> handle. The word count must match
/// the shape's padded layout exactly, every cell must carry a 32-bit pattern,
/// and the unused trailing padding bits of every inner row are zeroed so the
/// pad-zero invariant holds from construction on.
///
/// # Safety
///
/// `words` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_words(
    arena: *const Arena,
    words: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    let layout = packed_layout(&shape, width, signed);
    // SAFETY: live word list handle for the call.
    let cells = unsafe { cells_of(words) };
    for &(tag, bits) in &cells {
        if tag != TAG_B32 || u32::try_from(bits).is_err() {
            exit_trap(
                trap_text::TENSOR_STORE_ELEMENT_RANGE,
                TrapKind::ProgramLogic,
            );
        }
    }
    if cells.len() != layout.words {
        return 0;
    }
    let mut image = Vec::with_capacity(layout.words);
    for &(_, bits) in &cells {
        let word = u32::try_from(bits).unwrap_or_else(|_| {
            exit_trap(
                trap_text::TENSOR_STORE_ELEMENT_RANGE,
                TrapKind::ProgramLogic,
            )
        });
        image.push(word);
    }
    let packed = PackedTensor {
        shape: collect(unsafe { allocator(arena) }, shape),
        storage: PackedStorage::from_image(
            unsafe { allocator(arena) },
            layout,
            width,
            signed,
            &image,
        ),
        view: None,
    };
    // SAFETY: live arena for the call.
    unsafe { register_packed(arena, packed, &[]) }
}

/// Copy a packed tensor's row-padded 32-bit words into a fresh `list<b32>`, in
/// logical row order, with every row's trailing padding bits zero: the word
/// export invariant.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_to_words(
    arena: *const Arena,
    handle: i64,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let cells: Vec<(i32, i64)> = packed
        .logical_words()
        .into_iter()
        .map(|word| (TAG_B32, i64::from(word)))
        .collect();
    list_new_from(arena, &cells)
}

/// Build a packed tensor from a byte stream: (byte list, shape list, element
/// width, signed flag, big-endian flag) -> handle. The byte count must be
/// `4 * word_count` exactly, every cell must carry a byte, and each word is
/// decoded in the hinted byte order before the row padding is zeroed. Returns zero
/// on a count mismatch; malformed cells and invalid or overflowing layouts trap.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    width: i64,
    signed: i32,
    big_endian: i32,
) -> i64 {
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { packed_shape(shape) };
    let (signed, width) = packed_width(signed, width);
    let layout = packed_layout(&shape, width, signed);
    // SAFETY: live byte list handle for the call.
    let cells = unsafe { cells_of(bytes) };
    for &(tag, bits) in &cells {
        if tag != TAG_B8 || u8::try_from(bits).is_err() {
            exit_trap(trap_text::BYTES_ELEMENT_NOT_A_BYTE, TrapKind::ProgramLogic);
        }
    }
    let expected_bytes = layout
        .words
        .checked_mul(4)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if expected_bytes != cells.len() {
        return 0;
    }
    let big_endian = big_endian != 0;
    let mut image = Vec::with_capacity(layout.words);
    let (chunks, remainder) = cells.as_chunks::<4>();
    if !remainder.is_empty() {
        return 0;
    }
    for chunk in chunks {
        let mut encoded = [0u8; 4];
        for (slot, &(_, bits)) in encoded.iter_mut().zip(chunk) {
            *slot = u8::try_from(bits).unwrap_or_else(|_| {
                exit_trap(trap_text::BYTES_ELEMENT_NOT_A_BYTE, TrapKind::ProgramLogic)
            });
        }
        let word = if big_endian {
            u32::from_be_bytes(encoded)
        } else {
            u32::from_le_bytes(encoded)
        };
        image.push(word);
    }
    let packed = PackedTensor {
        shape: collect(unsafe { allocator(arena) }, shape),
        storage: PackedStorage::from_image(
            unsafe { allocator(arena) },
            layout,
            width,
            signed,
            &image,
        ),
        view: None,
    };
    // SAFETY: live arena for the call.
    unsafe { register_packed(arena, packed, &[]) }
}

/// Copy a packed tensor's row-padded words into a fresh `list<b8>`, each word
/// encoded in the hinted byte order: the endian-byte export.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered packed tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_packed_tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    big_endian: i32,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let packed = unsafe { host(arena) }.get_packed(handle);
    let big_endian = big_endian != 0;
    let mut cells = Vec::new();
    for word in packed.logical_words() {
        let encoded = if big_endian {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        for byte in encoded {
            cells.push((TAG_B8, i64::from(byte)));
        }
    }
    list_new_from(arena, &cells)
}

/// Copy a tensor's cells into another's existing storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_copy_into(
    arena: *const Arena,
    destination: i64,
    source: i64,
) {
    let (source_shape, source_cells, source_lanes) = {
        // SAFETY: live arena; both handles name registry tensors.
        let host = unsafe { host(arena) };
        let source = host.get(source);
        let alloc = source.allocator();
        let lanes = source.lanes.as_ref().map(|lanes| {
            let lanes = lanes.borrow();
            let len = source.logical_len();
            (0..len)
                .map(|logical| {
                    let physical = source.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    lanes[physical].to_vec()
                })
                .collect::<Vec<_>>()
        });
        (
            clone_copy(&source.shape),
            if lanes.is_some() {
                Cells::new(DenseKind::F64, alloc, 0)
            } else {
                source.materialize_cells(alloc)
            },
            lanes,
        )
    };
    // SAFETY: live arena; destination names a registry tensor.
    let destination = unsafe { host(arena) }.get(destination);
    if destination.shape != source_shape {
        exit_trap(ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH, TrapKind::ProgramLogic);
    }
    let dst_contiguous = destination.is_contiguous();
    let dst_backing_len = destination.backing_len();
    match (destination.lanes.as_ref(), source_lanes) {
        (Some(slots), Some(source)) => {
            let mut slots = slots.borrow_mut();
            if dst_contiguous {
                for (slot, lane) in slots.iter_mut().zip(&source) {
                    if slot.len() != lane.len() {
                        exit_trap(
                            trap_text::TENSOR_COPY_INTO_LANE_COUNT,
                            TrapKind::ProgramLogic,
                        );
                    }
                    slot.copy_from_slice(lane);
                }
            } else {
                for (logical, lane) in source.iter().enumerate() {
                    let physical = destination
                        .physical_offset_in_backing(logical, dst_backing_len)
                        .unwrap_or_else(|| {
                            exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                        });
                    let slot = &mut slots[physical];
                    if slot.len() != lane.len() {
                        exit_trap(
                            trap_text::TENSOR_COPY_INTO_LANE_COUNT,
                            TrapKind::ProgramLogic,
                        );
                    }
                    slot.copy_from_slice(lane);
                }
            }
        }
        (None, None) => {
            if dst_contiguous {
                destination.cells.borrow_mut().copy_from(&source_cells);
            } else {
                let len = source_cells.len();
                let mut cells = destination.cells.borrow_mut();
                let dst_kind = cells.kind();
                let src_kind = source_cells.kind();
                for logical in 0..len {
                    let physical = destination
                        .physical_offset_in_backing(logical, dst_backing_len)
                        .unwrap_or_else(|| {
                            exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                        });
                    let raw = match (dst_kind, src_kind) {
                        (DenseKind::F32, DenseKind::F64) => {
                            let val = f64::from_bits(source_cells.raw(logical));
                            u64::from((val as f32).to_bits())
                        }
                        (DenseKind::F64, DenseKind::F32) => {
                            let val = f32::from_bits(source_cells.raw(logical) as u32);
                            f64::from(val).to_bits()
                        }
                        _ => source_cells.raw(logical),
                    };
                    cells.set_raw(physical, raw);
                }
            }
        }
        _ => exit_trap(
            trap_text::TENSOR_COPY_INTO_ELEMENT_KIND,
            TrapKind::ProgramLogic,
        ),
    }
}

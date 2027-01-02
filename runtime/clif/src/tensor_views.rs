//! Host tensor view, query, equality, edge-shift, and lane-select ABI entries for CLIF AOT.

use super::*;
use radix_runtime_contract::tensor::{
    ERR_FORMA_ELEMENT_COUNT, ERR_TENSOR_EDGE_NOT_SHIFTED, ERR_TENSOR_EDGE_POLICY_INVALID,
    ERR_TENSOR_EDGE_RANK_MISMATCH,
};

/// Read the runtime rank without allocating a shape list: `(handle) -> rank`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor (dense or packed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_rank(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    unsafe { host(arena) }.slot(handle).shape().len() as i64
}

/// Count nonzero numeric logical cells (sparse nonzero-count surface): `(handle) -> count`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor (dense or packed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sparse_nonzero_count(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    // SAFETY: live arena; handle names a registry tensor.
    match unsafe { host(arena) }.slot(handle) {
        TensorSlot::Dense(tensor) => {
            let len = tensor.logical_len();
            let kind = tensor.kind();
            let mut count = 0_i64;
            for logical in 0..len {
                let raw = tensor.load_cell(logical);
                let nonzero = match kind {
                    DenseKind::F32 | DenseKind::F64 => f64::from_bits(raw as u64) != 0.0,
                    DenseKind::I32
                    | DenseKind::I64
                    | DenseKind::U8
                    | DenseKind::U32
                    | DenseKind::U64 => raw != 0,
                    _ => exit_trap(
                        "sparse nonzero-count element is not numeric",
                        TrapKind::ProgramLogic,
                    ),
                };
                count += i64::from(nonzero);
            }
            count
        }
        TensorSlot::Packed(packed) => {
            let mut count = 0_i64;
            for logical in 0..packed.logical_len() {
                let Some(value) = packed.get(logical) else {
                    exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic);
                };
                count += i64::from(value != 0);
            }
            count
        }
    }
}

/// Whole-tensor equality over shape and logical cell values: `(left, right) -> 0|1`.
///
/// # Safety
///
/// `arena` is live and both handles name registered tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_whole_eq(
    arena: *const Arena,
    left: i64,
    right: i64,
) -> i8 {
    // SAFETY: live arena; both handles name registry tensors.
    let host = unsafe { host(arena) };
    let left_slot = host.slot(left);
    let right_slot = host.slot(right);
    if left_slot.shape() != right_slot.shape() {
        return 0;
    }
    match (left_slot, right_slot) {
        (TensorSlot::Dense(a), TensorSlot::Dense(b)) => {
            let len = a.logical_len();
            if len != b.logical_len() {
                return 0;
            }
            let ak = a.kind();
            let bk = b.kind();
            for logical in 0..len {
                let Some(pa) = a.physical_offset(logical) else {
                    if b.physical_offset(logical).is_some() {
                        return 0;
                    }
                    continue;
                };
                let Some(pb) = b.physical_offset(logical) else {
                    return 0;
                };
                let va = a.load_physical(pa);
                let vb = b.load_physical(pb);
                let eq = match (ak, bk) {
                    (DenseKind::F32 | DenseKind::F64, DenseKind::F32 | DenseKind::F64) => {
                        f64::from_bits(va as u64) == f64::from_bits(vb as u64)
                    }
                    (DenseKind::U64, DenseKind::U64) => (va as u64) == (vb as u64),
                    (DenseKind::U64, DenseKind::I32 | DenseKind::I64) => {
                        vb >= 0 && (va as u64) == (vb as u64)
                    }
                    (DenseKind::I32 | DenseKind::I64, DenseKind::U64) => {
                        va >= 0 && (va as u64) == (vb as u64)
                    }
                    (DenseKind::Text, DenseKind::Text) => {
                        // SAFETY: text tensor cells carry live arena text pointers.
                        unsafe {
                            crate::text::__faber_clif_v1_text_eq(
                                arena,
                                va as *const u8,
                                vb as *const u8,
                            ) != 0
                        }
                    }
                    (DenseKind::Cf32 | DenseKind::Cf64, DenseKind::Cf32 | DenseKind::Cf64) => {
                        // SAFETY: complex tensor cells carry live arena ComplexCell pointers.
                        unsafe { crate::complex::complex_eq(va as *const u8, vb as *const u8) }
                    }
                    (DenseKind::Opt, DenseKind::Opt) => {
                        // SAFETY: optional cells are null or live Present pointers.
                        unsafe {
                            crate::values::__faber_clif_v1_opt_eq(
                                arena,
                                va as *const crate::Present,
                                vb as *const crate::Present,
                            ) != 0
                        }
                    }
                    _ => va == vb,
                };
                if !eq {
                    return 0;
                }
            }
            1
        }
        (TensorSlot::Packed(a), TensorSlot::Packed(b)) => {
            let len = a.logical_len();
            if len != b.logical_len() {
                return 0;
            }
            for logical in 0..len {
                if a.get(logical) != b.get(logical) {
                    return 0;
                }
            }
            1
        }
        (TensorSlot::Dense(a), TensorSlot::Packed(b))
        | (TensorSlot::Packed(b), TensorSlot::Dense(a)) => {
            let len = a.logical_len();
            if len != b.logical_len() {
                return 0;
            }
            let ak = a.kind();
            for logical in 0..len {
                let va = a.load_cell(logical);
                let Some(vb) = b.get(logical) else {
                    return 0;
                };
                let eq = match ak {
                    DenseKind::U64 => vb >= 0 && (va as u64) == (vb as u64),
                    DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
                        i128::from(va) == i128::from(vb)
                    }
                    _ => false,
                };
                if !eq {
                    return 0;
                }
            }
            1
        }
    }
}

/// Materialize a view into contiguous independent storage, refusing unresolved edge shifts.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_materialize(
    arena: *const Arena,
    handle: i64,
) -> i64 {
    // SAFETY: live arena; handle names a registry tensor.
    if let TensorSlot::Dense(source) = unsafe { host(arena) }.slot(handle)
        && source.has_unresolved_edge_shift()
    {
        exit_trap(
            "tensor materialize cannot escape unresolved shifted edges",
            TrapKind::ProgramLogic,
        );
    }
    // SAFETY: same live arena and registered tensor handle.
    unsafe { __faber_clif_v1_tensor_duplicate(arena, handle) }
}

/// Reshape a dense tensor as a shared-storage view: `(handle, shape list) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `shape` is a live integer list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_reshape(
    arena: *const Arena,
    handle: i64,
    shape: *mut List,
) -> i64 {
    // SAFETY: live shape list handle.
    let target = unsafe { index_list(shape, ERR_FORMA_RESHAPE_COUNT) };
    if target.iter().any(|&dim| dim < 0) {
        exit_trap(ERR_FORMA_RESHAPE_COUNT, TrapKind::ProgramLogic);
    }
    let alloc = unsafe { allocator(arena) };
    let view = {
        // SAFETY: live arena; handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let count = source.logical_len();
        match tensor_shape_element_count(&target) {
            Some(expected) if expected == count => {}
            Some(_) => exit_trap(ERR_FORMA_ELEMENT_COUNT, TrapKind::ProgramLogic),
            None => exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic),
        }
        let strides = if target.as_slice() == source.shape.as_slice() {
            clone_copy(&source.strides)
        } else if source.is_contiguous() {
            Tensor::contiguous_strides(alloc, &target)
        } else {
            // Check whether a non-contiguous view with zero offset or non-zero offset is
            // still densely strided along its own layout (e.g. a contiguous leading slice).
            let mut expected = 1_isize;
            let mut densely_strided = source.edges.is_none();
            if count > 1 && densely_strided {
                for axis in (0..source.shape.len()).rev() {
                    let dim = source.shape[axis];
                    if dim > 1 && source.strides[axis] != expected {
                        densely_strided = false;
                        break;
                    }
                    let Ok(extent) = isize::try_from(dim) else {
                        densely_strided = false;
                        break;
                    };
                    let Some(next) = expected.checked_mul(extent) else {
                        densely_strided = false;
                        break;
                    };
                    expected = next;
                }
            }
            if densely_strided {
                Tensor::contiguous_strides(alloc, &target)
            } else {
                exit_trap(
                    "tensor reshape requires a layout-preserving view",
                    TrapKind::ProgramLogic,
                );
            }
        };
        Tensor {
            shape: collect(alloc, target),
            strides,
            offset: source.offset,
            cells: Rc::clone(&source.cells),
            lanes: source.lanes.as_ref().map(Rc::clone),
            edges: source.edges.clone(),
        }
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Broadcast a dense tensor into a larger target shape as a zero-copy strided view:
/// `(handle, shape list) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `shape` is a live integer list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_expand(
    arena: *const Arena,
    handle: i64,
    shape: *mut List,
) -> i64 {
    // SAFETY: live shape list handle.
    let target_shape = unsafe { index_list(shape, ERR_CREA_INVALID_SHAPE) };
    if target_shape.iter().any(|&dim| dim < 0) {
        exit_trap(ERR_CREA_INVALID_SHAPE, TrapKind::ProgramLogic);
    }
    let alloc = unsafe { allocator(arena) };
    let view = {
        // SAFETY: live arena; handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let source_rank = source.shape.len();
        let target_rank = target_shape.len();
        if target_rank < source_rank || source.shape.iter().any(|&dim| dim < 0) {
            exit_trap(
                "tensor expanded shape is incompatible with receiver",
                TrapKind::ProgramLogic,
            );
        }
        let impossible = usize::MAX;
        let mut costs = vec![vec![impossible; target_rank + 1]; source_rank + 1];
        costs[source_rank].fill(0);
        for source_axis in (0..source_rank).rev() {
            for first_target_axis in (0..target_rank).rev() {
                let mut best = impossible;
                for target_axis in first_target_axis..target_rank {
                    let source_extent = source.shape[source_axis];
                    let target_extent = target_shape[target_axis];
                    let stretch = if source_extent == target_extent {
                        0
                    } else if source_extent == 1 {
                        1
                    } else {
                        continue;
                    };
                    let suffix = costs[source_axis + 1][target_axis + 1];
                    if suffix != impossible {
                        best = best.min(suffix + stretch);
                    }
                }
                costs[source_axis][first_target_axis] = best;
            }
        }
        let Some(&minimum_stretches) = costs.first().and_then(|row| row.first()) else {
            exit_trap(
                "tensor expanded shape is incompatible with receiver",
                TrapKind::ProgramLogic,
            );
        };
        if minimum_stretches == impossible {
            exit_trap(
                "tensor expanded shape is incompatible with receiver",
                TrapKind::ProgramLogic,
            );
        }
        let mut target_strides = vec![0_isize; target_rank];
        let mut first_target_axis = 0;
        let mut remaining_stretches = minimum_stretches;
        for source_axis in 0..source_rank {
            let mut selected = None;
            for target_axis in (first_target_axis..target_rank).rev() {
                let source_extent = source.shape[source_axis];
                let target_extent = target_shape[target_axis];
                let stretch = if source_extent == target_extent {
                    0
                } else if source_extent == 1 {
                    1
                } else {
                    continue;
                };
                let suffix = costs[source_axis + 1][target_axis + 1];
                if suffix != impossible && suffix + stretch == remaining_stretches {
                    selected = Some((target_axis, stretch));
                    break;
                }
            }
            let Some((target_axis, stretch)) = selected else {
                exit_trap(
                    "tensor expanded shape is incompatible with receiver",
                    TrapKind::ProgramLogic,
                );
            };
            target_strides[target_axis] = if stretch == 0 {
                source.strides[source_axis]
            } else {
                0
            };
            remaining_stretches -= stretch;
            first_target_axis = target_axis + 1;
        }
        Tensor {
            shape: collect(alloc, target_shape),
            strides: collect(alloc, target_strides),
            offset: source.offset,
            cells: Rc::clone(&source.cells),
            lanes: source.lanes.as_ref().map(Rc::clone),
            edges: source.edges.clone(),
        }
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Core strided slice over a dense tensor, supporting axis drops and inclusive endpoints.
fn slice_dense_view(
    alloc: RegionAllocator,
    source: &Tensor,
    starts: &[i64],
    ends: &[i64],
    steps: &[i64],
    keeps: &[bool],
    inclusives: &[bool],
) -> Result<Tensor, &'static str> {
    let rank = source.shape.len();
    if [
        starts.len(),
        ends.len(),
        steps.len(),
        keeps.len(),
        inclusives.len(),
    ]
    .iter()
    .any(|&len| len != rank)
    {
        return Err(ERR_ACCIPE_INVALID_INDEX);
    }
    let mut shape = Vec::with_capacity(rank);
    let mut strides = Vec::with_capacity(rank);
    let mut offset = source.offset;
    for axis in 0..rank {
        let step = steps[axis];
        let start = starts[axis];
        let end = ends[axis]
            .checked_add(i64::from(inclusives[axis]))
            .ok_or("tensor slice-nd shape overflow")?;
        if step < 1
            || start < 0
            || start > end
            || end > source.shape[axis]
            || (!keeps[axis] && start >= source.shape[axis])
        {
            return Err(ERR_ACCIPE_INVALID_INDEX);
        }
        let step_stride = isize::try_from(step).map_err(|_| "tensor slice-nd stride overflow")?;
        let axis_stride = source.strides[axis];
        let delta = isize::try_from(start)
            .map_err(|_| "tensor slice-nd offset overflow")?
            .checked_mul(axis_stride)
            .ok_or("tensor slice-nd stride overflow")?;
        offset = offset
            .checked_add(delta)
            .ok_or("tensor slice-nd offset overflow")?;
        if keeps[axis] {
            let extent = usize::try_from(end - start)
                .map_err(|_| "tensor slice-nd shape overflow")?
                .div_ceil(usize::try_from(step).map_err(|_| "tensor slice-nd shape overflow")?);
            shape.push(i64::try_from(extent).map_err(|_| "tensor slice-nd shape overflow")?);
            strides.push(
                axis_stride
                    .checked_mul(step_stride)
                    .ok_or("tensor slice-nd stride overflow")?,
            );
        }
    }
    Ok(Tensor {
        shape: collect(alloc, shape),
        strides: collect(alloc, strides),
        offset,
        cells: Rc::clone(&source.cells),
        lanes: source.lanes.as_ref().map(Rc::clone),
        edges: source.edges.clone(),
    })
}

/// Slice a dense tensor over axis zero: `(handle, start, end, step) -> handle`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_slice(
    arena: *const Arena,
    handle: i64,
    start: i64,
    end: i64,
    step: i64,
) -> i64 {
    let alloc = unsafe { allocator(arena) };
    let view = {
        // SAFETY: live arena; handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let rank = source.shape.len();
        if rank == 0 {
            exit_trap(
                "tensor slice requires rank at least one",
                TrapKind::ProgramLogic,
            );
        }
        let (start, end) = if start == end { (0, 0) } else { (start, end) };
        let mut starts = vec![0; rank];
        let mut ends: Vec<i64> = source.shape.iter().copied().collect();
        let mut steps = vec![1; rank];
        starts[0] = start;
        ends[0] = end;
        steps[0] = step;
        let keeps = vec![true; rank];
        let inclusives = vec![false; rank];
        slice_dense_view(alloc, source, &starts, &ends, &steps, &keeps, &inclusives)
            .unwrap_or_else(|message| exit_trap(message, TrapKind::ProgramLogic))
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Multi-axis strided slice with axis drops and inclusive endpoints:
/// `(handle, starts, ends, steps, keeps, inclusives) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and all five lists are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_slice_nd(
    arena: *const Arena,
    handle: i64,
    starts: *mut List,
    ends: *mut List,
    steps: *mut List,
    keeps: *mut List,
    inclusives: *mut List,
) -> i64 {
    // SAFETY: live descriptor lists.
    let starts = unsafe { index_list(starts, ERR_ACCIPE_INVALID_INDEX) };
    let ends = unsafe { index_list(ends, ERR_ACCIPE_INVALID_INDEX) };
    let steps = unsafe { index_list(steps, ERR_ACCIPE_INVALID_INDEX) };
    let bool_flags = |list: *mut List| -> Vec<bool> {
        unsafe { cells_of(list) }
            .into_iter()
            .map(|(tag, bits)| {
                if tag != TAG_BOOL {
                    exit_trap("bivalens list type mismatch", TrapKind::ProgramLogic);
                }
                bits != 0
            })
            .collect()
    };
    let keeps = bool_flags(keeps);
    let inclusives = bool_flags(inclusives);
    let alloc = unsafe { allocator(arena) };
    let view = {
        // SAFETY: live arena; handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        slice_dense_view(alloc, source, &starts, &ends, &steps, &keeps, &inclusives)
            .unwrap_or_else(|message| exit_trap(message, TrapKind::ProgramLogic))
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Shift a dense tensor's logical coordinate space as a lazy view: `(handle, shift list) -> handle`.
///
/// # Safety
///
/// `arena` is live, `handle` names a registered tensor, and `shift` is a live integer list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shift(
    arena: *const Arena,
    handle: i64,
    shift: *mut List,
) -> i64 {
    // SAFETY: live shift list.
    let shift: Vec<i128> = unsafe { cells_of(shift) }
        .into_iter()
        .map(|(tag, bits)| {
            if tag == TAG_INT {
                i128::from(bits)
            } else {
                exit_trap(ERR_TENSOR_EDGE_RANK_MISMATCH, TrapKind::ProgramLogic)
            }
        })
        .collect();
    let alloc = unsafe { allocator(arena) };
    let view = {
        // SAFETY: live arena; handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        if shift.len() != source.shape.len() {
            exit_trap(ERR_TENSOR_EDGE_RANK_MISMATCH, TrapKind::ProgramLogic);
        }
        let mut edges = source.edges.clone().unwrap_or_default();
        edges.push(EdgeShift {
            shift,
            policy: None,
        });
        Tensor {
            shape: collect(alloc, source.shape.iter().copied()),
            strides: collect(alloc, source.strides.iter().copied()),
            offset: source.offset,
            cells: Rc::clone(&source.cells),
            lanes: source.lanes.as_ref().map(Rc::clone),
            edges: Some(edges),
        }
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Resolve the newest unresolved edge shift under one built-in edge policy
/// (`0` clamp, `1` reflect, `2` wrap): `(handle, policy) -> handle`.
///
/// # Safety
///
/// `arena` is live and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_limes_builtin(
    arena: *const Arena,
    handle: i64,
    policy: i64,
) -> i64 {
    let policy = match policy {
        0 => BuiltinEdgePolicy::Clamp,
        1 => BuiltinEdgePolicy::Reflect,
        2 => BuiltinEdgePolicy::Wrap,
        _ => exit_trap(ERR_TENSOR_EDGE_POLICY_INVALID, TrapKind::ProgramLogic),
    };
    let alloc = unsafe { allocator(arena) };
    let view = {
        // SAFETY: live arena; handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let mut edges = source.edges.clone().unwrap_or_default();
        let Some(unresolved) = edges.iter_mut().rev().find(|edge| edge.policy.is_none()) else {
            exit_trap(ERR_TENSOR_EDGE_NOT_SHIFTED, TrapKind::ProgramLogic);
        };
        unresolved.policy = Some(policy);
        Tensor {
            shape: collect(alloc, source.shape.iter().copied()),
            strides: collect(alloc, source.strides.iter().copied()),
            offset: source.offset,
            cells: Rc::clone(&source.cells),
            lanes: source.lanes.as_ref().map(Rc::clone),
            edges: Some(edges),
        }
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, view, &[handle]) }
}

/// Select tensor lanes by a boolean mask tensor:
/// `(mask_tag, mask_bits, then_tag, then_bits, else_tag, else_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live; any `TAG_TENSOR` cell names a live registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_select(
    arena: *const Arena,
    mask_tag: i32,
    mask_bits: i64,
    then_tag: i32,
    then_bits: i64,
    else_tag: i32,
    else_bits: i64,
    kind: i64,
) -> i64 {
    if mask_tag != TAG_TENSOR {
        exit_trap("device bridge tensor select mask", TrapKind::ProgramLogic);
    }
    let packed_float_fmt = float_format_from_code(kind);
    let target_kind = if packed_float_fmt.is_some() {
        DenseKind::F64
    } else {
        kind_from_code(kind)
    };
    let alloc = unsafe { allocator(arena) };
    let (shape, cells, roots) = {
        // SAFETY: live arena; tensor tags name live registered tensors.
        let host = unsafe { host(arena) };
        let mask = host.get(mask_bits);
        let shape = clone_copy(&mask.shape);
        let count = mask.logical_len();
        let mut roots = vec![mask_bits];
        let then_tensor = if then_tag == TAG_TENSOR {
            let t = host.get(then_bits);
            if t.shape != mask.shape {
                exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
            }
            roots.push(then_bits);
            Some(t)
        } else {
            None
        };
        let else_tensor = if else_tag == TAG_TENSOR {
            let t = host.get(else_bits);
            if t.shape != mask.shape {
                exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
            }
            roots.push(else_bits);
            Some(t)
        } else {
            None
        };
        let branch_cell = |tensor: Option<&Tensor>, tag: i32, bits: i64, index: usize| -> u64 {
            let (cell_tag, cell_bits) = match tensor {
                Some(t) => (t.value_tag(), t.load_cell(index)),
                None => (tag, bits),
            };
            let cell_bits = if let Some(fmt) = packed_float_fmt
                && (cell_tag == TAG_FLOAT || cell_tag == TAG_FLOAT32)
            {
                crate::param_float::round(f64::from_bits(cell_bits as u64), fmt).to_bits() as i64
            } else {
                cell_bits
            };
            Tensor::store_cell(target_kind, (cell_tag, cell_bits))
                .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic))
        };
        let mut out = Cells::new(target_kind, alloc, count);
        for index in 0..count {
            let cond = mask.load_cell(index) != 0;
            let chosen = if cond {
                branch_cell(then_tensor, then_tag, then_bits, index)
            } else {
                branch_cell(else_tensor, else_tag, else_bits, index)
            };
            out.push(chosen);
        }
        (shape, out, roots)
    };
    // SAFETY: live arena; operand handles stay rooted across collection.
    unsafe { register(arena, Tensor::contiguous(alloc, shape, cells, None), &roots) }
}

/// Validate a rank-1 contiguous dense tensor backing for a zero-copy compact
/// field view without allocating:
/// `(handle, expected_kind, expected_len, elem_bytes, elem_align, cardinality_limit) -> handle`
/// (or `0` on failure).
/// When `cardinality_limit` is nonzero, the backing must be `u8`, `u32`, or `u64` and
/// every stored ordinal must be strictly less than `cardinality_limit as u64`.
///
/// # Safety
///
/// `arena` is live. Invalid or stale handles return `0` with a failure message rather
/// than trapping or dereferencing uninitialized storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_validate_compact_field(
    arena: *const Arena,
    handle: i64,
    expected_kind: i64,
    expected_len: i64,
    elem_bytes: i64,
    elem_align: i64,
    cardinality_limit: i64,
) -> i64 {
    let fail = |msg: &'static str| -> i64 {
        // SAFETY: live arena; failure message is consumed immediately on the zero-handle branch.
        unsafe { host(arena) }.compact_field_failure = Some(msg);
        0
    };
    let Some(expected_len_usize) = usize::try_from(expected_len).ok() else {
        return fail("compact field length overflows host index range");
    };
    let Some(elem_bytes_usize) = usize::try_from(elem_bytes).ok().filter(|&b| b > 0) else {
        return fail("compact field element size is invalid");
    };
    let Some(elem_align_usize) = usize::try_from(elem_align)
        .ok()
        .filter(|&a| a.is_power_of_two())
    else {
        return fail("compact field element alignment is invalid");
    };
    let Some(total_bytes) = expected_len_usize.checked_mul(elem_bytes_usize) else {
        return fail("compact field byte count overflows");
    };
    if isize::try_from(total_bytes).is_err() {
        return fail("compact field byte count overflows host address range");
    }
    let Some(want_kind) = DenseKind::from_code(expected_kind) else {
        return fail("compact field element kind is unsupported");
    };
    let limit = cardinality_limit as u64;
    if limit != 0 && !matches!(want_kind, DenseKind::U8 | DenseKind::U32 | DenseKind::U64) {
        return fail("compact field cardinality limit requires unsigned integer backing");
    }
    // SAFETY: live arena for the call.
    let registry = unsafe { host(arena) };
    let Some(index) = registry.live(handle) else {
        return fail("compact field backing tensor is not initialized or live");
    };
    let Some(TensorSlot::Dense(tensor)) = registry.entries[index].tensor.as_deref() else {
        return fail("compact field backing tensor must use dense scalar storage");
    };
    if tensor.lanes.is_some() || tensor.edges.is_some() {
        return fail("compact field backing tensor must be plain dense storage");
    }
    if tensor.kind() != want_kind {
        return fail("compact field backing tensor element kind mismatch");
    }
    if tensor.offset != 0
        || tensor.shape.as_slice() != [expected_len]
        || tensor.strides.as_slice() != [1]
    {
        return fail("compact field backing tensor extent or stride mismatch");
    }
    let Ok(cells) = tensor.cells.try_borrow() else {
        return fail("compact field backing tensor is mutably borrowed");
    };
    let aligned_and_sized = match (want_kind, &*cells) {
        (DenseKind::F32, Cells::F32(values, _)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
        }
        (DenseKind::F64, Cells::F64(values, _)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
        }
        (DenseKind::I32, Cells::I32(values, _)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
        }
        (DenseKind::I64, Cells::I64(values, _)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
        }
        (DenseKind::U8, Cells::U8(values, sparse)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
                && (limit == 0
                    || (sparse.is_empty() && values.iter().all(|&v| u64::from(v) < limit)))
        }
        (DenseKind::U32, Cells::U32(values, sparse)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
                && (limit == 0
                    || (sparse.is_empty() && values.iter().all(|&v| u64::from(v) < limit)))
        }
        (DenseKind::U64, Cells::U64(values)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
                && (limit == 0 || values.iter().all(|&v| v < limit))
        }
        (DenseKind::Bool, Cells::Bool(values, _)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
                && values.iter().all(|&b| b <= 1)
        }
        (DenseKind::Opt, Cells::Raw(DenseKind::Opt, values)) => {
            values.len() == expected_len_usize
                && (values.as_ptr() as usize).is_multiple_of(elem_align_usize)
        }
        _ => false,
    };
    if !aligned_and_sized {
        return fail("compact field backing storage failed length, alignment, or value check");
    }
    handle
}

/// The message of the latest compact field view validation failure: () -> text handle.
///
/// # Safety
///
/// `arena` is live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_compact_field_failure(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    let message = unsafe { host(arena) }
        .compact_field_failure
        .take()
        .unwrap_or("compact field backing validation failed");
    text_new(arena, message.as_bytes()) as i64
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

fn check_dense_scalar_buffer(
    tensor: &Tensor,
    want_kind: DenseKind,
    expected_len: usize,
    elem_align: usize,
) -> bool {
    let Ok(cells) = tensor.cells.try_borrow() else {
        return false;
    };
    match (want_kind, &*cells) {
        (DenseKind::F32, Cells::F32(values, _)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::F64, Cells::F64(values, _)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::I32, Cells::I32(values, _)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::I64, Cells::I64(values, _)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::U8, Cells::U8(values, _)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::U32, Cells::U32(values, _)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::U64, Cells::U64(values)) => {
            values.len() == expected_len && (values.as_ptr() as usize).is_multiple_of(elem_align)
        }
        (DenseKind::Bool, Cells::Bool(values, _)) => {
            values.len() == expected_len
                && (values.as_ptr() as usize).is_multiple_of(elem_align)
                && values.iter().all(|&b| b <= 1)
        }
        _ => false,
    }
}

/// Validate an observation record's `(values, valid)` dense scalar tensors for a
/// zero-copy rectangular masked field view without allocating:
/// `(values_handle, valid_handle, expected_kind, elem_bytes, elem_align, shape_ptr, shape_len, mask_ptr, mask_len) -> 1|0`.
///
/// # Safety
///
/// `arena` is live. When `shape_len > 0`, `shape_ptr` points to `shape_len` initialized
/// `i64` words. When `mask_len > 0`, `mask_ptr` points to `mask_len` initialized bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_validate_masked_field(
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
    let fail = |msg: &'static str| -> i64 {
        // SAFETY: live arena; failure message is consumed immediately on the zero branch.
        unsafe { host(arena) }.masked_field_failure = Some(msg);
        0
    };
    let Some(rank) = usize::try_from(shape_len).ok().filter(|&r| r > 0) else {
        return fail("masked field rank must be at least 1");
    };
    if shape_ptr.is_null() {
        return fail("masked field shape pointer is null");
    }
    // SAFETY: caller guarantees `shape_ptr` covers `rank` initialized `i64` words.
    let expected_shape = unsafe { std::slice::from_raw_parts(shape_ptr, rank) };
    let mut expected_capacity: usize = 1;
    for &dim in expected_shape {
        let Some(dim_usize) = usize::try_from(dim).ok() else {
            return fail("masked field extent is negative or overflows host index range");
        };
        let Some(next) = expected_capacity.checked_mul(dim_usize) else {
            return fail("masked field capacity overflows host index range");
        };
        expected_capacity = next;
    }
    let Some(elem_bytes_usize) = usize::try_from(elem_bytes).ok().filter(|&b| b > 0) else {
        return fail("masked field element size is invalid");
    };
    let Some(elem_align_usize) = usize::try_from(elem_align)
        .ok()
        .filter(|&a| a.is_power_of_two())
    else {
        return fail("masked field element alignment is invalid");
    };
    let Some(total_bytes) = expected_capacity.checked_mul(elem_bytes_usize) else {
        return fail("masked field byte count overflows");
    };
    if isize::try_from(total_bytes).is_err() {
        return fail("masked field byte count overflows host address range");
    }
    let expected_mask_len = expected_capacity.div_ceil(8);
    let Some(mask_len_usize) = usize::try_from(mask_len).ok() else {
        return fail("masked field mask length is invalid");
    };
    if mask_len_usize != expected_mask_len {
        return fail("masked field mask length mismatch");
    }
    let expected_mask: &[u8] = if mask_len_usize == 0 {
        &[]
    } else {
        if mask_ptr.is_null() {
            return fail("masked field mask pointer is null");
        }
        // SAFETY: caller guarantees `mask_ptr` covers `mask_len_usize` initialized bytes.
        unsafe { std::slice::from_raw_parts(mask_ptr, mask_len_usize) }
    };
    let Some(want_kind) = DenseKind::from_code(expected_kind) else {
        return fail("masked field element kind is unsupported");
    };
    // SAFETY: live arena for the call.
    let registry = unsafe { host(arena) };
    let Some(values_idx) = registry.live(values_handle) else {
        return fail("masked field values tensor is not initialized or live");
    };
    let Some(TensorSlot::Dense(values_tensor)) = registry.entries[values_idx].tensor.as_deref()
    else {
        return fail("masked field values tensor must use dense scalar storage");
    };
    if values_tensor.lanes.is_some() || values_tensor.edges.is_some() {
        return fail("masked field values tensor must use plain dense storage");
    }
    if values_tensor.kind() != want_kind {
        return fail("masked field values tensor element kind mismatch");
    }
    if values_tensor.offset != 0
        || values_tensor.shape.as_slice() != expected_shape
        || !check_contiguous_row_major_strides(expected_shape, values_tensor.strides.as_slice())
    {
        return fail("masked field values tensor shape or stride mismatch");
    }
    if !check_dense_scalar_buffer(
        values_tensor,
        want_kind,
        expected_capacity,
        elem_align_usize,
    ) {
        return fail("masked field values storage failed length, alignment, or value check");
    }
    let Some(valid_idx) = registry.live(valid_handle) else {
        return fail("masked field valid mask tensor is not initialized or live");
    };
    let Some(TensorSlot::Dense(valid_tensor)) = registry.entries[valid_idx].tensor.as_deref()
    else {
        return fail("masked field valid mask tensor must use dense bool storage");
    };
    if valid_tensor.lanes.is_some() || valid_tensor.edges.is_some() {
        return fail("masked field valid mask tensor must use plain dense storage");
    }
    if valid_tensor.kind() != DenseKind::Bool {
        return fail("masked field valid mask tensor element kind must be bool");
    }
    if valid_tensor.offset != 0
        || valid_tensor.shape.as_slice() != expected_shape
        || !check_contiguous_row_major_strides(expected_shape, valid_tensor.strides.as_slice())
    {
        return fail("masked field valid mask tensor shape or stride mismatch");
    }
    let Ok(valid_cells) = valid_tensor.cells.try_borrow() else {
        return fail("masked field valid mask tensor is mutably borrowed");
    };
    let Cells::Bool(valid_bytes, _) = &*valid_cells else {
        return fail("masked field valid mask tensor must use bool storage");
    };
    if valid_bytes.len() != expected_capacity {
        return fail("masked field valid mask length mismatch");
    }
    for (pos, &actual) in valid_bytes.iter().enumerate() {
        if actual > 1 {
            return fail("masked field valid mask contains noncanonical boolean byte");
        }
        let expected = ((expected_mask[pos >> 3] >> (pos & 7)) & 1) != 0;
        if (actual != 0) != expected {
            return fail("masked field validity mask does not agree with domain membership");
        }
    }
    1
}

/// The message of the latest masked field view validation failure: () -> text handle.
///
/// # Safety
///
/// `arena` is live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_masked_field_failure(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    let message = unsafe { host(arena) }
        .masked_field_failure
        .take()
        .unwrap_or("masked field backing validation failed");
    text_new(arena, message.as_bytes()) as i64
}

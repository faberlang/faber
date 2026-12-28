use super::*;

#[cfg(test)]
#[path = "tensor_shape_map_abi_test.rs"]
mod tests;

/// Create a vector-element tensor by repeating one fill vector: every logical
/// cell is an independent copy of the fill lane cells, as the interpreter's
/// boxed construction does. Lane tensors serve creation, shape, the coordinate
/// read/write of one lane vector and flatten; the dense arithmetic traps by name.
///
/// # Safety
///
/// `fill` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_create_lanes(
    arena: *const Arena,
    fill: *mut List,
    shape: *mut List,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    let _ = kind_from_code(lane_kind);
    let Ok(lanes) = usize::try_from(lanes) else {
        exit_trap(
            trap_text::clif::TENSOR_LANES_UNDERFLOW,
            TrapKind::ProgramLogic,
        )
    };
    // SAFETY: live list handles for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    // SAFETY: live list handle for the call.
    let lane_cells = unsafe { cells_of(fill) };
    if lane_cells.len() != lanes {
        exit_trap(
            trap_text::clif::TENSOR_CREATE_LANE_COUNT,
            TrapKind::ProgramLogic,
        );
    }
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    let alloc = unsafe { allocator(arena) };
    let lane_cells = collect(alloc, lane_cells);
    let mut lane_storage = RegionVec::with_capacity_in(count, alloc);
    lane_storage.resize_with(count, || clone_copy(&lane_cells));
    let tensor = Tensor::contiguous(
        alloc,
        collect(alloc, shape),
        Cells::new(DenseKind::F64, alloc, 0),
        Some(lane_storage),
    );
    // SAFETY: live arena for the call.
    unsafe { register(arena, tensor, &[]) }
}

/// One decoded shape expression, the descriptor subset the encoder emits.
enum ShapeExpr {
    Literal(u64),
    ScalarArgument(u32),
    TensorAxis {
        argument: u32,
        axis: u32,
    },
    Product(Vec<ShapeExpr>),
    Affine {
        base: Box<ShapeExpr>,
        offset: i128,
    },
    Divide {
        numerator: Box<ShapeExpr>,
        divisor: u64,
    },
}

/// Read four little-endian bytes, or end the run on a short descriptor.
fn u32_at(bytes: &[u8], at: &mut usize) -> u32 {
    let Some(word) = bytes.get(*at..*at + 4) else {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        )
    };
    *at += 4;
    u32::from_le_bytes(word.try_into().expect("four bytes"))
}

/// Read eight little-endian bytes, or end the run on a short descriptor.
fn u64_at(bytes: &[u8], at: &mut usize) -> u64 {
    let Some(word) = bytes.get(*at..*at + 8) else {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        )
    };
    *at += 8;
    u64::from_le_bytes(word.try_into().expect("eight bytes"))
}

/// Decode one shape expression from the descriptor encoding of
/// `encode_shape_check`; field-axis expressions have no opcode and never cross.
fn shape_expr(bytes: &[u8], at: &mut usize) -> ShapeExpr {
    let Some(&opcode) = bytes.get(*at) else {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        )
    };
    *at += 1;
    match opcode {
        0 => ShapeExpr::Literal(u64_at(bytes, at)),
        1 => ShapeExpr::ScalarArgument(u32_at(bytes, at)),
        2 => {
            let argument = u32_at(bytes, at);
            let axis = u32_at(bytes, at);
            ShapeExpr::TensorAxis { argument, axis }
        }
        3 => {
            let count = u32_at(bytes, at) as usize;
            let mut factors = Vec::with_capacity(count);
            for _ in 0..count {
                factors.push(shape_expr(bytes, at));
            }
            ShapeExpr::Product(factors)
        }
        4 => {
            let base = shape_expr(bytes, at);
            let mut word = [0u8; 16];
            for byte in &mut word {
                let Some(&next) = bytes.get(*at) else {
                    exit_trap(
                        trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
                        TrapKind::ProgramLogic,
                    )
                };
                *byte = next;
                *at += 1;
            }
            ShapeExpr::Affine {
                base: Box::new(base),
                offset: i128::from_le_bytes(word),
            }
        }
        5 => {
            let numerator = shape_expr(bytes, at);
            ShapeExpr::Divide {
                numerator: Box::new(numerator),
                divisor: u64_at(bytes, at),
            }
        }
        _ => exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        ),
    }
}

/// One shape argument: a scalar cell, a registry tensor handle, an absent optional (`none`),
/// or an unreadable cell whose reads fail by name.
enum ShapeArgument {
    Scalar(i64),
    Tensor(i64),
    None,
    Unreadable,
}

/// Decode one tagged shape argument cell, unwrapping a present optional wrapper when needed.
///
/// # Safety
///
/// A non-null `TAG_OPT` cell points to a live `Present` box for the duration of the call.
unsafe fn decode_shape_argument(tag: i32, bits: i64) -> ShapeArgument {
    match tag {
        TAG_INT => ShapeArgument::Scalar(bits),
        TAG_TENSOR => ShapeArgument::Tensor(bits),
        crate::TAG_OPT => {
            if bits == 0 {
                ShapeArgument::None
            } else {
                // SAFETY: non-null optional cell points to a live `Present` payload.
                let present = unsafe { &*(bits as *const crate::Present) };
                unsafe { decode_shape_argument(present.tag, present.bits) }
            }
        }
        _ => ShapeArgument::Unreadable,
    }
}

/// The shape-check argument list from a runtime list of tagged cells.
///
/// # Safety
///
/// `list` is a live runtime list handle for the call.
unsafe fn shape_arguments(list: *mut List) -> Vec<ShapeArgument> {
    // SAFETY: live list handle for the call.
    unsafe { cells_of(list) }
        .into_iter()
        .map(|(tag, bits)| unsafe { decode_shape_argument(tag, bits) })
        .collect()
}

/// Whether `expression` references an absent (`none`) optional argument.
fn shape_expr_uses_none(expression: &ShapeExpr, arguments: &[ShapeArgument]) -> bool {
    match expression {
        ShapeExpr::Literal(_) => false,
        ShapeExpr::ScalarArgument(argument) | ShapeExpr::TensorAxis { argument, .. } => {
            matches!(arguments.get(*argument as usize), Some(ShapeArgument::None))
        }
        ShapeExpr::Product(factors) => factors
            .iter()
            .any(|factor| shape_expr_uses_none(factor, arguments)),
        ShapeExpr::Affine { base, .. } => shape_expr_uses_none(base, arguments),
        ShapeExpr::Divide { numerator, .. } => shape_expr_uses_none(numerator, arguments),
    }
}

/// Evaluate one shape expression to an extent, with the interpreter's failure
/// text for an inevaluable expression.
fn shape_value(
    arena: *const Arena,
    expression: &ShapeExpr,
    arguments: &[ShapeArgument],
) -> Result<u64, String> {
    match expression {
        ShapeExpr::Literal(value) => Ok(*value),
        ShapeExpr::ScalarArgument(argument) => match arguments.get(*argument as usize) {
            Some(ShapeArgument::Scalar(value)) => {
                u64::try_from(*value).map_err(|_| TENSOR_SHAPE_SCALAR_NEGATIVE.to_owned())
            }
            Some(_) => Err(trap_text::TENSOR_SHAPE_SCALAR_NOT_INTEGER.to_owned()),
            None => Err(trap_text::TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE.to_owned()),
        },
        ShapeExpr::TensorAxis { argument, axis } => {
            let Some(ShapeArgument::Tensor(handle)) = arguments.get(*argument as usize) else {
                return Err(trap_text::TENSOR_SHAPE_AXIS_NOT_TENSOR.to_owned());
            };
            // SAFETY: live arena for the evaluation; the handle names a registry tensor.
            let tensor = unsafe { host(arena) }.get(*handle);
            let Some(dimension) = usize::try_from(*axis)
                .ok()
                .and_then(|axis| tensor.shape.get(axis).copied())
            else {
                return Err(trap_text::TENSOR_SHAPE_AXIS_OUT_OF_RANGE.to_owned());
            };
            u64::try_from(dimension).map_err(|_| trap_text::TENSOR_SHAPE_EXTENT_NEGATIVE.to_owned())
        }
        ShapeExpr::Product(factors) => factors.iter().try_fold(1_u64, |product, factor| {
            product
                .checked_mul(shape_value(arena, factor, arguments)?)
                .ok_or_else(|| trap_text::TENSOR_SHAPE_PRODUCT_OVERFLOW.to_owned())
        }),
        ShapeExpr::Affine { base, offset } => {
            let base = i128::from(shape_value(arena, base, arguments)?);
            let affine = base
                .checked_add(*offset)
                .ok_or_else(|| trap_text::TENSOR_SHAPE_AFFINE_OVERFLOW.to_owned())?;
            u64::try_from(affine).map_err(|_| trap_text::TENSOR_SHAPE_AFFINE_NEGATIVE.to_owned())
        }
        ShapeExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return Err(trap_text::TENSOR_SHAPE_DIVISOR_ZERO.to_owned());
            }
            let numerator = shape_value(arena, numerator, arguments)?;
            if numerator % divisor != 0 {
                return Err(trap_text::TENSOR_SHAPE_DIVISION_INEXACT.to_owned());
            }
            Ok(numerator / divisor)
        }
    }
}

/// Evaluate serialized shape-check obligations against tagged call arguments:
/// null when every relation holds, or a text handle carrying the mismatch.
///
/// # Safety
///
/// `descriptor` is readable for `length` bytes, and `arguments` is a live
/// runtime list handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shape_check(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> i64 {
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the lowering emitted the descriptor as module data, readable for
    // the run.
    let bytes: &[u8] = if descriptor.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    // SAFETY: live argument list handle for the call.
    let arguments = unsafe { shape_arguments(arguments) };
    // The encoder writes the relations' expressions first, then the bindings;
    // evaluation covers the bindings first, as the bridge does.
    let mut at = 0;
    let relations = u32_at(bytes, &mut at);
    let bindings = u32_at(bytes, &mut at);
    let mut relation_exprs = Vec::with_capacity(relations as usize);
    for _ in 0..relations {
        let left = shape_expr(bytes, &mut at);
        let right = shape_expr(bytes, &mut at);
        relation_exprs.push((left, right));
    }
    let mut binding_exprs = Vec::with_capacity(bindings as usize);
    for _ in 0..bindings {
        let _parameter = u32_at(bytes, &mut at);
        binding_exprs.push(shape_expr(bytes, &mut at));
    }
    for witness in &binding_exprs {
        if shape_expr_uses_none(witness, &arguments) {
            continue;
        }
        if let Err(message) = shape_value(arena, witness, &arguments) {
            return text_new(arena, message.as_bytes()) as i64;
        }
    }
    for (left, right) in &relation_exprs {
        if shape_expr_uses_none(left, &arguments) || shape_expr_uses_none(right, &arguments) {
            continue;
        }
        let left = match shape_value(arena, left, &arguments) {
            Ok(value) => value,
            Err(message) => return text_new(arena, message.as_bytes()) as i64,
        };
        let right = match shape_value(arena, right, &arguments) {
            Ok(value) => value,
            Err(message) => return text_new(arena, message.as_bytes()) as i64,
        };
        if left != right {
            let message = trap_text::tensor_runtime_shape_mismatch(left, right);
            return text_new(arena, message.as_bytes()) as i64;
        }
    }
    0
}

/// Evaluate one serialized shape extent against tagged call arguments, returning the exact
/// `u64` extent. An invalid extent terminates the run with its failure text.
///
/// # Safety
///
/// `descriptor` is readable for `length` bytes, and `arguments` is a live
/// runtime list handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shape_size(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> u64 {
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: module data, readable for the run.
    let bytes: &[u8] = if descriptor.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    // SAFETY: live argument list handle for the call.
    let arguments = unsafe { shape_arguments(arguments) };
    let mut at = 0;
    let relations = u32_at(bytes, &mut at);
    let bindings = u32_at(bytes, &mut at);
    if relations != 0 || bindings == 0 {
        exit_trap(
            trap_text::clif::TENSOR_SHAPE_DESCRIPTOR,
            TrapKind::ProgramLogic,
        );
    }
    let _parameter = u32_at(bytes, &mut at);
    match shape_value(arena, &shape_expr(bytes, &mut at), &arguments) {
        Ok(extent) => extent,
        Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
    }
}

/// Scalar fill: (handle, value tag, value bits, copy flag) -> handle. A bound
/// result (flag set) is a fresh tensor of the receiver's shape; a dropped
/// result writes the receiver's existing storage and returns its handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handle names a registry tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_fill(
    arena: *const Arena,
    handle: i64,
    value_tag: i32,
    value_bits: i64,
    copy: i32,
) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let (kind, shape, length) = {
        let tensor = unsafe { host(arena) }.get(handle);
        (
            tensor.kind(),
            clone_copy(&tensor.shape),
            tensor.logical_len(),
        )
    };
    let cell = Tensor::store_cell(kind, (value_tag, value_bits))
        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic));
    if copy != 0 {
        let alloc = unsafe { allocator(arena) };
        // SAFETY: live arena for the call.
        unsafe {
            register(
                arena,
                Tensor::contiguous(alloc, shape, Cells::filled(kind, alloc, length, cell), None),
                &[handle],
            )
        }
    } else {
        // SAFETY: live arena; the handle names the same registry tensor.
        let tensor = unsafe { host(arena) }.get(handle);
        let contiguous = tensor.is_contiguous();
        let backing_len = tensor.backing_len();
        if contiguous {
            tensor.cells.borrow_mut().fill(cell);
        } else {
            let mut cells = tensor.cells.borrow_mut();
            for logical in 0..length {
                let physical = tensor
                    .physical_offset_in_backing(logical, backing_len)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                cells.set_raw(physical, cell);
            }
        }
        handle
    }
}

/// Row broadcast fill: (handle, fill handle, copy flag) -> handle. The fill tensor's shape
/// must equal the receiver's shape without its last axis, the shape rule AIR `Fill` gives
/// the expansion of a last-axis reduction; each fill cell fills one row of the receiver's
/// last axis (`receiver[r, j] = fill[r]`). A bound result (flag set) is a fresh tensor; a
/// dropped result writes the receiver's existing storage and returns its handle. An
/// incompatible fill shape traps like any broadcast mismatch.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handles name registry tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_fill_row(
    arena: *const Arena,
    handle: i64,
    fill: i64,
    copy: i32,
) -> i64 {
    // SAFETY: live arena; both handles name registry tensors.
    let (kind, shape, cells_len) = {
        let tensor = unsafe { host(arena) }.get(handle);
        (
            tensor.kind(),
            clone_copy(&tensor.shape),
            tensor.logical_len(),
        )
    };
    let (fill_kind, fill_shape, fill_cells) = {
        let source = unsafe { host(arena) }.get(fill);
        let alloc = source.allocator();
        (
            source.kind(),
            clone_copy(&source.shape),
            source.materialize_cells(alloc),
        )
    };
    let rows = tensor_shape_element_count(&fill_shape)
        .unwrap_or_else(|| exit_trap(ERR_BROADCAST_SHAPE, TrapKind::ProgramLogic));
    let last = usize::try_from(*shape.last().unwrap_or(&0)).unwrap_or(0);
    if kind != fill_kind
        || fill_shape.len() + 1 != shape.len()
        || fill_shape
            .iter()
            .zip(&shape)
            .any(|(fill, cell)| fill != cell)
        || fill_cells.len() != rows
        || cells_len != rows.saturating_mul(last)
    {
        exit_trap(ERR_BROADCAST_SHAPE, TrapKind::ProgramLogic);
    }
    // Row-major dense layout: one row of `last` cells per fill cell. A zero
    // last axis leaves no cells to write, and the closure never divides.
    let alloc = unsafe { allocator(arena) };
    let broadcast = fill_cells.repeat_each(last, alloc);
    if copy != 0 {
        // SAFETY: live arena for the call; both source handles stay rooted.
        unsafe {
            register(
                arena,
                Tensor::contiguous(alloc, shape, broadcast, None),
                &[handle, fill],
            )
        }
    } else {
        // SAFETY: live arena; the handle names the same registry tensor.
        let tensor = unsafe { host(arena) }.get(handle);
        let contiguous = tensor.is_contiguous();
        let backing_len = tensor.backing_len();
        if contiguous {
            tensor.cells.borrow_mut().copy_from(&broadcast);
        } else {
            let mut cells = tensor.cells.borrow_mut();
            for logical in 0..cells_len {
                let physical = tensor
                    .physical_offset_in_backing(logical, backing_len)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                cells.set_raw(physical, broadcast.raw(logical));
            }
        }
        handle
    }
}

/// Deep-copy one tensor: (handle) -> handle. A `copy` binding is independent
/// storage, so writes through one name never cross the other.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handle names a registry tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_duplicate(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let copy = {
        let tensor = unsafe { host(arena) }.get(handle);
        let alloc = tensor.allocator();
        let lanes = tensor.lanes.as_ref().map(|lanes| {
            let lanes = lanes.borrow();
            let len = tensor.logical_len();
            let lane_alloc = *lanes.allocator();
            let mut copy = RegionVec::with_capacity_in(len, lane_alloc);
            for logical in 0..len {
                let physical = tensor
                    .physical_offset(logical)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                copy.push(clone_copy(&lanes[physical]));
            }
            copy
        });
        let cells = if lanes.is_some() {
            Cells::new(tensor.kind(), alloc, 0)
        } else {
            tensor.materialize_cells(alloc)
        };
        Tensor::contiguous(alloc, clone_copy(&tensor.shape), cells, lanes)
    };
    // SAFETY: live arena; the source handle is an extra root for the collection.
    unsafe { register(arena, copy, &[handle]) }
}

/// Open a root frame of `words` zeroed words for the calling function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_frame_enter(arena: *const Arena, words: i64) -> *mut i64 {
    usize::try_from(words)
        .ok()
        .and_then(|count| unsafe { host(arena) }.roots.enter(count))
        .unwrap_or_else(|| exit_trap(trap_text::clif::TENSOR_FRAME_STACK, TrapKind::ProgramLogic))
}

/// Close the root frame at `base`, and any above it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_frame_leave(arena: *const Arena, base: *mut i64) {
    // SAFETY: live arena for the call.
    unsafe { host(arena) }.roots.leave(base);
}

/// Apply a numeric elementwise tensor conversion (`op == 102` for float targets,
/// `op == 104` for trapping fixed-width integer targets) on the AOT object route.
#[unsafe(no_mangle)]
#[expect(
    clippy::cast_precision_loss,
    reason = "explicit integer-to-float tensor conversion follows IEEE binary64 widening"
)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_map(
    arena: *const Arena,
    handle: i64,
    op: i64,
    code: i64,
) -> i64 {
    let converted = {
        // SAFETY: live arena; the handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let alloc = source.allocator();
        let len = source.logical_len();
        let shape = clone_copy(&source.shape);
        let source_kind = source.kind();
        match op {
            0 => {
                // Elementwise abs (`abs`).
                let target_kind = kind_from_code(code);
                let cells = from_fn(alloc, len, |offset| {
                    let raw = source.load_cell(offset);
                    match source_kind {
                        DenseKind::F32 | DenseKind::F64 => {
                            let val = f64::from_bits(raw as u64).abs();
                            match target_kind {
                                DenseKind::F32 => u64::from((val as f32).to_bits()),
                                DenseKind::F64 => val.to_bits(),
                                _ => exit_trap(
                                    trap_text::TENSOR_STORE_ELEMENT_KIND,
                                    TrapKind::ProgramLogic,
                                ),
                            }
                        }
                        DenseKind::I32 | DenseKind::I64 => {
                            if target_kind == DenseKind::U64 {
                                raw.unsigned_abs()
                            } else {
                                let abs = raw.checked_abs().unwrap_or_else(|| {
                                    exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                });
                                match target_kind {
                                    DenseKind::I32 => {
                                        let v = i32::try_from(abs).unwrap_or_else(|_| {
                                            exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                        });
                                        u64::from(v as u32)
                                    }
                                    DenseKind::I64 => abs as u64,
                                    DenseKind::U32 => {
                                        let v = u32::try_from(abs).unwrap_or_else(|_| {
                                            exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                        });
                                        u64::from(v)
                                    }
                                    DenseKind::U8 => {
                                        let v = u8::try_from(abs).unwrap_or_else(|_| {
                                            exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                        });
                                        u64::from(v)
                                    }
                                    _ => exit_trap(
                                        trap_text::TENSOR_STORE_ELEMENT_KIND,
                                        TrapKind::ProgramLogic,
                                    ),
                                }
                            }
                        }
                        DenseKind::U8 | DenseKind::U32 | DenseKind::U64 => raw as u64,
                        _ => {
                            exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
                        }
                    }
                });
                Tensor::contiguous(
                    alloc,
                    shape,
                    Cells::from_raw(target_kind, alloc, cells),
                    None,
                )
            }
            1..=26 | 100 | 101 | 103 | 105 | 106 | 107 => {
                if op == 100 && !source_kind.is_float() {
                    let target_kind = kind_from_code(code);
                    let cells = from_fn(alloc, len, |offset| {
                        let raw = source.load_cell(offset);
                        let val = match source_kind {
                            DenseKind::I32 | DenseKind::I64 => raw.max(0) as u64,
                            DenseKind::U8 | DenseKind::U32 | DenseKind::U64 => raw as u64,
                            _ => exit_trap(
                                trap_text::TENSOR_STORE_ELEMENT_KIND,
                                TrapKind::ProgramLogic,
                            ),
                        };
                        match target_kind {
                            DenseKind::I32 => u64::from((val as i32) as u32),
                            DenseKind::I64 | DenseKind::U64 => val,
                            DenseKind::U32 => u64::from(val as u32),
                            DenseKind::U8 => u64::from(val as u8),
                            _ => exit_trap(
                                trap_text::TENSOR_STORE_ELEMENT_KIND,
                                TrapKind::ProgramLogic,
                            ),
                        }
                    });
                    Tensor::contiguous(
                        alloc,
                        shape,
                        Cells::from_raw(target_kind, alloc, cells),
                        None,
                    )
                } else {
                    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
                    let is_packed_float = float_format_from_code(code).is_some();
                    // Mirror `clif_device_lift::tensor_map`: MIR unary activations/transcendentals
                    // (`101 | 103 | 105 | 106 | 107`) keep the binary64 carrier on `f32` so chains
                    // (such as reverse-mode AD companions) round once at typed boundaries rather
                    // than after every intermediate op.
                    let storage_kind = if target_kind == DenseKind::F32
                        && !is_packed_float
                        && matches!(op, 101 | 103 | 105 | 106 | 107)
                    {
                        DenseKind::F64
                    } else {
                        target_kind
                    };
                    let cells = from_fn(alloc, len, |offset| {
                        let value = cell_f64(source_kind, source.load_cell(offset));
                        let out = match op {
                            1 => value.sqrt(),
                            2 => value.cbrt(),
                            3 => value.exp(),
                            4 => value.ln(),
                            5 => value.log10(),
                            6 => value.sin(),
                            7 => value.cos(),
                            8 => value.tan(),
                            9 => value.asin(),
                            10 => value.acos(),
                            11 => value.atan(),
                            12 => value.sinh(),
                            13 => value.cosh(),
                            14 => value.tanh(),
                            15 => value.asinh(),
                            16 => value.acosh(),
                            17 => value.atanh(),
                            18 => value.exp2(),
                            19 => value.log2(),
                            20 => value.exp_m1(),
                            21 => value.ln_1p(),
                            22 => value.signum(),
                            23 => value.floor(),
                            24 => value.ceil(),
                            25 => value.round_ties_even(),
                            26 => value.trunc(),
                            100 => value.max(0.0),
                            101 => {
                                let alpha = (2.0 / std::f64::consts::PI).sqrt();
                                let beta = 0.044_715;
                                0.5 * value
                                    * (1.0
                                        + (alpha * (value + beta * (value * value * value))).tanh())
                            }
                            103 => {
                                let res = value.exp();
                                if !res.is_finite() {
                                    exit_trap("tensor exp overflow", TrapKind::ProgramLogic);
                                }
                                res
                            }
                            105 => {
                                if !(value > 0.0) {
                                    exit_trap(
                                        "tensor log requires positive input",
                                        TrapKind::ProgramLogic,
                                    );
                                }
                                let res = value.ln();
                                if !res.is_finite() {
                                    exit_trap(
                                        "tensor log produced non-finite result",
                                        TrapKind::ProgramLogic,
                                    );
                                }
                                res
                            }
                            106 => {
                                if value < 0.0 {
                                    exit_trap(
                                        "tensor sqrt of negative float",
                                        TrapKind::ProgramLogic,
                                    );
                                }
                                value.sqrt()
                            }
                            107 => value.tanh(),
                            _ => trap_store_element_kind(),
                        };
                        let out = if is_packed_float {
                            crate::param_float::round(out, packed_fmt)
                        } else {
                            out
                        };
                        match storage_kind {
                            DenseKind::F32 => u64::from((out as f32).to_bits()),
                            DenseKind::F64 => out.to_bits(),
                            _ => trap_store_element_kind(),
                        }
                    });
                    Tensor::contiguous(
                        alloc,
                        shape,
                        Cells::from_raw(storage_kind, alloc, cells),
                        None,
                    )
                }
            }
            102 => {
                let (target_kind, packed_fmt) = float_target_kind_and_format(code);
                let is_packed_float = float_format_from_code(code).is_some();
                let cells = from_fn(alloc, len, |offset| {
                    let raw = source.load_cell(offset);
                    let float = match source_kind {
                        DenseKind::F32 | DenseKind::F64 => f64::from_bits(raw as u64),
                        DenseKind::U64 => (raw as u64) as f64,
                        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
                            raw as f64
                        }
                        DenseKind::Bool
                        | DenseKind::Text
                        | DenseKind::Opt
                        | DenseKind::Cf32
                        | DenseKind::Cf64 => trap_store_element_kind(),
                    };
                    let float = if is_packed_float {
                        crate::param_float::round(float, packed_fmt)
                    } else {
                        float
                    };
                    match target_kind {
                        DenseKind::F32 => u64::from((float as f32).to_bits()),
                        DenseKind::F64 => float.to_bits(),
                        _ => trap_store_element_kind(),
                    }
                });
                Tensor::contiguous(
                    alloc,
                    shape,
                    Cells::from_raw(target_kind, alloc, cells),
                    None,
                )
            }
            104 => {
                let (target_kind, low, high, is_u64) = integer_narrowing_target(code);
                let cells = from_fn(alloc, len, |offset| {
                    let raw = source.load_cell(offset);
                    source
                        .narrow_integer_cell(raw, target_kind, low, high, is_u64)
                        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic))
                });
                Tensor::contiguous(
                    alloc,
                    shape,
                    Cells::from_raw(target_kind, alloc, cells),
                    None,
                )
            }
            _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
        }
    };
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register(arena, converted, &[handle]) }
}

/// Apply a binary elementwise tensor math operation over two equal-shape
/// tensor handles (`op == 0` is atan2, `op == 1` is hypot) on the AOT object
/// route: (left handle, right handle, op, dense kind code) -> handle. Each
/// element pair computes in binary64 and a binary32 result kind narrows per
/// element, as the JIT bridge's `tensor_map2` does. Shape mismatch and a
/// non-float cell trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_map2(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    op: i64,
    code: i64,
) -> i64 {
    let target_kind = DenseKind::from_code(code)
        .unwrap_or_else(|| exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic));
    let combined = {
        // SAFETY: live arena; the handles name registry tensors.
        let host = unsafe { host(arena) };
        let left = host.get(left_handle);
        let right = host.get(right_handle);
        if left.shape != right.shape {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let alloc = left.allocator();
        let shape = clone_copy(&left.shape);
        let len = left.logical_len();
        if len != right.logical_len() {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let left_kind = left.kind();
        let right_kind = right.kind();
        let cells = from_fn(alloc, len, |offset| {
            let y = cell_f64(left_kind, left.load_cell(offset));
            let x = cell_f64(right_kind, right.load_cell(offset));
            let value = match op {
                0 => y.atan2(x),
                1 => y.hypot(x),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            };
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; the source handles stay rooted across collection.
    unsafe { register(arena, combined, &[left_handle, right_handle]) }
}

/// Scale every element of a float tensor by a scalar integer exponent `k` on the AOT object
/// route: `(left_handle, k_bits, unsigned_exp, dense kind code) -> handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_ldexp_scalar(
    arena: *const Arena,
    left_handle: i64,
    k_bits: i64,
    unsigned_exp: i32,
    code: i64,
) -> i64 {
    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
    let unsigned_flag = i8::from(unsigned_exp != 0);
    let scaled = {
        // SAFETY: live arena; handle names a registry tensor.
        let host = unsafe { host(arena) };
        let left = host.get(left_handle);
        let alloc = left.allocator();
        let len = left.logical_len();
        let shape = clone_copy(&left.shape);
        let cells = from_fn(alloc, len, |offset| {
            let x = f64::from_bits(left.load_cell(offset) as u64);
            let value = crate::param_float::ldexp(x, k_bits, unsigned_flag, packed_fmt);
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; source handle stays rooted across collection.
    unsafe { register(arena, scaled, &[left_handle]) }
}

/// Elementwise `x.ldexp(k)` over a float tensor and an equal-shape integer tensor on the AOT
/// object route: `(left_handle, right_handle, unsigned_exp, dense kind code) -> handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_ldexp_tensor(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    unsigned_exp: i32,
    code: i64,
) -> i64 {
    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
    let scaled = {
        // SAFETY: live arena; handles name registry tensors.
        let host = unsafe { host(arena) };
        let left = host.get(left_handle);
        let right = host.get(right_handle);
        let len = left.logical_len();
        if left.shape != right.shape || len != right.logical_len() {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let alloc = left.allocator();
        let shape = clone_copy(&left.shape);
        let right_kind = right.kind();
        let cells = from_fn(alloc, len, |offset| {
            let x = f64::from_bits(left.load_cell(offset) as u64);
            let k_raw = right.load_cell(offset);
            let is_unsigned = unsigned_exp != 0
                || matches!(right_kind, DenseKind::U64 | DenseKind::U32 | DenseKind::U8);
            let value = crate::param_float::ldexp(x, k_raw, i8::from(is_unsigned), packed_fmt);
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; source handles stay rooted across collection.
    unsafe { register(arena, scaled, &[left_handle, right_handle]) }
}

/// Elementwise fused multiply-add `a.fma(b, c)` over three equal-shape float tensors on the AOT
/// object route: `(a_handle, b_handle, c_handle, dense kind code) -> handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_fma(
    arena: *const Arena,
    a_handle: i64,
    b_handle: i64,
    c_handle: i64,
    code: i64,
) -> i64 {
    let (target_kind, packed_fmt) = float_target_kind_and_format(code);
    let fused = {
        // SAFETY: live arena; handles name registry tensors.
        let host = unsafe { host(arena) };
        let a_t = host.get(a_handle);
        let b_t = host.get(b_handle);
        let c_t = host.get(c_handle);
        let len = a_t.logical_len();
        if a_t.shape != b_t.shape
            || a_t.shape != c_t.shape
            || len != b_t.logical_len()
            || len != c_t.logical_len()
        {
            exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
        }
        let alloc = a_t.allocator();
        let shape = clone_copy(&a_t.shape);
        let (a_kind, b_kind, c_kind) = (a_t.kind(), b_t.kind(), c_t.kind());
        let cells = from_fn(alloc, len, |offset| {
            let a = cell_f64(a_kind, a_t.load_cell(offset));
            let b = cell_f64(b_kind, b_t.load_cell(offset));
            let c = cell_f64(c_kind, c_t.load_cell(offset));
            let value = crate::param_float::fma(a, b, c, packed_fmt);
            match target_kind {
                DenseKind::F32 => u64::from((value as f32).to_bits()),
                DenseKind::F64 => value.to_bits(),
                _ => exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic),
            }
        });
        Tensor::contiguous(
            alloc,
            shape,
            Cells::from_raw(target_kind, alloc, cells),
            None,
        )
    };
    // SAFETY: live arena; source handles stay rooted across collection.
    unsafe { register(arena, fused, &[a_handle, b_handle, c_handle]) }
}

/// One cell's binary64 value, widening the stored kinds the unary conversion reads.
#[allow(clippy::cast_precision_loss)]
fn cell_f64(kind: DenseKind, raw: i64) -> f64 {
    match kind {
        DenseKind::F32 | DenseKind::F64 => f64::from_bits(raw as u64),
        DenseKind::U64 => (raw as u64) as f64,
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => raw as f64,
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap(trap_text::TENSOR_STORE_ELEMENT_KIND, TrapKind::ProgramLogic)
        }
    }
}

/// Narrow a tensor's integer cells under a new target kind, reporting the first cell that does
/// not fit instead of trapping: `(handle, element kind code) -> handle`. A fitting tensor returns
/// its fresh handle; a cell out of range returns the zero handle and records the message op 104
/// would trap with for [`__faber_clif_v1_tensor_narrow_failure`].
///
/// # Safety
///
/// `handle` names a live registry tensor for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_narrow_checked(
    arena: *const Arena,
    handle: i64,
    code: i64,
) -> i64 {
    if let Some((bits, signed, low, high)) = packed_narrowing_of(code) {
        let (shape, exact, failure) = {
            // SAFETY: live arena; the handle names a registry tensor.
            let host = unsafe { host(arena) };
            let shape = match host.slot(handle) {
                TensorSlot::Dense(source) => clone_copy(&source.shape),
                TensorSlot::Packed(source) => clone_copy(&source.shape),
            };
            let mut exact = Vec::new();
            let mut failure = None;
            match host.slot(handle) {
                TensorSlot::Dense(source) => {
                    for offset in 0..source.logical_len() {
                        match exact_integer_cell(source, source.load_cell(offset)) {
                            Ok(value) if (low..=high).contains(&value) => exact.push(value),
                            Ok(_) => {
                                failure =
                                    Some(trap_text::conversion_out_of_range("numerus", "numerus"));
                                break;
                            }
                            Err(message) => {
                                failure = Some(message);
                                break;
                            }
                        }
                    }
                }
                TensorSlot::Packed(source) => {
                    for offset in 0..source.logical_len() {
                        let Some(value) = source.get(offset) else {
                            failure = Some(ERR_ACCIPE_INVALID_INDEX.to_owned());
                            break;
                        };
                        let value = i128::from(value);
                        if (low..=high).contains(&value) {
                            exact.push(value);
                        } else {
                            failure =
                                Some(trap_text::conversion_out_of_range("numerus", "numerus"));
                            break;
                        }
                    }
                }
            }
            (shape, exact, failure)
        };
        if let Some(message) = failure {
            // SAFETY: live arena; the failure word is read before the next run.
            unsafe { host(arena) }.narrow_failure = Some(message);
            return 0;
        }
        let alloc = unsafe { allocator(arena) };
        let cells: Vec<i64> = exact.into_iter().map(|value| value as i64).collect();
        let Some(packed) = packed_tensor_from_cells(alloc, &shape, bits, signed, &cells) else {
            exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic);
        };
        // SAFETY: live arena; the source handle stays rooted across collection.
        return unsafe { register_packed(arena, packed, &[handle]) };
    }
    let (target_kind, low, high, is_u64) = integer_narrowing_target(code);
    // Packed views must be read in logical order; `host.get` only accepts dense slots.
    if let TensorSlot::Packed(source) = unsafe { host(arena) }.slot(handle) {
        let alloc = unsafe { allocator(arena) };
        let mut cells = RegionVec::with_capacity_in(source.logical_len(), alloc);
        for offset in 0..source.logical_len() {
            let value = source
                .get(offset)
                .unwrap_or_else(|| exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic));
            if !(low..=high).contains(&i128::from(value)) {
                unsafe { host(arena) }.narrow_failure =
                    Some(trap_text::conversion_out_of_range("numerus", "numerus"));
                return 0;
            }
            cells.push(if target_kind == DenseKind::I32 {
                u64::from(value as i32 as u32)
            } else {
                value as u64
            });
        }
        let converted = Tensor::contiguous(
            alloc,
            clone_copy(&source.shape),
            Cells::from_raw(target_kind, alloc, cells),
            None,
        );
        return unsafe { register(arena, converted, &[handle]) };
    }
    let (converted, failure) = {
        // SAFETY: live arena; the handle names a registry tensor.
        let source = unsafe { host(arena) }.get(handle);
        let alloc = source.allocator();
        let len = source.logical_len();
        let shape = clone_copy(&source.shape);
        let mut cells = RegionVec::with_capacity_in(len, alloc);
        let mut failure = None;
        for offset in 0..len {
            match source.narrow_integer_cell(
                source.load_cell(offset),
                target_kind,
                low,
                high,
                is_u64,
            ) {
                Ok(bits) => cells.push(bits),
                Err(message) => {
                    failure = Some(message);
                    break;
                }
            }
        }
        (
            Tensor::contiguous(
                alloc,
                shape,
                Cells::from_raw(target_kind, alloc, cells),
                None,
            ),
            failure,
        )
    };
    if let Some(message) = failure {
        // SAFETY: live arena; the failure word is read before the next run.
        unsafe { host(arena) }.narrow_failure = Some(message);
        return 0;
    }
    // SAFETY: live arena; the source handle stays rooted across collection.
    unsafe { register(arena, converted, &[handle]) }
}

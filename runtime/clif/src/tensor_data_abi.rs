use super::*;

/// Read one axis extent: dense and packed handles both serve their shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_extent(
    arena: *const Arena,
    handle: i64,
    axis: i32,
) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    let shape = unsafe { host(arena) }.slot(handle).shape();
    usize::try_from(axis)
        .ok()
        .and_then(|axis| shape.get(axis).copied())
        .unwrap_or_else(|| exit_trap(trap_text::TENSOR_AXIS_OUT_OF_RANGE, TrapKind::ProgramLogic))
}

/// The element count of a tensor: the product of its extents, rank zero counting one.
/// Dense and packed handles both serve their shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_length(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    let shape = unsafe { host(arena) }.slot(handle).shape();
    tensor_shape_element_count(shape)
        .and_then(|count| i64::try_from(count).ok())
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic))
}

/// Read a tensor's extents as a fresh list of integer cells in axis order.
/// Dense and packed handles both serve their shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shape(
    arena: *const Arena,
    handle: i64,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor, dense or packed.
    let shape = unsafe { host(arena) }.slot(handle).shape();
    let cells: Vec<(i32, i64)> = shape.iter().map(|&extent| (TAG_INT, extent)).collect();
    list_new_from(arena, &cells)
}

/// Average a dense tensor's logical cells in binary64; empty input yields NaN.
#[allow(clippy::cast_precision_loss)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_mean(arena: *const Arena, handle: i64) -> f64 {
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    if tensor.lanes.is_some() {
        exit_trap(
            trap_text::TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH,
            TrapKind::ProgramLogic,
        );
    }
    let len = tensor.logical_len();
    if len == 0 {
        return 0.0_f64 / 0.0_f64;
    }
    let cells = tensor.cells.borrow();
    let contiguous = tensor.is_contiguous();
    let mut sum = 0.0_f64;
    macro_rules! sum_mean {
        ($values:expr, $convert:expr) => {
            if contiguous {
                for &value in $values {
                    sum += $convert(value);
                }
            } else {
                for logical in 0..len {
                    let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    sum += $convert($values[physical]);
                }
            }
        };
    }
    match &*cells {
        Cells::F32(values, _) => sum_mean!(values, f64::from),
        Cells::F64(values, _) => sum_mean!(values, |x: f64| x),
        Cells::I32(values, _) => sum_mean!(values, f64::from),
        Cells::I64(values, _) => sum_mean!(values, |x: i64| x as f64),
        Cells::U8(values, _) => sum_mean!(values, f64::from),
        Cells::U32(values, _) => sum_mean!(values, f64::from),
        Cells::U64(values) => sum_mean!(values, |x: u64| x as f64),
        Cells::Bool(_, _) | Cells::Raw(_, _) => exit_trap(
            trap_text::TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH,
            TrapKind::ProgramLogic,
        ),
    }
    sum / len as f64
}

/// Sum a dense tensor's logical cells using the scalar carrier of its element kind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_sum(
    arena: *const Arena,
    handle: i64,
    kind: i64,
) -> i64 {
    let kind = kind_from_code(kind);
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let len = tensor.logical_len();
    let contiguous = tensor.is_contiguous();
    let cells = tensor.cells.borrow();
    match kind {
        DenseKind::F32 | DenseKind::F64 => {
            let mut total = crate::float_sum::ExactF64Sum::default();
            macro_rules! add_float {
                ($values:expr,$convert:expr) => {
                    if contiguous {
                        for &value in $values {
                            if total.add($convert(value)).is_none() {
                                exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
                            }
                        }
                    } else {
                        for logical in 0..len {
                            let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                                exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                            });
                            if total.add($convert($values[physical])).is_none() {
                                exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
                            }
                        }
                    }
                };
            }
            match &*cells {
                Cells::F32(values, _) => add_float!(values, f64::from),
                Cells::F64(values, _) => add_float!(values, |x: f64| x),
                _ if len == 0 => {}
                _ => exit_trap(
                    trap_text::TENSOR_SUM_ELEMENT_TYPE_MISMATCH,
                    TrapKind::ProgramLogic,
                ),
            }
            let total = total
                .total()
                .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
            i64::from_ne_bytes(total.to_bits().to_ne_bytes())
        }
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
            let mut total: i128 = 0;
            macro_rules! add_int {
                ($values:expr,$convert:expr) => {
                    if contiguous {
                        for &value in $values {
                            total = total.checked_add($convert(value)).unwrap_or_else(|| {
                                exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                            });
                        }
                    } else {
                        for logical in 0..len {
                            let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                                exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                            });
                            total = total
                                .checked_add($convert($values[physical]))
                                .unwrap_or_else(|| {
                                    exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic)
                                });
                        }
                    }
                };
            }
            match &*cells {
                Cells::I32(values, _) => add_int!(values, |x: i32| i128::from(x)),
                Cells::I64(values, _) => add_int!(values, |x: i64| i128::from(x)),
                Cells::U8(values, _) => add_int!(values, |x: u8| i128::from(x)),
                Cells::U32(values, _) => add_int!(values, |x: u32| i128::from(x)),
                Cells::U64(values) => add_int!(values, |x: u64| i128::from(x)),
                _ if len == 0 => {}
                _ => exit_trap(
                    trap_text::TENSOR_SUM_ELEMENT_TYPE_MISMATCH,
                    TrapKind::ProgramLogic,
                ),
            }
            i64::try_from(total)
                .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
        }
        DenseKind::U64 => {
            let total = if contiguous {
                cells
                    .checked_sum_raw()
                    .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
            } else {
                let mut acc = 0_u128;
                for logical in 0..len {
                    let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    acc = acc
                        .checked_add(u128::from(cells.raw(physical)))
                        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
                }
                acc
            };
            let total = u64::try_from(total)
                .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
            i64::from_ne_bytes(total.to_ne_bytes())
        }
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap(
                trap_text::TENSOR_SUM_REQUIRES_NUMERIC_ELEMENTS,
                TrapKind::ProgramLogic,
            )
        }
    }
}

/// Fold max/min in row-major order, using the optional identity only for empty tensors.
///
/// # Safety
///
/// `handle` names a live tensor; `identity` is null or a live optional float cell.
#[allow(
    clippy::cast_precision_loss,
    reason = "integer extrema are widened to binary64 as before"
)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_extremum(
    arena: *const Arena,
    handle: i64,
    maximum: i32,
    identity: *const crate::Present,
) -> *const crate::Present {
    // SAFETY: live arena and tensor handle for the call.
    let tensor = unsafe { host(arena) }.get(handle);
    let len = tensor.logical_len();
    if len == 0 {
        return identity;
    }
    let contiguous = tensor.is_contiguous();
    let cells = tensor.cells.borrow();
    macro_rules! fold_extremum {
        ($values:expr, $convert:expr) => {{
            if contiguous {
                let mut result = $convert($values[0]);
                for &value in &$values[1..] {
                    result = if maximum != 0 {
                        result.max($convert(value))
                    } else {
                        result.min($convert(value))
                    };
                }
                result
            } else {
                let first = tensor
                    .physical_offset(0)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                let mut result = $convert($values[first]);
                for logical in 1..len {
                    let physical = tensor.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    result = if maximum != 0 {
                        result.max($convert($values[physical]))
                    } else {
                        result.min($convert($values[physical]))
                    };
                }
                result
            }
        }};
    }
    let result = match &*cells {
        Cells::F32(values, _) => fold_extremum!(values, f64::from),
        Cells::F64(values, _) => fold_extremum!(values, |x: f64| x),
        Cells::I32(values, _) => fold_extremum!(values, |x: i32| f64::from(x)),
        Cells::I64(values, _) => fold_extremum!(values, |x: i64| x as f64),
        Cells::U8(values, _) => fold_extremum!(values, |x: u8| f64::from(x)),
        Cells::U32(values, _) => fold_extremum!(values, |x: u32| f64::from(x)),
        Cells::U64(values) => fold_extremum!(values, |x: u64| x as f64),
        Cells::Bool(_, _) | Cells::Raw(_, _) => exit_trap(
            trap_text::TENSOR_EXTREMUM_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    };
    crate::__faber_clif_v1_opt_some(arena, TAG_FLOAT, result.to_bits() as i64)
}

/// Copy a tensor's logical cells into a fresh list tagged for its element type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_flatten(
    arena: *const Arena,
    handle: i64,
    tag: i32,
) -> *mut List {
    // SAFETY: live arena; the handle names a registry tensor.
    let tensor = unsafe { host(arena) }.get(handle);
    let len = tensor.logical_len();
    // A lane tensor flattens into one fresh list per element, each a list cell.
    if let Some(lanes) = tensor.lanes.as_ref() {
        let lanes = lanes.borrow();
        let cells: Vec<(i32, i64)> = (0..len)
            .map(|logical| {
                let physical = tensor
                    .physical_offset(logical)
                    .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic));
                (TAG_LIST, list_new_from(arena, &lanes[physical]) as i64)
            })
            .collect();
        return list_new_from(arena, &cells);
    }
    let cells: Vec<(i32, i64)> = (0..len)
        .map(|logical| (tag, tensor.load_cell(logical)))
        .collect();
    list_new_from(arena, &cells)
}

/// Build a tensor from a flat list of cells. The exact form needs the list to
/// fill the shape; the padded form (flag bit 0) fills a shorter list out with
/// the given cell and ends the run on a longer one.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_from_flat(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    kind: i64,
    fill_tag: i32,
    fill_bits: i64,
    flags: i32,
) -> i64 {
    let packed_float_fmt = float_format_from_code(kind);
    let kind = if packed_float_fmt.is_some() {
        DenseKind::F64
    } else {
        kind_from_code(kind)
    };
    // Conversion extents have their own negative-size trap, not a coordinate-read failure.
    // SAFETY: live shape list handle for the call.
    let shape = unsafe { list_ref(shape).items.as_slice() }
        .iter()
        .map(|&(tag, extent)| match (tag, extent) {
            (TAG_INT, extent) if extent >= 0 => extent,
            (TAG_INT, extent) => exit_trap(&size_lift_negative(extent), TrapKind::ProgramLogic),
            _ => exit_trap(
                trap_text::TENSOR_SHAPE_ELEMENT_NOT_NUMERUS,
                TrapKind::ProgramLogic,
            ),
        })
        .collect::<Vec<_>>();
    // SAFETY: live flat list handle for the call.
    let mut cells = unsafe { cells_of(flat) };
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    if flags & 1 != 0 {
        if cells.len() > count {
            exit_trap(trap_text::TENSOR_CONVERSION_COUNT, TrapKind::ProgramLogic);
        }
        cells.resize(count, (fill_tag, fill_bits));
    } else if cells.len() != count {
        // SAFETY: live arena; the failure word is read before the next run.
        unsafe { host(arena) }.flat_failure = Some((count, cells.len()));
        return 0;
    }
    let alloc = unsafe { allocator(arena) };
    let mut stored = Cells::new(kind, alloc, count);
    for cell in cells {
        match Tensor::store_cell(kind, cell) {
            Ok(bits) => {
                let bits = if let Some(packed_fmt) = packed_float_fmt {
                    crate::param_float::round(f64::from_bits(bits), packed_fmt).to_bits()
                } else {
                    bits
                };
                stored.push(bits);
            }
            Err(message) => exit_trap(&message, TrapKind::ProgramLogic),
        }
    }
    let tensor = Tensor::contiguous(alloc, collect(alloc, shape), stored, None);
    // SAFETY: live arena; the flat list's handle, when it is a tensor cell, is kept.
    unsafe { register(arena, tensor, &[]) }
}

/// The message of the latest flat-list count mismatch, as the interpreter words it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_flat_failure(arena: *const Arena) -> i64 {
    // SAFETY: live arena for the call.
    let (expected, actual) = unsafe { host(arena) }.flat_failure.unwrap_or_default();
    let text = trap_text::tensor_conversion_element_count(expected, actual);
    text_new(arena, text.as_bytes()) as i64
}

/// Decode a byte list into a dense tensor. A byte count that is not the
/// shape's element count times the element width returns the zero handle,
/// which generated code routes as the conversion's recoverable failure.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let kind = kind_from_code(kind);
    // SAFETY: live list handles for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let cells = unsafe { cells_of(bytes) };
    let mut image = Vec::with_capacity(cells.len());
    for (_, bits) in cells {
        match u8::try_from(bits) {
            Ok(byte) => image.push(byte),
            Err(_) => exit_trap(trap_text::BYTES_ELEMENT_NOT_A_BYTE, TrapKind::ProgramLogic),
        }
    }
    // SAFETY: live arena for the call.
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| image[index],
            shape,
            kind,
            None,
            flags,
        )
    }
}

/// Decode a checked byte-view window into a dense tensor; the view-source twin
/// of [`__faber_clif_v1_tensor_from_bytes`]. `size` is the view type's static
/// length, so the decode reads the declared window and never an owned list.
///
/// # Safety
///
/// `view` must be live, `size` its static length, and `shape` a live runtime list handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_view_tensor(
    arena: *const Arena,
    view: *const crate::list::ByteView,
    size: i64,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let kind = kind_from_code(kind);
    // SAFETY: live list handle for the call.
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    let Ok(size) = usize::try_from(size) else {
        return 0;
    };
    // The view's declared window must be exactly the tensor image: a longer window must not
    // silently drop its trailing bytes, which is what the Rust path's equality check refuses.
    if count.checked_mul(dense_element_width(kind)) != Some(size) {
        return 0;
    }
    let image = unsafe { &*view }.view();
    if image.len() != size {
        return 0;
    }
    // SAFETY: live arena for the call.
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| {
                image
                    .get(index as i64)
                    .unwrap_or_else(|| crate::exact_trap("invalid byte view index"))
                    as u8
            },
            shape,
            kind,
            None,
            flags,
        )
    }
}

/// Decode the visible image of an immutable byte-list carrier without copying it.
///
/// # Safety
/// `kind` and `handle` identify a live immutable byte-list backing; `shape` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_tensor(
    arena: *const Arena,
    carrier_kind: i64,
    handle: *const u8,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    let carrier = crate::list::ByteListCarrier {
        kind: carrier_kind,
        handle,
    };
    let Some(image) = (unsafe { carrier.view() }) else {
        crate::exact_trap("invalid byte-list carrier");
    };
    let encoded_kind = kind;
    let kind = kind_from_code(kind);
    let shape = unsafe { index_list(shape, ERR_ACCIPE_INVALID_INDEX) };
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    if count.checked_mul(encoded_element_width(Some(encoded_kind), kind)) != Some(image.len()) {
        return 0;
    }
    unsafe {
        tensor_from_image(
            arena,
            image.len(),
            |index| {
                image
                    .get(index as i64)
                    .unwrap_or_else(|| crate::exact_trap("invalid byte-list index"))
                    as u8
            },
            shape,
            kind,
            Some(encoded_kind),
            flags,
        )
    }
}

/// The storage width in bytes of one dense element kind.
pub(super) fn dense_element_width(kind: DenseKind) -> usize {
    match kind {
        DenseKind::F32 | DenseKind::I32 | DenseKind::U32 => 4,
        DenseKind::F64
        | DenseKind::I64
        | DenseKind::U64
        | DenseKind::Text
        | DenseKind::Opt
        | DenseKind::Cf32
        | DenseKind::Cf64 => 8,
        DenseKind::U8 | DenseKind::Bool => 1,
    }
}

/// The encoded width can be narrower than the tensor's dense backing.
pub(crate) fn encoded_element_width(code: Option<i64>, kind: DenseKind) -> usize {
    match code {
        Some(10) => 1,
        Some(8 | 11 | 12 | 15) => 2,
        _ => dense_element_width(kind),
    }
}

/// Decode one byte image into a dense tensor of one shape; the shared core of
/// the byte-list and byte-view entries.
///
/// # Safety
///
/// `arena` is a live arena for the call.
pub(crate) unsafe fn tensor_from_image(
    arena: *const Arena,
    image_len: usize,
    image_at: impl Fn(usize) -> u8,
    shape: Vec<i64>,
    kind: DenseKind,
    encoded_kind: Option<i64>,
    flags: i32,
) -> i64 {
    let Some(count) = tensor_shape_element_count(&shape) else {
        exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic)
    };
    let width = encoded_element_width(encoded_kind, kind);
    if count > image_len / width {
        return 0;
    }
    let big_endian = flags & 1 != 0;
    let mut typed = Cells::new(kind, unsafe { allocator(arena) }, count);
    for index in 0..count {
        let start = index * width;
        let mut word: u64 = 0;
        for byte in 0..width {
            let position = if big_endian { width - 1 - byte } else { byte };
            word |= u64::from(image_at(start + position)) << (8 * byte);
        }
        if kind == DenseKind::Bool && word > 1 {
            exit_trap(
                trap_text::TENSOR_STORE_ELEMENT_RANGE,
                TrapKind::ProgramLogic,
            );
        }
        let word = match encoded_kind {
            Some(8) => crate::numeric::bf16_pattern_to_carrier_bits(word as u16),
            Some(15) => crate::numeric::f16_pattern_to_carrier_bits(word as u16),
            Some(10) => (word as u8 as i8 as i64) as u64,
            Some(11) => (word as u16 as i16 as i64) as u64,
            _ => word,
        };
        typed.push(word);
    }
    // SAFETY: live arena for the call.
    let alloc = unsafe { allocator(arena) };
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, collect(alloc, shape), typed, None),
            &[],
        )
    }
}

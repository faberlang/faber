//! Host tensor elementwise arithmetic (`tensor_arithmetic`) and rank-extending
//! method lift (`tensor_method`) ABI entries for CLIF AOT.

use super::*;

/// Decoded operand for `tensor_arithmetic` and `tensor_method`.
enum OpOperand {
    Tensor {
        handle: i64,
        shape: Vec<i64>,
        kind: DenseKind,
        /// Logical cells as `(present, raw_bits)`. An unresolved edge shift yields `present = false`.
        cells: Vec<(bool, i64)>,
    },
    Scalar {
        tag: i32,
        bits: i64,
    },
}

impl OpOperand {
    fn shape(&self) -> Option<&[i64]> {
        match self {
            Self::Tensor { shape, .. } => Some(shape),
            Self::Scalar { .. } => None,
        }
    }

    fn is_float(&self) -> bool {
        match self {
            Self::Tensor { kind, .. } => kind.is_float(),
            Self::Scalar { tag, .. } => matches!(*tag, TAG_FLOAT | TAG_FLOAT32),
        }
    }

    fn is_unsigned_int(&self) -> bool {
        match self {
            Self::Tensor { kind, .. } => {
                matches!(kind, DenseKind::U8 | DenseKind::U32 | DenseKind::U64)
            }
            Self::Scalar { tag, .. } => *tag == TAG_U64 || crate::values::is_bits_tag(*tag),
        }
    }

    fn cell_as_f64(&self, index: usize) -> f64 {
        match self {
            Self::Tensor { kind, cells, .. } => {
                let (present, raw) = cells[index];
                if !present {
                    exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic);
                }
                match kind {
                    DenseKind::F32 | DenseKind::F64 => f64::from_bits(raw as u64),
                    DenseKind::U64 => (raw as u64) as f64,
                    DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => raw as f64,
                    _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
                }
            }
            Self::Scalar { tag, bits } => match *tag {
                TAG_FLOAT | TAG_FLOAT32 => f64::from_bits(*bits as u64),
                TAG_INT => *bits as f64,
                TAG_U64 => (*bits as u64) as f64,
                _ if crate::values::is_bits_tag(*tag) => (*bits as u64) as f64,
                _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
            },
        }
    }

    fn cell_as_i128(&self, index: usize) -> i128 {
        match self {
            Self::Tensor { kind, cells, .. } => {
                let (present, raw) = cells[index];
                if !present {
                    exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic);
                }
                match kind {
                    DenseKind::U64 => i128::from(raw as u64),
                    DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
                        i128::from(raw)
                    }
                    _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
                }
            }
            Self::Scalar { tag, bits } => match *tag {
                TAG_INT => i128::from(*bits),
                TAG_U64 => i128::from(*bits as u64),
                _ if crate::values::is_bits_tag(*tag) => i128::from(*bits as u64),
                _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
            },
        }
    }

    fn cell_as_bool(&self, index: usize) -> bool {
        match self {
            Self::Tensor { kind, cells, .. } => {
                let (present, raw) = cells[index];
                if !present || *kind != DenseKind::Bool {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic);
                }
                raw != 0
            }
            Self::Scalar { tag, bits } => {
                if *tag != TAG_BOOL {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic);
                }
                *bits != 0
            }
        }
    }

    fn cell_as_complex(&self, index: usize) -> (f64, f64) {
        let ptr = match self {
            Self::Tensor { kind, cells, .. } => {
                let (present, raw) = cells[index];
                if !present || !kind.is_complex() {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic);
                }
                raw as *const u8
            }
            Self::Scalar { tag, bits } => {
                if *tag == crate::TAG_COMPLEX {
                    *bits as *const u8
                } else if matches!(*tag, TAG_FLOAT | TAG_FLOAT32) {
                    return (f64::from_bits(*bits as u64), 0.0);
                } else {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic);
                }
            }
        };
        // SAFETY: live arena ComplexCell pointer.
        let cell = unsafe { crate::complex::complex_ref(ptr) };
        (cell.re, cell.im)
    }

    fn cell_tagged(&self, index: usize) -> Option<(i32, i64)> {
        match self {
            Self::Tensor { kind, cells, .. } => {
                let (present, raw) = cells[index];
                if !present {
                    return None;
                }
                if *kind == DenseKind::Opt {
                    if raw == 0 {
                        return None;
                    }
                    // SAFETY: non-null optional cell points to live Present box.
                    let box_ref = unsafe { &*(raw as *const crate::Present) };
                    return Some((box_ref.tag, box_ref.bits));
                }
                let tag = match kind {
                    DenseKind::F32 | DenseKind::F64 => TAG_FLOAT,
                    DenseKind::Bool => TAG_BOOL,
                    DenseKind::U64 => TAG_U64,
                    DenseKind::Text => crate::TAG_TEXT,
                    DenseKind::Cf32 | DenseKind::Cf64 => crate::TAG_COMPLEX,
                    _ => TAG_INT,
                };
                Some((tag, raw))
            }
            Self::Scalar { tag, bits } => {
                if *tag == crate::TAG_OPT {
                    if *bits == 0 {
                        return None;
                    }
                    // SAFETY: non-null optional cell points to live Present box.
                    let box_ref = unsafe { &*(*bits as *const crate::Present) };
                    return Some((box_ref.tag, box_ref.bits));
                }
                Some((*tag, *bits))
            }
        }
    }
}

/// Snapshot one operand from the host tensor registry before result registration can collect.
unsafe fn snapshot_operand(arena: *const Arena, tag: i32, bits: i64) -> OpOperand {
    if tag != TAG_TENSOR {
        return OpOperand::Scalar { tag, bits };
    }
    // SAFETY: live arena; handle names a registry tensor.
    let host = unsafe { host(arena) };
    match host.slot(bits) {
        TensorSlot::Dense(tensor) => {
            let len = tensor.logical_len();
            let shape = tensor.shape.iter().copied().collect();
            let kind = tensor.kind();
            let cells = (0..len)
                .map(|logical| match tensor.physical_offset(logical) {
                    Some(physical) => (true, tensor.load_physical(physical)),
                    None => (false, 0),
                })
                .collect();
            OpOperand::Tensor {
                handle: bits,
                shape,
                kind,
                cells,
            }
        }
        TensorSlot::Packed(packed) => {
            let len = packed.logical_len();
            let shape = packed.shape.iter().copied().collect();
            let kind = if packed.storage.signed {
                DenseKind::I64
            } else {
                DenseKind::U64
            };
            let cells = (0..len)
                .map(|logical| match packed.get(logical) {
                    Some(v) => (true, v),
                    None => exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic),
                })
                .collect();
            OpOperand::Tensor {
                handle: bits,
                shape,
                kind,
                cells,
            }
        }
    }
}

/// Rank-extend the lower-rank tensor in a pair by repeating its cells across the leading
/// unmatched prefix axes of the higher-rank operand (matching `clif_device_lift::rank_extend_pair`).
fn rank_extend_pair(left: OpOperand, right: OpOperand) -> (OpOperand, OpOperand) {
    let (
        OpOperand::Tensor {
            shape: left_shape, ..
        },
        OpOperand::Tensor {
            shape: right_shape, ..
        },
    ) = (&left, &right)
    else {
        return (left, right);
    };
    if left_shape.len() == right_shape.len() {
        return (left, right);
    }
    let extend = |narrow: OpOperand, wide_shape: &[i64]| -> OpOperand {
        let OpOperand::Tensor {
            handle,
            shape: narrow_shape,
            kind,
            cells,
        } = narrow
        else {
            unreachable!()
        };
        let extra = wide_shape.len() - narrow_shape.len();
        if wide_shape[extra..] != narrow_shape[..] {
            return OpOperand::Tensor {
                handle,
                shape: narrow_shape,
                kind,
                cells,
            };
        }
        let Some(repeats) = tensor_shape_element_count(&wide_shape[..extra]) else {
            exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic);
        };
        let mut expanded = Vec::with_capacity(cells.len().saturating_mul(repeats));
        for _ in 0..repeats {
            expanded.extend_from_slice(&cells);
        }
        OpOperand::Tensor {
            handle,
            shape: wide_shape.to_vec(),
            kind,
            cells: expanded,
        }
    };
    if left_shape.len() < right_shape.len() {
        let wide_shape = right_shape.clone();
        (extend(left, &wide_shape), right)
    } else {
        let wide_shape = left_shape.clone();
        (left, extend(right, &wide_shape))
    }
}

fn tensor_float_extremum(a: f64, b: f64, maximum: bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if maximum {
        if a > b || (a == 0.0 && b == 0.0 && a.is_sign_positive()) {
            a
        } else {
            b
        }
    } else if a < b || (a == 0.0 && b == 0.0 && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

fn store_float_cell(target_kind: DenseKind, packed_fmt: Option<i32>, value: f64) -> u64 {
    let value = match packed_fmt {
        Some(fmt) => crate::param_float::round(value, fmt),
        None => value,
    };
    match target_kind {
        DenseKind::F32 => u64::from((value as f32).to_bits()),
        DenseKind::F64 => value.to_bits(),
        _ => exit_trap(trap_text::TENSOR_LIFT_RESULT_KIND, TrapKind::ProgramLogic),
    }
}

fn store_int_cell(target_kind: DenseKind, exact: i128) -> u64 {
    let overflow = || -> ! { exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic) };
    match target_kind {
        DenseKind::I32 => {
            let v = i32::try_from(exact).unwrap_or_else(|_| overflow());
            u64::from(v as u32)
        }
        DenseKind::I64 => {
            let v = i64::try_from(exact).unwrap_or_else(|_| overflow());
            v as u64
        }
        DenseKind::U8 => u64::from(u8::try_from(exact).unwrap_or_else(|_| overflow())),
        DenseKind::U32 => u64::from(u32::try_from(exact).unwrap_or_else(|_| overflow())),
        DenseKind::U64 => u64::try_from(exact).unwrap_or_else(|_| overflow()),
        _ => exit_trap(trap_text::TENSOR_LIFT_RESULT_KIND, TrapKind::ProgramLogic),
    }
}

fn compare_operands_at(
    arena: *const Arena,
    op: i64,
    left: &OpOperand,
    right: &OpOperand,
    index: usize,
) -> bool {
    let float_domain = left.is_float() || right.is_float();
    if float_domain {
        let a = left.cell_as_f64(index);
        let b = right.cell_as_f64(index);
        return match op {
            11 => a == b,
            12 => a != b,
            13 => a < b,
            14 => a > b,
            15 => a <= b,
            16 => a >= b,
            _ => unreachable!(),
        };
    }
    if matches!(op, 11 | 12) {
        let eq = match (left.cell_tagged(index), right.cell_tagged(index)) {
            (None, None) => true,
            (None, Some(_)) | (Some(_), None) => false,
            (Some((ta, va)), Some((tb, vb))) => match (ta, tb) {
                (t1, t2) if t1 == crate::TAG_TEXT && t2 == crate::TAG_TEXT => unsafe {
                    crate::text::__faber_clif_v1_text_eq(arena, va as *const u8, vb as *const u8)
                        != 0
                },
                (t1, t2) if t1 == crate::TAG_COMPLEX && t2 == crate::TAG_COMPLEX => unsafe {
                    crate::complex::complex_eq(va as *const u8, vb as *const u8)
                },
                (TAG_BOOL, TAG_BOOL) => (va != 0) == (vb != 0),
                _ => {
                    let a = left.cell_as_i128(index);
                    let b = right.cell_as_i128(index);
                    a == b
                }
            },
        };
        return if op == 11 { eq } else { !eq };
    }
    let a = left.cell_as_i128(index);
    let b = right.cell_as_i128(index);
    match op {
        13 => a < b,
        14 => a > b,
        15 => a <= b,
        16 => a >= b,
        _ => unreachable!(),
    }
}

fn complex_lift_exec(
    arena: *const Arena,
    op: i64,
    left: &OpOperand,
    right: &OpOperand,
    shape: Vec<i64>,
    count: usize,
    target_kind: DenseKind,
    roots: &[i64],
) -> i64 {
    let packed_fmt = if target_kind == DenseKind::Cf32 {
        (1 << 16) | (8 << 8) | 23
    } else {
        (1 << 16) | (11 << 8) | 52
    };
    let alloc = unsafe { allocator(arena) };
    let mut out = Cells::new(target_kind, alloc, count);
    for index in 0..count {
        let (ar, ai) = left.cell_as_complex(index);
        let (br, bi) = if op == 5 {
            (0.0, 0.0)
        } else {
            right.cell_as_complex(index)
        };
        let (rr, ri) = match op {
            0 => (ar + br, ai + bi),
            1 => (ar - br, ai - bi),
            2 => (ar * br - ai * bi, ar * bi + ai * br),
            3 | 6 => {
                let denom = br * br + bi * bi;
                ((ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom)
            }
            5 => (-ar, -ai),
            _ => exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic),
        };
        let ptr = crate::complex::alloc_complex(arena, rr, ri, packed_fmt);
        out.push(ptr as usize as u64);
    }
    // SAFETY: live arena; operand handles stay rooted across collection.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, collect(alloc, shape), out, None),
            roots,
        )
    }
}

/// Elementwise tensor arithmetic, comparisons, logic, and coalescing (`op` in `3..=20`):
/// `(op, left_tag, left_bits, right_tag, right_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live; any `TAG_TENSOR` cell names a live registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_arithmetic(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    let packed_float_fmt = float_format_from_code(kind);
    let target_kind = if kind == -1 {
        // `TENSOR_KIND_WIDE_I128` intermediate: keep exact i64 carrier for host AOT.
        DenseKind::I64
    } else if packed_float_fmt.is_some() {
        DenseKind::F64
    } else {
        kind_from_code(kind)
    };
    if !matches!(op, 0..=20) {
        exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic);
    }
    if matches!(op, 9 | 10) && !target_kind.is_float() {
        exit_trap(
            "tensor math requires a floating element type",
            TrapKind::ProgramLogic,
        );
    }
    // SAFETY: live arena; operand cells name live tensors.
    let left = unsafe { snapshot_operand(arena, left_tag, left_bits) };
    let right = if matches!(op, 5 | 9 | 10 | 17) {
        OpOperand::Scalar {
            tag: TAG_INT,
            bits: 0,
        }
    } else {
        unsafe { snapshot_operand(arena, right_tag, right_bits) }
    };
    let (shape, count, roots) = match (&left, &right) {
        (
            OpOperand::Tensor {
                handle: lh,
                shape: ls,
                cells: lc,
                ..
            },
            OpOperand::Tensor {
                handle: rh,
                shape: rs,
                cells: rc,
                ..
            },
        ) => {
            if ls != rs {
                exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
            }
            if lc.len() != rc.len() {
                exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
            }
            (ls.clone(), lc.len(), vec![*lh, *rh])
        }
        (
            OpOperand::Tensor {
                handle: lh,
                shape: ls,
                cells: lc,
                ..
            },
            OpOperand::Scalar { .. },
        ) => (ls.clone(), lc.len(), vec![*lh]),
        (
            OpOperand::Scalar { .. },
            OpOperand::Tensor {
                handle: rh,
                shape: rs,
                cells: rc,
                ..
            },
        ) => (rs.clone(), rc.len(), vec![*rh]),
        (OpOperand::Scalar { .. }, OpOperand::Scalar { .. }) => {
            exit_trap(trap_text::TENSOR_LIFT_OPERANDS, TrapKind::ProgramLogic)
        }
    };
    if target_kind.is_complex() {
        return complex_lift_exec(arena, op, &left, &right, shape, count, target_kind, &roots);
    }
    let alloc = unsafe { allocator(arena) };
    if matches!(op, 11..=20) {
        let mut out = Cells::new(target_kind, alloc, count);
        for index in 0..count {
            let raw = match op {
                11..=16 => u64::from(compare_operands_at(arena, op, &left, &right, index)),
                17 => u64::from(!left.cell_as_bool(index)),
                18 => u64::from(left.cell_as_bool(index) && right.cell_as_bool(index)),
                19 => u64::from(left.cell_as_bool(index) || right.cell_as_bool(index)),
                20 => {
                    let chosen = left
                        .cell_tagged(index)
                        .or_else(|| right.cell_tagged(index))
                        .unwrap_or((crate::TAG_OPT, 0));
                    let cell_bits = if let Some(fmt) = packed_float_fmt
                        && matches!(chosen.0, TAG_FLOAT | TAG_FLOAT32)
                    {
                        crate::param_float::round(f64::from_bits(chosen.1 as u64), fmt).to_bits()
                            as i64
                    } else {
                        chosen.1
                    };
                    Tensor::store_cell(target_kind, (chosen.0, cell_bits))
                        .unwrap_or_else(|message| exit_trap(&message, TrapKind::ProgramLogic))
                }
                _ => unreachable!(),
            };
            out.push(raw);
        }
        // SAFETY: live arena; operand handles stay rooted across collection.
        return unsafe {
            register(
                arena,
                Tensor::contiguous(alloc, collect(alloc, shape), out, None),
                &roots,
            )
        };
    }

    let float_domain =
        matches!(op, 9 | 10) || target_kind.is_float() || left.is_float() || right.is_float();
    let mut out = Cells::new(target_kind, alloc, count);
    if float_domain || op == 6 {
        let round_f32_operands = target_kind == DenseKind::F32;
        for index in 0..count {
            let mut a = left.cell_as_f64(index);
            let mut b = right.cell_as_f64(index);
            if round_f32_operands {
                a = f64::from(a as f32);
                b = f64::from(b as f32);
            }
            let result = match op {
                0 => a + b,
                1 => a - b,
                2 => a * b,
                3 | 6 => {
                    if !float_domain && b == 0.0 {
                        exit_trap("integer division failed", TrapKind::ProgramLogic);
                    }
                    a / b
                }
                4 => {
                    let remainder = a % b;
                    if remainder == 0.0 {
                        0.0_f64.copysign(b)
                    } else if (remainder < 0.0) != (b < 0.0) {
                        remainder + b
                    } else {
                        remainder
                    }
                }
                5 => -a,
                7 => tensor_float_extremum(a, b, true),
                8 => tensor_float_extremum(a, b, false),
                9 => a.sqrt(),
                10 => a.cbrt(),
                _ => exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic),
            };
            out.push(store_float_cell(target_kind, packed_float_fmt, result));
        }
    } else {
        let overflow = || exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
        let _ = left.is_unsigned_int();
        for index in 0..count {
            let a = left.cell_as_i128(index);
            let b = right.cell_as_i128(index);
            if matches!(op, 3 | 4) && b == 0 {
                exit_trap("integer division failed", TrapKind::ProgramLogic);
            }
            let exact = match op {
                0 => a.checked_add(b).unwrap_or_else(&overflow),
                1 => a.checked_sub(b).unwrap_or_else(&overflow),
                2 => a.checked_mul(b).unwrap_or_else(&overflow),
                3 | 4 => {
                    let quotient = a.checked_div(b).unwrap_or_else(&overflow);
                    let remainder = a.checked_rem(b).unwrap_or_else(&overflow);
                    let adjust = remainder != 0 && ((remainder < 0) != (b < 0));
                    if op == 3 {
                        quotient - i128::from(adjust)
                    } else if adjust {
                        remainder + b
                    } else {
                        remainder
                    }
                }
                5 => a.checked_neg().unwrap_or_else(&overflow),
                7 => a.max(b),
                8 => a.min(b),
                _ => exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic),
            };
            out.push(store_int_cell(target_kind, exact));
        }
    }
    // SAFETY: live arena; operand handles stay rooted across collection.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, collect(alloc, shape), out, None),
            &roots,
        )
    }
}

/// Rank-extending elementwise tensor method (`addita`, `subducta`, `multiplicata`, `divisa`,
/// `negata`): `(op, left_tag, left_bits, right_tag, right_bits, kind) -> handle`.
///
/// # Safety
///
/// `arena` is live; any `TAG_TENSOR` cell names a live registered tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_method(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    let packed_float_fmt = float_format_from_code(kind);
    let target_kind = if packed_float_fmt.is_some() {
        DenseKind::F64
    } else {
        kind_from_code(kind)
    };
    if !target_kind.is_float() && !target_kind.is_complex() {
        // Non-float methods delegate to `tensor_lift` (0..=2) or `tensor_arithmetic` (3..).
        // SAFETY: identical ABI and live arena.
        return unsafe {
            if op <= 2 {
                __faber_clif_v1_tensor_lift(
                    arena, op, left_tag, left_bits, right_tag, right_bits, kind,
                )
            } else {
                __faber_clif_v1_tensor_arithmetic(
                    arena, op, left_tag, left_bits, right_tag, right_bits, kind,
                )
            }
        };
    }
    // SAFETY: live arena; operand cells name live tensors.
    let left = unsafe { snapshot_operand(arena, left_tag, left_bits) };
    let right = if op == 5 {
        OpOperand::Scalar {
            tag: TAG_FLOAT,
            bits: 0.0_f64.to_bits() as i64,
        }
    } else {
        unsafe { snapshot_operand(arena, right_tag, right_bits) }
    };
    let mut roots = Vec::new();
    if left_tag == TAG_TENSOR {
        roots.push(left_bits);
    }
    if op != 5 && right_tag == TAG_TENSOR {
        roots.push(right_bits);
    }
    let (left, right) = rank_extend_pair(left, right);
    let shape = match (left.shape(), right.shape()) {
        (Some(ls), Some(rs)) => {
            if ls != rs {
                exit_trap("tensor method shape mismatch", TrapKind::ProgramLogic);
            }
            ls.to_vec()
        }
        (Some(s), None) | (None, Some(s)) => s.to_vec(),
        (None, None) => exit_trap(
            "tensor method has no tensor operand",
            TrapKind::ProgramLogic,
        ),
    };
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| exit_trap("tensor method shape is invalid", TrapKind::ProgramLogic));
    if target_kind.is_complex() {
        return complex_lift_exec(arena, op, &left, &right, shape, count, target_kind, &roots);
    }
    // Mirror `clif_device_lift::tensor_method`: plain elementwise arithmetic (`+`, `-`, `*`,
    // unary `-`) keeps the binary64 carrier on `f32` so chains round once at typed boundaries;
    // division (`op == 3`) stores at its declared width.
    let storage_kind = if target_kind == DenseKind::F32 && packed_float_fmt.is_none() && op != 3 {
        DenseKind::F64
    } else {
        target_kind
    };
    let alloc = unsafe { allocator(arena) };
    let mut out = Cells::new(storage_kind, alloc, count);
    for index in 0..count {
        let a = left.cell_as_f64(index);
        let b = right.cell_as_f64(index);
        let value = match op {
            0 => a + b,
            1 => a - b,
            2 => a * b,
            3 => a / b,
            5 => -a,
            _ => exit_trap("tensor method operator", TrapKind::ProgramLogic),
        };
        out.push(store_float_cell(storage_kind, packed_float_fmt, value));
    }
    // SAFETY: live arena; operand handles stay rooted across collection.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, collect(alloc, shape), out, None),
            &roots,
        )
    }
}

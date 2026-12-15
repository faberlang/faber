//! Bridge operand lifting for the CLIF-JIT host: wire cells into scalar lanes and tensors.

use super::*;

/// Complex element kind code's component format, or `None` for every other kind code.
pub(super) fn complex_kind_format(code: i64) -> Option<radix_types::FloatFormat> {
    if code == device::TENSOR_KIND_CF32 {
        Some(radix_types::FloatFormat::F32)
    } else if code == device::TENSOR_KIND_CF64 {
        Some(radix_types::FloatFormat::F64)
    } else {
        None
    }
}

/// One runner value as a complex pair; a real numeric cell broadcasts as its real part.
fn value_as_complex(arena: &Arena, value: &Value) -> (f64, f64) {
    match value {
        Value::Complex(re, im) => (*re, *im),
        Value::Float(float) => (*float, 0.0),
        Value::Int(bits) => (*bits as f64, 0.0),
        Value::UInt(bits) => (*bits as f64, 0.0),
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// One operand's complex series, broadcast when the operand is a scalar cell.
fn lift_complexes(arena: &Arena, operand: &LiftOperand, count: usize) -> Vec<(f64, f64)> {
    match operand {
        LiftOperand::Scalar(value) => vec![value_as_complex(arena, value); count],
        LiftOperand::Tensor { values, .. } => values
            .iter()
            .map(|value| value_as_complex(arena, value))
            .collect(),
    }
}

/// Apply one elementwise complex operator (`0=add..3=div`, `5=neg`) over the two series.
fn complex_lift_values(
    left: &[(f64, f64)],
    right: &[(f64, f64)],
    op: i64,
    format: radix_types::FloatFormat,
) -> Vec<Value> {
    left.iter()
        .zip(right)
        .map(|(left, right)| {
            let value = match op {
                0 => radix_types::complex_math::add(*left, *right, format),
                1 => radix_types::complex_math::sub(*left, *right, format),
                2 => radix_types::complex_math::mul(*left, *right, format),
                3 => radix_types::complex_math::div(*left, *right, format),
                _ => radix_types::complex_math::neg(*left, format),
            };
            Value::Complex(value.0, value.1)
        })
        .collect()
}

/// `(handle, op, ...)` -> handle for elementwise complex arithmetic, the boxed path's
/// counterpart: shapes must agree (or one side broadcasts a scalar), and every finished cell
/// is the runner's complex value under the declared `.cf32`/`.cf64` kind.
unsafe fn complex_tensor_lift(
    arena: &Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    format: radix_types::FloatFormat,
) -> i64 {
    if !matches!(op, 0..=3 | 5) {
        trap(arena, "device bridge tensor lift operator");
    }
    let _roots = operand_roots(
        arena,
        &tagged_roots(&[(left_tag, left_bits), (right_tag, right_bits)]),
    );
    let left = lift_operand(arena, left_tag, left_bits);
    let right = if op == 5 {
        LiftOperand::Scalar(Value::Complex(0.0, 0.0))
    } else {
        lift_operand(arena, right_tag, right_bits)
    };
    with_bridge(arena, move |state| {
        let (left, right) = rank_extend_pair(arena, left, right);
        let shape = match (&left, &right) {
            (LiftOperand::Tensor { shape: left, .. }, LiftOperand::Tensor { shape: right, .. }) => {
                if left != right {
                    trap(arena, "tensor method shape mismatch");
                }
                left.clone()
            }
            (LiftOperand::Tensor { shape, .. }, _) | (_, LiftOperand::Tensor { shape, .. }) => {
                shape.clone()
            }
            _ => trap(arena, "tensor method has no tensor operand"),
        };
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, "tensor method shape is invalid"));
        let left = lift_complexes(arena, &left, count);
        let right = lift_complexes(arena, &right, count);
        let data = complex_lift_values(&left, &right, op, format);
        let tensor = match tensor_value_kind(data, None, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor,
            Ok(_) => trap(arena, "tensor lift result carrier"),
            Err(error) => trap(arena, &error.message),
        };
        collect_if_due(arena, state, &[left_bits, right_bits]);
        tensor_handle(state, &tensor)
    })
}

/// One bridge lift operand: a broadcast scalar cell, or a tensor's owned logical data.
pub(super) enum LiftOperand {
    Scalar(Value),
    Tensor { shape: Vec<i64>, values: Vec<Value> },
}

// Keep all tensor arguments alive while an edge callback can reenter and collect.
pub(super) struct OperandRoots<'a> {
    arena: &'a Arena,
    base: *mut i64,
}

impl Drop for OperandRoots<'_> {
    fn drop(&mut self) {
        with_bridge(self.arena, |state| state.roots.leave(self.base));
    }
}

pub(super) fn operand_roots<'a>(arena: &'a Arena, roots: &[i64]) -> OperandRoots<'a> {
    with_bridge(arena, |state| {
        let base = state
            .roots
            .enter(roots.len())
            .unwrap_or_else(|| trap(arena, "device bridge frame stack"));
        // SAFETY: the new frame has one writable word per root.
        unsafe { std::ptr::copy_nonoverlapping(roots.as_ptr(), base, roots.len()) };
        OperandRoots { arena, base }
    })
}

fn tagged_roots(operands: &[(i32, i64)]) -> Vec<i64> {
    operands
        .iter()
        .filter_map(|&(tag, bits)| (tag == abi::TAG_TENSOR as i32).then_some(bits))
        .collect()
}

/// Read one lift operand cell: a tensor tag resolves through the registry, any
/// other cell is the scalar the generated code marshalled.
fn lift_operand(arena: &Arena, tag: i32, bits: i64) -> LiftOperand {
    if tag == abi::TAG_TENSOR as i32 {
        let tensor = with_bridge(arena, |state| {
            lookup_tensor(arena, state, bits).borrow().clone()
        });
        let values =
            super::views::view_logical_values(arena, &tensor, "tensor lift layout is invalid");
        return LiftOperand::Tensor {
            shape: tensor.shape.clone(),
            values,
        };
    }
    LiftOperand::Scalar(with_bridge(arena, |state| {
        cell_value(arena, state, tag, bits)
    }))
}

/// Broadcast a tensor pair whose shapes differ by one leading axis (`[B, D]` with `[D]`).
///
/// The lower-rank operand repeats along the new axis, so the pair then has one shape. Equal shapes
/// and scalar operands pass through; any other unequal pair is the shape mismatch the caller traps.
fn rank_extend_pair(
    arena: &Arena,
    left: LiftOperand,
    right: LiftOperand,
) -> (LiftOperand, LiftOperand) {
    let (
        LiftOperand::Tensor {
            shape: left_shape,
            values: left_values,
        },
        LiftOperand::Tensor {
            shape: right_shape,
            values: right_values,
        },
    ) = (&left, &right)
    else {
        return (left, right);
    };
    if left_shape == right_shape {
        return (left, right);
    }
    let left_higher = left_shape.len() >= right_shape.len();
    let (higher_shape, lower_shape, lower_values) = if left_higher {
        (left_shape, right_shape, right_values)
    } else {
        (right_shape, left_shape, left_values)
    };
    if higher_shape.len() != lower_shape.len() + 1 || lower_shape[..] != higher_shape[1..] {
        trap(arena, "tensor method shape mismatch");
    }
    let count = if left_higher {
        left_values.len()
    } else {
        right_values.len()
    };
    if lower_values.is_empty() && count != 0 {
        trap(arena, "tensor method shape mismatch");
    }
    let expanded = LiftOperand::Tensor {
        shape: higher_shape.clone(),
        values: (0..count)
            .map(|index| lower_values[index % lower_values.len()].clone())
            .collect(),
    };
    if left_higher {
        (left, expanded)
    } else {
        (expanded, right)
    }
}

/// One operand's float series; an integer scalar or cell converts by value.
fn lift_floats(arena: &Arena, operand: &LiftOperand, count: usize) -> Vec<f64> {
    match operand {
        LiftOperand::Scalar(value) => vec![value_as_float(arena, value); count],
        LiftOperand::Tensor { values, .. } => values
            .iter()
            .map(|value| value_as_float(arena, value))
            .collect(),
    }
}

/// One runner numeric value as its float form.
#[allow(clippy::cast_precision_loss)]
pub(super) fn value_as_float(arena: &Arena, value: &Value) -> f64 {
    match value {
        Value::Float(float) => *float,
        Value::Int(bits) => *bits as f64,
        Value::UInt(bits) => *bits as f64,
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// One runner value as its boolean form; mask logic traps on any other cell.
fn value_as_bool(arena: &Arena, value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        _ => trap(arena, "tensor logic element type mismatch"),
    }
}

/// One operand's exact integer series.
fn lift_ints(arena: &Arena, operand: &LiftOperand, count: usize) -> Vec<i128> {
    match operand {
        LiftOperand::Scalar(value) => vec![value_as_int(arena, value); count],
        LiftOperand::Tensor { values, .. } => values
            .iter()
            .map(|value| value_as_int(arena, value))
            .collect(),
    }
}

/// One runner numeric value as its exact integer form.
fn value_as_int(arena: &Arena, value: &Value) -> i128 {
    match value {
        Value::Int(bits) => i128::from(*bits),
        Value::UInt(bits) => i128::from(*bits),
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// Round a binary significand right to nearest, with ties to even.
fn round_shift_right_even(value: u64, shift: u32) -> u64 {
    let retained = value >> shift;
    let remainder_mask = (1_u64 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u64 << (shift - 1);
    retained + u64::from(remainder > halfway || (remainder == halfway && retained & 1 != 0))
}

/// Convert a binary64 value to binary32 using its bit layout rather than a narrowing cast.
fn f64_to_f32_bits(value: f64) -> u32 {
    let bits = value.to_bits();
    let sign = if bits >> 63 == 0 { 0 } else { 0x8000_0000 };
    let exponent_bits = (bits >> 52) & 0x7ff;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if exponent_bits == 0x7ff {
        let payload = u32::try_from(fraction >> 29).unwrap_or_default();
        return sign
            | if fraction == 0 {
                0x7f80_0000
            } else {
                0x7fc0_0000 | payload
            };
    }
    if exponent_bits == 0 {
        return sign;
    }

    let mut exponent = i64::from(u32::try_from(exponent_bits).unwrap_or_default()) - 1023;
    let significand = (1_u64 << 52) | fraction;
    if exponent >= -126 {
        let mut rounded = round_shift_right_even(significand, 29);
        if rounded == 1_u64 << 24 {
            rounded >>= 1;
            exponent += 1;
        }
        if exponent > 127 {
            return sign | 0x7f80_0000;
        }
        let encoded_exponent = u32::try_from(exponent + 127).unwrap_or_default() << 23;
        let encoded_fraction = u32::try_from(rounded - (1_u64 << 23)).unwrap_or_default();
        sign | encoded_exponent | encoded_fraction
    } else if exponent < -150 {
        sign
    } else {
        let shift = u32::try_from(-(exponent + 97)).unwrap_or_default();
        let rounded = round_shift_right_even(significand, shift);
        sign | u32::try_from(rounded).unwrap_or_default()
    }
}

/// Narrow a binary64 carrier to its nearest-even binary32 value without `as`.
pub(super) fn narrow_f64(value: f64) -> f32 {
    f32::from_bits(f64_to_f32_bits(value))
}

/// Round a lift operand to its binary32 element width and widen it back to the
/// binary64 carrier, so a wider scalar cannot carry precision into the operation.
fn narrow_operand(value: f64) -> f64 {
    f64::from(narrow_f64(value))
}

/// Build one result cell value under the result kind, applying the store width.
#[allow(clippy::cast_precision_loss)]
pub(super) fn lift_result_value(
    arena: &Arena,
    kind: i64,
    float: Option<f64>,
    int: Option<i128>,
) -> Value {
    let overflow =
        move || -> ! { trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW) };
    let exact = || int.unwrap_or_else(|| overflow());
    match kind {
        device::DENSE_KIND_F32 | device::DENSE_KIND_F64 => {
            let value = float.or_else(|| int.map(|wide| wide as f64));
            let value = value.unwrap_or_else(|| trap(arena, "tensor lift element type mismatch"));
            let value = if kind == device::DENSE_KIND_F32 {
                f64::from(narrow_f64(value))
            } else {
                value
            };
            Value::Float(value)
        }
        device::TENSOR_KIND_I8
        | device::TENSOR_KIND_I16
        | device::TENSOR_KIND_U16
        | device::DENSE_KIND_U8
        | device::DENSE_KIND_U32
        | device::DENSE_KIND_U64
        | device::DENSE_KIND_I32
        | device::DENSE_KIND_I64 => {
            let (low, high, name) = match kind {
                device::TENSOR_KIND_I8 => (i128::from(i8::MIN), i128::from(i8::MAX), "i8"),
                device::TENSOR_KIND_I16 => (i128::from(i16::MIN), i128::from(i16::MAX), "i16"),
                device::TENSOR_KIND_U16 => (0, i128::from(u16::MAX), "u16"),
                device::DENSE_KIND_U8 => (0, i128::from(u8::MAX), "u8"),
                device::DENSE_KIND_U32 => (0, i128::from(u32::MAX), "u32"),
                device::DENSE_KIND_U64 => (0, i128::from(u64::MAX), "u64"),
                device::DENSE_KIND_I32 => (i128::from(i32::MIN), i128::from(i32::MAX), "i32"),
                device::DENSE_KIND_I64 => (i128::from(i64::MIN), i128::from(i64::MAX), "i64"),
                _ => trap(arena, "tensor lift element type mismatch"),
            };
            let value = exact();
            // WHY: the declared width applies at this finished-cell store and only here, so
            // a value outside the slot reports the store identity naming the slot's type
            // (unary minus over u8 lanes traps as `-200 does not fit in `u8``), while the
            // exact envelope itself was already checked by the widening arithmetic.
            if !(low..=high).contains(&value) {
                trap(
                    arena,
                    &format!("{value} does not fit in `{name}` (tensor element)"),
                );
            }
            if kind == device::DENSE_KIND_U64 {
                Value::UInt(u64::try_from(value).unwrap_or_else(|_| overflow()))
            } else {
                Value::Int(i64::try_from(value).unwrap_or_else(|_| overflow()))
            }
        }
        _ => trap(arena, "tensor lift element type mismatch"),
    }
}

/// Apply a unary math or activation operation and preserve the tensor's declared backing kind.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; `handle` names a registered tensor.
#[allow(clippy::cast_precision_loss)]
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_map(
    arena: *const Arena,
    handle: i64,
    op: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if op == 104 || (110..=120).contains(&op) {
        return tensor_convert_integer_op(arena, handle, op, kind);
    }
    let output_kind = tensor_kind_from_code(arena, kind);
    let source = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        lookup_tensor(arena, state, handle).borrow().clone()
    });
    let shape = source.shape.clone();
    let values =
        super::views::view_logical_values(arena, &source, "tensor unary layout is invalid");
    with_bridge(arena, move |state| {
        let mapped = values
            .into_iter()
            .map(|value| {
                let result = match (op, value) {
                    (0, Value::Float(value)) => Value::Float(value.abs()),
                    (0, Value::Int(value)) if output_kind == Some(DenseKind::U64) => {
                        Value::UInt(value.unsigned_abs())
                    }
                    (0, Value::Int(value)) => Value::Int(
                        value
                            .checked_abs()
                            .unwrap_or_else(|| trap(arena, "integer overflow")),
                    ),
                    (0, Value::UInt(value)) => Value::UInt(value),
                    (100, Value::Float(value)) => Value::Float(value.max(0.0)),
                    (100, Value::Int(value)) => Value::Int(value.max(0)),
                    (101, Value::Float(value)) => {
                        let alpha = (2.0 / std::f64::consts::PI).sqrt();
                        let beta = 0.044_715;
                        Value::Float(
                            0.5 * value
                                * (1.0 + (alpha * (value + beta * (value * value * value))).tanh()),
                        )
                    }
                    (107, Value::Float(value)) => Value::Float(value.tanh()),
                    (103, Value::Float(value)) => {
                        let result = value.exp();
                        if !result.is_finite() {
                            trap(arena, "tensor exp overflow");
                        }
                        Value::Float(result)
                    }
                    (105, Value::Float(value)) => {
                        if !(value > 0.0) {
                            trap(arena, "tensor log requires positive input");
                        }
                        let result = value.ln();
                        if !result.is_finite() {
                            trap(arena, "tensor log produced non-finite result");
                        }
                        Value::Float(result)
                    }
                    (106, Value::Float(value)) if value >= 0.0 => Value::Float(value.sqrt()),
                    (106, Value::Float(_)) => trap(arena, "tensor sqrt of negative float"),
                    (102, Value::Float(value)) => Value::Float(value),
                    (102, Value::Int(value)) => Value::Float(value as f64),
                    (102, Value::UInt(value)) => Value::Float(value as f64),
                    (op @ 1..=26, Value::Float(value)) => {
                        let result = match op {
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
                            _ => value.trunc(),
                        };
                        Value::Float(result)
                    }
                    _ => trap(arena, "tensor unary element type mismatch"),
                };
                match (output_kind, result) {
                    (Some(DenseKind::F32), Value::Float(value))
                        if !matches!(op, 101 | 103 | 105 | 106 | 107) =>
                    {
                        Value::Float(f64::from(narrow_f64(value)))
                    }
                    (Some(DenseKind::U32), Value::Int(value)) if value >= 0 => {
                        Value::UInt(u64::from(
                            u32::try_from(value)
                                .unwrap_or_else(|_| trap(arena, "integer overflow")),
                        ))
                    }
                    (Some(DenseKind::U64), Value::Int(value)) if value >= 0 => Value::UInt(
                        u64::try_from(value).unwrap_or_else(|_| trap(arena, "integer overflow")),
                    ),
                    (_, result) => result,
                }
            })
            .collect::<Vec<_>>();
        match tensor_value_kind(mapped, output_kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor unary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Elementwise binary tensor math over two equal-shape tensor handles:
/// `(left handle, right handle, op, kind) -> handle`. Op 0 is atan2 (`left`
/// carries `y`, `right` carries `x`) and op 1 is hypot. Each element pair
/// computes in binary64, a binary32 result kind narrows per element as the
/// unary bridge does, and a shape mismatch or a non-float cell traps.
pub(super) unsafe extern "C" fn tensor_map2(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    op: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let output_kind = tensor_kind_from_code(arena, kind);
    let (left, right) = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[left_handle, right_handle]);
        (
            lookup_tensor(arena, state, left_handle).borrow().clone(),
            lookup_tensor(arena, state, right_handle).borrow().clone(),
        )
    });
    let shape = left.shape.clone();
    let ys = super::views::view_logical_values(arena, &left, "tensor binary layout is invalid");
    if right.shape != shape {
        trap(arena, "tensor binary operand shapes differ");
    }
    let xs = super::views::view_logical_values(arena, &right, "tensor binary layout is invalid");
    with_bridge(arena, move |state| {
        let mapped = ys
            .into_iter()
            .zip(xs)
            .map(|(y, x)| {
                let (Value::Float(y), Value::Float(x)) = (y, x) else {
                    trap(arena, "tensor binary element type mismatch");
                };
                let result = match op {
                    0 => y.atan2(x),
                    1 => y.hypot(x),
                    _ => trap(arena, "tensor binary operator"),
                };
                match output_kind {
                    Some(DenseKind::F32) => Value::Float(f64::from(narrow_f64(result))),
                    _ => Value::Float(result),
                }
            })
            .collect::<Vec<_>>();
        match tensor_value_kind(mapped, output_kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor binary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Resolve the [`radix_types::FloatFormat`] for a float tensor bridge kind code.
fn float_format_from_bridge_kind(kind: i64) -> Option<radix_types::FloatFormat> {
    if let Some((s, e, m)) = device::packed_float_kind_of(kind) {
        return radix_types::FloatFormat::new(s != 0, e, m);
    }
    match kind {
        device::DENSE_KIND_F64 => Some(radix_types::FloatFormat::F64),
        device::DENSE_KIND_F32 => Some(radix_types::FloatFormat::F32),
        device::TENSOR_KIND_F16 => Some(radix_types::FloatFormat::F16),
        device::TENSOR_KIND_BF16 => Some(radix_types::FloatFormat::BF16),
        _ => None,
    }
}

/// Build a result float tensor for `tensor_ldexp_*`, honoring packed parameterized-float formats.
fn build_ldexp_tensor(
    arena: &Arena,
    state: &mut BridgeState,
    kind: i64,
    shape: Vec<i64>,
    mapped: Vec<Value>,
) -> i64 {
    if let Some((s, e, m)) = device::packed_float_kind_of(kind)
        && let Some(format) = radix_types::FloatFormat::new(s != 0, e, m)
    {
        let dims = shape
            .iter()
            .map(|dim| u64::try_from(*dim).unwrap_or_else(|_| trap(arena, "invalid tensor shape")))
            .collect::<Vec<u64>>();
        let storage =
            radix_mir_values::dense::DenseStorage::packed_float_from_values(format, &dims, mapped)
                .unwrap_or_else(|| trap(arena, "packed float tensor layout is invalid"));
        let tensor = TensorValue::try_contiguous_typed(storage, shape)
            .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        return tensor_handle(state, &Rc::new(RefCell::new(tensor)));
    }
    let output_kind = tensor_kind_from_code(arena, kind);
    match tensor_value_kind(mapped, output_kind, shape, Span::default()) {
        Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
        Ok(_) => trap(arena, "tensor ldexp result carrier"),
        Err(error) => trap(arena, &error.message),
    }
}

/// `(left handle, k_bits, unsigned_exp, kind) -> handle`.
pub(super) unsafe extern "C" fn tensor_ldexp_scalar(
    arena: *const Arena,
    left_handle: i64,
    k_bits: i64,
    unsigned_exp: i32,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let format = float_format_from_bridge_kind(kind)
        .unwrap_or_else(|| trap(arena, "tensor ldexp element kind"));
    let k: i128 = if unsigned_exp != 0 {
        i128::from(k_bits as u64)
    } else {
        i128::from(k_bits)
    };
    let left = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[left_handle]);
        lookup_tensor(arena, state, left_handle).borrow().clone()
    });
    let shape = left.shape.clone();
    let xs = super::views::view_logical_values(arena, &left, "tensor ldexp layout is invalid");
    with_bridge(arena, move |state| {
        let mapped = xs
            .into_iter()
            .map(|x| {
                let Value::Float(x) = x else {
                    trap(arena, "tensor ldexp element type mismatch");
                };
                Value::Float(format.ldexp(x, k))
            })
            .collect::<Vec<_>>();
        build_ldexp_tensor(arena, state, kind, shape, mapped)
    })
}

/// `(left handle, right handle, unsigned_exp, kind) -> handle`.
pub(super) unsafe extern "C" fn tensor_ldexp_tensor(
    arena: *const Arena,
    left_handle: i64,
    right_handle: i64,
    unsigned_exp: i32,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let format = float_format_from_bridge_kind(kind)
        .unwrap_or_else(|| trap(arena, "tensor ldexp element kind"));
    let (left, right) = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[left_handle, right_handle]);
        (
            lookup_tensor(arena, state, left_handle).borrow().clone(),
            lookup_tensor(arena, state, right_handle).borrow().clone(),
        )
    });
    let shape = left.shape.clone();
    let xs = super::views::view_logical_values(arena, &left, "tensor ldexp layout is invalid");
    if right.shape != shape {
        trap(arena, "tensor ldexp operand shapes differ");
    }
    let ks =
        super::views::view_logical_values(arena, &right, "tensor ldexp exponent layout is invalid");
    with_bridge(arena, move |state| {
        let mapped = xs
            .into_iter()
            .zip(ks)
            .map(|(x, k_val)| {
                let Value::Float(x) = x else {
                    trap(arena, "tensor ldexp element type mismatch");
                };
                let k = match k_val {
                    Value::UInt(u) => i128::from(u),
                    Value::Int(i) if unsigned_exp != 0 => i128::from(i as u64),
                    Value::Int(i) => i128::from(i),
                    _ => trap(arena, "tensor ldexp exponent element type mismatch"),
                };
                Value::Float(format.ldexp(x, k))
            })
            .collect::<Vec<_>>();
        build_ldexp_tensor(arena, state, kind, shape, mapped)
    })
}

/// Elementwise fused multiply-add `(a_handle, b_handle, c_handle, kind) -> handle`.
pub(super) unsafe extern "C" fn tensor_fma(
    arena: *const Arena,
    a_handle: i64,
    b_handle: i64,
    c_handle: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let format = float_format_from_bridge_kind(kind)
        .unwrap_or_else(|| trap(arena, "tensor fma element kind"));
    let (a_t, b_t, c_t) = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[a_handle, b_handle, c_handle]);
        (
            lookup_tensor(arena, state, a_handle).borrow().clone(),
            lookup_tensor(arena, state, b_handle).borrow().clone(),
            lookup_tensor(arena, state, c_handle).borrow().clone(),
        )
    });
    let shape = a_t.shape.clone();
    if b_t.shape != shape || c_t.shape != shape {
        trap(arena, "tensor fma operand shapes differ");
    }
    let as_vals = super::views::view_logical_values(arena, &a_t, "tensor fma layout is invalid");
    let bs_vals = super::views::view_logical_values(arena, &b_t, "tensor fma layout is invalid");
    let cs_vals = super::views::view_logical_values(arena, &c_t, "tensor fma layout is invalid");
    with_bridge(arena, move |state| {
        let mapped = as_vals
            .into_iter()
            .zip(bs_vals)
            .zip(cs_vals)
            .map(|((a, b), c)| {
                let (Value::Float(a), Value::Float(b), Value::Float(c)) = (a, b, c) else {
                    trap(arena, "tensor fma element type mismatch");
                };
                Value::Float(format.fma(a, b, c))
            })
            .collect::<Vec<_>>();
        build_ldexp_tensor(arena, state, kind, shape, mapped)
    })
}

/// A packed integer target decoded from its bridge kind code: `(bits, signed, low, high)`.
/// `None` for a dense or narrow-store code.
fn packed_narrow_target(code: i64) -> Option<(u8, bool, i128, i128)> {
    let (bits, signed) = device::packed_kind_of(code)?;
    let (low, high) = if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    };
    Some((bits, signed, low, high))
}

/// One checked narrowing cell into a packed destination, or the message op 104 reports.
fn convert_packed_cell(
    value: Value,
    _bits: u8,
    signed: bool,
    low: i128,
    high: i128,
) -> Result<Value, String> {
    let exact = match value {
        Value::Int(v) => i128::from(v),
        Value::UInt(v) => i128::from(v),
        Value::BigInt(v) => v
            .to_i128()
            .ok_or_else(|| "integer tensor conversion carrier".to_owned())?,
        Value::Float(v) => {
            let rounded = v.trunc();
            if !rounded.is_finite()
                || !(-9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0).contains(&rounded)
            {
                return Err(
                    radix_runtime_contract::trap::text::FLOAT_TO_INTEGER_CONVERSION_OUT_OF_RANGE
                        .to_owned(),
                );
            }
            if rounded < 0.0 {
                i128::from(rounded as i64)
            } else {
                i128::from(rounded as u64)
            }
        }
        _ => return Err("tensor unary element type mismatch".to_owned()),
    };
    if !(low..=high).contains(&exact) {
        return Err(radix_runtime_contract::trap::text::INTEGER_CONVERSION_OUT_OF_RANGE.to_owned());
    }
    if signed {
        i64::try_from(exact)
            .map(Value::Int)
            .map_err(|_| "integer tensor conversion signed carrier".to_owned())
    } else {
        u64::try_from(exact)
            .map(Value::UInt)
            .map_err(|_| "integer tensor conversion unsigned carrier".to_owned())
    }
}

fn integer_tensor_width(
    arena: &Arena,
    code: i64,
    error: &str,
) -> (radix_types::NumericWidth, i128, i128) {
    use radix_types::NumericWidth;
    let width = match code {
        device::TENSOR_KIND_I8 => NumericWidth::I8,
        device::TENSOR_KIND_I16 => NumericWidth::I16,
        device::TENSOR_KIND_U16 => NumericWidth::U16,
        device::DENSE_KIND_I32 => NumericWidth::I32,
        device::DENSE_KIND_I64 => NumericWidth::I64,
        device::DENSE_KIND_U8 => NumericWidth::U8,
        device::DENSE_KIND_U32 => NumericWidth::U32,
        device::DENSE_KIND_U64 => NumericWidth::U64,
        _ => trap(arena, error),
    };
    let (low, high) = width.integer_range().unwrap_or_else(|| trap(arena, error));
    (width, low, high)
}

/// One integer-tensor conversion cell, or the message op 104 would trap with. Checked
/// narrowing records that message instead of trapping; the trapping conversion calls the same
/// rules so both routes word an out-of-range cell identically.
fn convert_integer_cell(
    value: Value,
    width: radix_types::NumericWidth,
    low: i128,
    high: i128,
) -> Result<Value, String> {
    use radix_types::NumericWidth;
    let (exact, source_kind) = match value {
        Value::Int(v) => (i128::from(v), "numerus"),
        Value::UInt(v) => (i128::from(v), "numerus"),
        Value::Float(v) => {
            let rounded = v.trunc();
            if !rounded.is_finite() {
                return Err(
                    radix_runtime_contract::trap::text::FLOAT_TO_INTEGER_CONVERSION_OUT_OF_RANGE
                        .to_owned(),
                );
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let exact = if width == NumericWidth::U64 {
                if !(0.0..18_446_744_073_709_551_616.0).contains(&rounded) {
                    return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
                        "fractus", "numerus",
                    ));
                }
                i128::from(rounded as u64)
            } else {
                if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&rounded) {
                    return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
                        "fractus", "numerus",
                    ));
                }
                i128::from(rounded as i64)
            };
            (exact, "fractus")
        }
        _ => return Err("tensor unary element type mismatch".to_owned()),
    };
    if !(low..=high).contains(&exact) {
        return Err(radix_runtime_contract::trap::text::conversion_out_of_range(
            source_kind,
            "numerus",
        ));
    }
    if width == NumericWidth::U64 {
        u64::try_from(exact)
            .map(Value::UInt)
            .map_err(|_| "integer tensor conversion unsigned carrier".to_owned())
    } else {
        i64::try_from(exact)
            .map(Value::Int)
            .map_err(|_| "integer tensor conversion signed carrier".to_owned())
    }
}

/// Explicit or rounding-derived elementwise numeric conversion to a fixed-width integer tensor
/// under trapping, saturating, or wrapping destination policy. Non-finite floats always trap.
fn tensor_convert_integer_op(arena: &Arena, handle: i64, op: i64, code: i64) -> i64 {
    use radix_types::IntPolicy;
    #[derive(Copy, Clone)]
    enum RoundMode {
        Trunc,
        Floor,
        Ceil,
        HalfEven,
    }
    let (policy, mode) = match op {
        104 => (IntPolicy::Trapping, RoundMode::Trunc),
        110 => (IntPolicy::Trapping, RoundMode::Floor),
        111 => (IntPolicy::Trapping, RoundMode::Ceil),
        112 => (IntPolicy::Trapping, RoundMode::HalfEven),
        113 => (IntPolicy::Saturating, RoundMode::Trunc),
        114 => (IntPolicy::Saturating, RoundMode::Floor),
        115 => (IntPolicy::Saturating, RoundMode::Ceil),
        116 => (IntPolicy::Saturating, RoundMode::HalfEven),
        117 => (IntPolicy::Wrapping, RoundMode::Trunc),
        118 => (IntPolicy::Wrapping, RoundMode::Floor),
        119 => (IntPolicy::Wrapping, RoundMode::Ceil),
        120 => (IntPolicy::Wrapping, RoundMode::HalfEven),
        _ => trap(arena, "integer tensor conversion op"),
    };
    let (width, low, high) = integer_tensor_width(arena, code, "integer tensor conversion kind");
    let output_kind = kind_from_code(arena, code);
    let source = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        lookup_tensor(arena, state, handle).borrow().clone()
    });
    let shape = source.shape.clone();
    let values =
        super::views::view_logical_values(arena, &source, "tensor unary layout is invalid");
    with_bridge(arena, move |state| {
        let converted = values
            .into_iter()
            .map(|value| match value {
                Value::Float(v) => {
                    let rounded = match mode {
                        RoundMode::Trunc => v.trunc(),
                        RoundMode::Floor => v.floor(),
                        RoundMode::Ceil => v.ceil(),
                        RoundMode::HalfEven => v.round_ties_even(),
                    };
                    match policy {
                        IntPolicy::Trapping => {
                            convert_integer_cell(Value::Float(rounded), width, low, high)
                                .unwrap_or_else(|message| trap(arena, &message))
                        }
                        IntPolicy::Saturating => {
                            if rounded.is_nan() {
                                return convert_integer_cell(
                                    Value::Float(rounded),
                                    width,
                                    low,
                                    high,
                                )
                                .unwrap_or_else(|message| trap(arena, &message));
                            }
                            #[allow(clippy::cast_possible_truncation)]
                            let exact = if rounded.is_infinite() {
                                if rounded.is_sign_negative() {
                                    low
                                } else {
                                    high
                                }
                            } else if rounded <= low as f64 {
                                low
                            } else if rounded >= high as f64 {
                                high
                            } else {
                                rounded as i128
                            };
                            radix_mir_values::value::saturating_word_result(exact, width)
                        }
                        IntPolicy::Wrapping => {
                            if !rounded.is_finite() {
                                return convert_integer_cell(
                                    Value::Float(rounded),
                                    width,
                                    low,
                                    high,
                                )
                                .unwrap_or_else(|message| trap(arena, &message));
                            }
                            radix_mir_values::value::modular_word_float_result(rounded, width)
                        }
                    }
                }
                other => convert_integer_cell(other, width, low, high)
                    .unwrap_or_else(|message| trap(arena, &message)),
            })
            .collect::<Vec<_>>();
        match tensor_value_kind(converted, Some(output_kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor unary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Narrow an integer tensor under a new target kind, reporting the first cell that does not fit
/// instead of trapping: `(handle, element kind code) -> handle`. A fitting tensor returns its
/// fresh handle; an out-of-range cell returns the zero handle and records the message op 104
/// would trap with for [`tensor_narrow_failure`].
///
/// # Safety
///
/// `handle` names a tensor in the bridge registry for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_narrow_checked(
    arena: *const Arena,
    handle: i64,
    code: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let source = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        lookup_tensor(arena, state, handle).borrow().clone()
    });
    let shape = source.shape.clone();
    let values =
        super::views::view_logical_values(arena, &source, "tensor unary layout is invalid");
    if let Some((bits, signed, low, high)) = packed_narrow_target(code) {
        return with_bridge(arena, move |state| {
            let mut converted = Vec::with_capacity(values.len());
            for value in values {
                match convert_packed_cell(value, bits, signed, low, high) {
                    Ok(value) => converted.push(value),
                    Err(message) => {
                        state.narrow_failure = Some(message);
                        return 0;
                    }
                }
            }
            let dims = shape
                .iter()
                .map(|dim| {
                    u64::try_from(*dim).unwrap_or_else(|_| trap(arena, "invalid tensor shape"))
                })
                .collect::<Vec<u64>>();
            let storage = radix_mir_values::dense::DenseStorage::packed_from_values(
                bits, signed, &dims, converted,
            )
            .unwrap_or_else(|| trap(arena, "packed tensor layout is invalid"));
            let tensor = TensorValue::try_contiguous_typed(storage, shape)
                .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
            tensor_handle(state, &Rc::new(RefCell::new(tensor)))
        });
    }
    let (width, low, high) = integer_tensor_width(arena, code, "integer tensor conversion kind");
    let output_kind = kind_from_code(arena, code);
    with_bridge(arena, move |state| {
        let mut converted = Vec::with_capacity(values.len());
        for value in values {
            match convert_integer_cell(value, width, low, high) {
                Ok(value) => converted.push(value),
                Err(message) => {
                    state.narrow_failure = Some(message);
                    return 0;
                }
            }
        }
        match tensor_value_kind(converted, Some(output_kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor unary result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// The interpreter's wording of the latest checked integer narrowing's out-of-range cell.
pub(super) unsafe extern "C" fn tensor_narrow_failure(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let message = state.narrow_failure.take().unwrap_or_default();
        text_cell(message.as_bytes())
    })
}

/// Publish cells whose result-width policy has already been applied by `lift_result_value`.
/// F32 cells can be packed directly: asking `from_values_exact` to prove them again adds
/// a full scan, while keeping an inexact result boxed would violate the declared width.
pub(super) fn lift_result_tensor(
    arena: &Arena,
    data: Vec<Value>,
    kind: DenseKind,
    shape: Vec<i64>,
) -> Tensor {
    if kind == DenseKind::F32 {
        let values = data
            .into_iter()
            .map(|value| match value {
                Value::Float(value) => narrow_f64(value),
                _ => trap(arena, "tensor lift element type mismatch"),
            })
            .collect();
        let tensor = TensorValue::try_contiguous_typed(
            radix_mir_values::dense::DenseStorage::F32(values),
            shape,
        )
        .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        return Rc::new(RefCell::new(tensor));
    }
    match tensor_value_kind(data, Some(kind), shape, Span::default()) {
        Ok(Value::Tensor(tensor)) => tensor,
        Ok(_) => trap(arena, "tensor lift result carrier"),
        Err(error) => trap(arena, &error.message),
    }
}

/// Publish the finished cells of plain elementwise arithmetic under their declared kind. An
/// inexact `f32` cell stays boxed, as the interpreter's exact element store leaves it, so a chain
/// of operations rounds once where the result lands in typed storage rather than after each
/// operation.
pub(super) fn lift_arithmetic_tensor(
    arena: &Arena,
    data: Vec<Value>,
    kind: DenseKind,
    shape: Vec<i64>,
) -> Tensor {
    match tensor_value_kind(data, Some(kind), shape, Span::default()) {
        Ok(Value::Tensor(tensor)) => tensor,
        Ok(_) => trap(arena, "tensor lift result carrier"),
        Err(error) => trap(arena, &error.message),
    }
}

/// Store an integer tensor under a declared element policy. The source remains unchanged;
/// every finished cell is checked before fresh backing is published to generated code.
///
/// # Safety
///
/// `arena` is live; `suffix` points to `length` bytes in the generated image.
pub(super) unsafe extern "C" fn tensor_store(
    arena: *const Arena,
    handle: i64,
    code: i64,
    suffix: *const u8,
    length: i64,
) -> i64 {
    // SAFETY: the generated caller owns the arena and the static suffix bytes for this call.
    let arena = unsafe { &*arena };
    // SAFETY: the emitter supplies the exact length of its static suffix data.
    let suffix = unsafe { std::slice::from_raw_parts(suffix, length as usize) };
    let suffix = String::from_utf8_lossy(suffix);
    use radix_types::NumericWidth;
    let (width, low, high) = integer_tensor_width(arena, code, "integer tensor store kind");
    let kind = kind_from_code(arena, code);
    let source = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let source = source.borrow().clone();
    let values =
        super::views::view_logical_values(arena, &source, "tensor logical layout is invalid");
    let shape = source.shape.clone();
    with_bridge(arena, |state| {
        let data = values
            .into_iter()
            .map(|value| {
                let exact = match &value {
                    Value::BigInt(value) => value
                        .to_i128()
                        .unwrap_or_else(|| trap(arena, "integer tensor store carrier")),
                    _ => value_as_int(arena, &value),
                };
                if !(low..=high).contains(&exact) {
                    if exact < 0 && width.is_unsigned_int() {
                        let (site, overflow) = suffix
                            .strip_suffix(" (integer overflow)")
                            .map_or((suffix.as_ref(), ""), |site| (site, " (integer overflow)"));
                        trap(arena, &format!("{exact}{site} (a negative value cannot be stored in an unsigned slot){overflow}"));
                    }
                    trap(arena, &format!("{exact}{suffix}"));
                }
                if width == NumericWidth::U64 {
                    Value::UInt(
                        u64::try_from(exact).unwrap_or_else(|_| {
                            trap(arena, "integer tensor store unsigned carrier")
                        }),
                    )
                } else {
                    Value::Int(
                        i64::try_from(exact)
                            .unwrap_or_else(|_| trap(arena, "integer tensor store signed carrier")),
                    )
                }
            })
            .collect();
        collect_if_due(arena, state, &[handle]);
        match tensor_value_kind(data, Some(kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "integer tensor store result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Tensor methods compute in binary64; division stores at the result element width.
///
/// # Safety
/// `arena` is live and tensor-tagged operands are registered bridge handles.
pub(super) unsafe extern "C" fn tensor_method(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    if let Some(format) = complex_kind_format(kind) {
        // SAFETY: the method's operands obey the identical lift ABI; the arena is live.
        return unsafe {
            complex_tensor_lift(
                &*arena, op, left_tag, left_bits, right_tag, right_bits, format,
            )
        };
    }
    if !matches!(kind, device::DENSE_KIND_F32 | device::DENSE_KIND_F64) {
        // SAFETY: the method's operands obey the identical lift ABI.
        return unsafe {
            if op <= 2 {
                tensor_lift(arena, op, left_tag, left_bits, right_tag, right_bits, kind)
            } else {
                tensor_arithmetic(arena, op, left_tag, left_bits, right_tag, right_bits, kind)
            }
        };
    }
    // SAFETY: the generated caller owns the live arena.
    let arena = unsafe { &*arena };
    let _roots = operand_roots(
        arena,
        &tagged_roots(&[(left_tag, left_bits), (right_tag, right_bits)]),
    );
    if let Some(handle) = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[left_bits, right_bits]);
        dense_float_method(
            arena, state, op, left_tag, left_bits, right_tag, right_bits, kind,
        )
    }) {
        return handle;
    }
    let left = lift_operand(arena, left_tag, left_bits);
    let right = if op == 5 {
        LiftOperand::Scalar(Value::Float(0.0))
    } else {
        lift_operand(arena, right_tag, right_bits)
    };
    with_bridge(arena, |state| {
        let (left, right) = rank_extend_pair(arena, left, right);
        let shape = match (&left, &right) {
            (LiftOperand::Tensor { shape: left, .. }, LiftOperand::Tensor { shape: right, .. }) => {
                if left != right {
                    trap(arena, "tensor method shape mismatch");
                }
                left.clone()
            }
            (LiftOperand::Tensor { shape, .. }, _) | (_, LiftOperand::Tensor { shape, .. }) => {
                shape.clone()
            }
            _ => trap(arena, "tensor method has no tensor operand"),
        };
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, "tensor method shape is invalid"));
        let left = lift_floats(arena, &left, count);
        let right = lift_floats(arena, &right, count);
        let data = left
            .into_iter()
            .zip(right)
            .map(|(left, right)| {
                let value = match op {
                    0 => left + right,
                    1 => left - right,
                    2 => left * right,
                    3 => left / right,
                    5 => -left,
                    _ => trap(arena, "tensor method operator"),
                };
                Value::Float(value)
            })
            .collect();
        let tensor = if op == 3 {
            lift_result_tensor(arena, data, kind_from_code(arena, kind), shape)
        } else {
            lift_arithmetic_tensor(arena, data, kind_from_code(arena, kind), shape)
        };
        tensor_handle(state, &tensor)
    })
}

/// One fast-path operand series: a borrowed tensor prefix or one broadcast scalar.
enum DenseFloatSeries {
    Tensor(Vec<f64>),
    Scalar(f64),
}

impl DenseFloatSeries {
    fn read(&self, index: usize) -> f64 {
        match self {
            Self::Tensor(values) => values[index],
            Self::Scalar(value) => *value,
        }
    }
}

/// The dense-float form of [`tensor_method`]: read each tensor operand's row-major float
/// prefix directly ([`TensorValue::float_prefix`]), apply the operator elementwise in
/// binary64, and publish the result under the declared kind. The stored values, traps, and
/// result carrier are exactly what the boxed path produces: binary64 keeps the computed bits,
/// and an inexact binary32 result stays boxed except for division, which stores at its width.
/// `None` declines anything else — rank broadcasts, shape mismatches, non-float, boxed,
/// deferred, or short backings, failed synchronizations, or unrepresentable shapes — and the
/// caller keeps its boxed path, so every such run behaves exactly as before.
fn dense_float_method(
    arena: &Arena,
    state: &mut BridgeState,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> Option<i64> {
    let result_kind = match kind {
        x if x == device::DENSE_KIND_F64 => DenseKind::F64,
        x if x == device::DENSE_KIND_F32 => DenseKind::F32,
        _ => return None,
    };
    if !matches!(op, 0..=3 | 5) {
        return None;
    }
    let tensor_tag = abi::TAG_TENSOR as i32;
    let left_tensor = (left_tag == tensor_tag).then(|| lookup_tensor(arena, state, left_bits));
    // Negation carries a dummy scalar right operand; no tensor is lifted for it.
    let right_tensor = if op == 5 {
        None
    } else {
        (right_tag == tensor_tag).then(|| lookup_tensor(arena, state, right_bits))
    };
    let shape = match (&left_tensor, &right_tensor) {
        (Some(left), Some(right)) => {
            let left_shape = left.borrow().shape.clone();
            let right_shape = right.borrow().shape.clone();
            if left_shape != right_shape {
                // The boxed path decides between the rank broadcast and the mismatch trap.
                return None;
            }
            left_shape
        }
        (Some(left), None) => left.borrow().shape.clone(),
        (None, Some(right)) => right.borrow().shape.clone(),
        (None, None) => return None,
    };
    let count = tensor_shape_element_count(&shape)?;
    let left = match &left_tensor {
        Some(tensor) => DenseFloatSeries::Tensor(tensor.borrow().float_prefix(count)?),
        None => DenseFloatSeries::Scalar(value_as_float(
            arena,
            &cell_value(arena, state, left_tag, left_bits),
        )),
    };
    let right = match (&right_tensor, op) {
        (Some(tensor), _) => DenseFloatSeries::Tensor(tensor.borrow().float_prefix(count)?),
        (None, 5) => DenseFloatSeries::Scalar(0.0),
        (None, _) => DenseFloatSeries::Scalar(value_as_float(
            arena,
            &cell_value(arena, state, right_tag, right_bits),
        )),
    };
    let mut data = Vec::with_capacity(count);
    match op {
        0 => {
            for index in 0..count {
                data.push(left.read(index) + right.read(index));
            }
        }
        1 => {
            for index in 0..count {
                data.push(left.read(index) - right.read(index));
            }
        }
        2 => {
            for index in 0..count {
                data.push(left.read(index) * right.read(index));
            }
        }
        3 => {
            for index in 0..count {
                data.push(left.read(index) / right.read(index));
            }
        }
        _ => {
            for index in 0..count {
                data.push(-left.read(index));
            }
        }
    }
    let data: Vec<Value> = data.into_iter().map(Value::Float).collect();
    let tensor = if op == 3 {
        lift_result_tensor(arena, data, result_kind, shape)
    } else {
        match tensor_value_kind(data, Some(result_kind), shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor,
            _ => return None,
        }
    };
    Some(tensor_handle(state, &tensor))
}

/// The interpreter's batched matmul rules, shared by the boxed and dense paths so every
/// shape and batch trap stays identical: a rank-two-to-four receiver, an argument whose
/// batch axes are a receiver prefix (a vector only beside rank two), and agreeing
/// contracted extents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MatmulPlan {
    vector_rhs: bool,
    rows: i64,
    inner: i64,
    columns: i64,
    matrices: i64,
    /// Left batches served by one right matrix.
    trailing_repeat: i64,
    /// Right batches served by one left matrix.
    leading_repeat: i64,
    /// The longer batch prefix (at most two axes), which the result carries.
    result_batch: [i64; 2],
    result_batch_len: usize,
}

impl MatmulPlan {
    fn left_stride(&self) -> usize {
        usize::try_from(self.rows * self.inner).unwrap_or_default()
    }

    fn right_stride(&self) -> usize {
        let cells = if self.vector_rhs {
            self.inner
        } else {
            self.inner * self.columns
        };
        usize::try_from(cells).unwrap_or_default()
    }

    fn matrix_cells(&self) -> usize {
        usize::try_from(self.rows * self.columns).unwrap_or_default()
    }

    fn batch_slices<'a, T>(
        &self,
        batch: i64,
        left: &'a [T],
        right: &'a [T],
    ) -> Result<(&'a [T], &'a [T]), &'static str> {
        let left_stride = self.left_stride();
        let right_stride = self.right_stride();
        let lhs_batch = usize::try_from(batch / self.leading_repeat.max(1)).unwrap_or_default();
        let left_base = lhs_batch * left_stride;
        let rhs_batch = usize::try_from(batch / self.trailing_repeat.max(1)).unwrap_or_default();
        let right_base = rhs_batch * right_stride;
        if left_base + left_stride > left.len() || right_base + right_stride > right.len() {
            return Err("tensor matmul inner dimension mismatch");
        }
        Ok((
            &left[left_base..left_base + left_stride],
            &right[right_base..right_base + right_stride],
        ))
    }

    fn output_shape(&self, _left_shape: &[i64]) -> Vec<i64> {
        let mut shape = self.result_batch[..self.result_batch_len].to_vec();
        shape.push(self.rows);
        if !self.vector_rhs {
            shape.push(self.columns);
        }
        shape
    }
}

fn checked_extent_product(extents: &[i64]) -> Result<i64, &'static str> {
    extents
        .iter()
        .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
        .ok_or("tensor element count overflows")
}

/// Pure shape and batch planner behind [`matmul_plan`].
fn plan_matmul(l_shape: &[i64], r_shape: &[i64]) -> Result<MatmulPlan, &'static str> {
    if !(2..=4).contains(&l_shape.len()) {
        return Err("tensor matmul requires rank-2..4 tensor receiver");
    }
    let vector_rhs = r_shape.len() == 1 && l_shape.len() == 2;
    if !vector_rhs && !(2..=4).contains(&r_shape.len()) {
        return Err("tensor matmul requires rank-2..4 tensor argument");
    }
    let left_batch = &l_shape[..l_shape.len() - 2];
    let right_batch: &[i64] = if vector_rhs {
        &[]
    } else {
        &r_shape[..r_shape.len() - 2]
    };
    let shared = left_batch.len().min(right_batch.len());
    if left_batch[..shared] != right_batch[..shared] {
        return Err(radix_runtime_contract::tensor::ERR_MATMUL_BATCH_DIMENSION);
    }
    let rows = l_shape[l_shape.len() - 2];
    let inner = l_shape[l_shape.len() - 1];
    let inner_right = if vector_rhs {
        r_shape[0]
    } else {
        r_shape[r_shape.len() - 2]
    };
    if inner != inner_right {
        return Err("tensor matmul inner dimension mismatch");
    }
    let columns = if vector_rhs {
        1
    } else {
        r_shape[r_shape.len() - 1]
    };
    let result_batch: Vec<i64> = if left_batch.len() >= right_batch.len() {
        left_batch
    } else {
        right_batch
    }
    .to_vec();
    let matrices = checked_extent_product(&result_batch)?;
    let result_batch_len = result_batch.len();
    let mut result_batch_axes = [1, 1];
    result_batch_axes[..result_batch_len].copy_from_slice(&result_batch);
    // The shorter batch prefix is shared: its matrices broadcast across the
    // longer operand's remaining trailing axes.
    let trailing_repeat = checked_extent_product(&left_batch[shared..])?;
    let leading_repeat = checked_extent_product(&right_batch[shared..])?;
    let (rows, inner, columns) = (rows.max(0), inner.max(0), columns.max(0));
    Ok(MatmulPlan {
        vector_rhs,
        rows,
        inner,
        columns,
        matrices,
        trailing_repeat,
        leading_repeat,
        result_batch: result_batch_axes,
        result_batch_len,
    })
}

fn matmul_plan(arena: &Arena, l_shape: &[i64], r_shape: &[i64]) -> MatmulPlan {
    plan_matmul(l_shape, r_shape).unwrap_or_else(|message| trap(arena, message))
}

/// Accumulate one matrix-vector product (`[rows, inner] * [inner] -> [rows]`) in
/// ascending `k` order.
fn matmul_vector_into<T: Copy, E>(
    plan: &MatmulPlan,
    left: &[T],
    right: &[T],
    out: &mut [T],
    mut mac: impl FnMut(T, T, T) -> Result<T, E>,
) -> Result<(), E> {
    let rows = usize::try_from(plan.rows).unwrap_or_default();
    let inner = usize::try_from(plan.inner).unwrap_or_default();
    for (i, cell) in out.iter_mut().take(rows).enumerate() {
        let mut acc = *cell;
        let row_left = i * inner;
        for kk in 0..inner {
            acc = mac(acc, left[row_left + kk], right[kk])?;
        }
        *cell = acc;
    }
    Ok(())
}

/// Accumulate one matrix-matrix product (`[rows, inner] * [inner, columns] -> [rows, columns]`)
/// in the interpreter's `i / k / j` order.
fn matmul_matrix_into<T: Copy, E>(
    plan: &MatmulPlan,
    left: &[T],
    right: &[T],
    out: &mut [T],
    mut mac: impl FnMut(T, T, T) -> Result<T, E>,
) -> Result<(), E> {
    let rows = usize::try_from(plan.rows).unwrap_or_default();
    let inner = usize::try_from(plan.inner).unwrap_or_default();
    let columns = usize::try_from(plan.columns).unwrap_or_default();
    for i in 0..rows {
        let row_left = i * inner;
        let row_out = i * columns;
        for kk in 0..inner {
            let factor = left[row_left + kk];
            let row_right = kk * columns;
            for j in 0..columns {
                out[row_out + j] = mac(out[row_out + j], factor, right[row_right + j])?;
            }
        }
    }
    Ok(())
}

/// Accumulate one matmul batch into `out` (already initialized to the additive identity).
fn matmul_batch_into<T: Copy, E>(
    plan: &MatmulPlan,
    left: &[T],
    right: &[T],
    out: &mut [T],
    mac: impl FnMut(T, T, T) -> Result<T, E>,
) -> Result<(), E> {
    if plan.vector_rhs {
        return matmul_vector_into(plan, left, right, out, mac);
    }
    matmul_matrix_into(plan, left, right, out, mac)
}

/// Row and column block width for the dense float product. A block keeps one
/// tile of output cells live while each cell's contracted terms are added in
/// ascending `k`, so tiling never reassociates a sum.
const DENSE_MATMUL_TILE: usize = 64;

/// Dense float matrix product: every cell accumulates its terms ascending in
/// `k` as `acc += a * b` (no fused multiply-add, no reassociation) and is
/// written once into the caller's output buffer.
fn dense_float_matrix_into(
    left: &[f64],
    right: &[f64],
    out: &mut [f64],
    rows: usize,
    inner: usize,
    columns: usize,
) {
    for row_start in (0..rows).step_by(DENSE_MATMUL_TILE) {
        for column_start in (0..columns).step_by(DENSE_MATMUL_TILE) {
            let row_end = (row_start + DENSE_MATMUL_TILE).min(rows);
            let column_end = (column_start + DENSE_MATMUL_TILE).min(columns);
            let mut acc = [0.0_f64; DENSE_MATMUL_TILE * DENSE_MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let factor = left[row * inner + step];
                    for column in column_start..column_end {
                        let slot = (row - row_start) * DENSE_MATMUL_TILE + column - column_start;
                        acc[slot] += factor * right[step * columns + column];
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * DENSE_MATMUL_TILE + column - column_start;
                    out[row * columns + column] = acc[slot];
                }
            }
        }
    }
}

/// Dense float matrix-vector product: one ascending-`k` sum per output row.
fn dense_float_vector_into(
    left: &[f64],
    right: &[f64],
    out: &mut [f64],
    rows: usize,
    inner: usize,
) {
    for (row, cell) in out.iter_mut().take(rows).enumerate() {
        let mut acc = 0.0_f64;
        for step in 0..inner {
            acc += left[row * inner + step] * right[step];
        }
        *cell = acc;
    }
}

/// The dense-float form of [`tensor_matmul`]: read each operand's row-major float prefix
/// directly ([`TensorValue::float_prefix`]), run the matrix and vector kernels in binary64
/// with each cell's k ascending (`acc += a*b`, no mul_add), and store the result as typed
/// dense storage — no boxed carriers cross the bridge. The shared batch rules
/// ([`matmul_plan`]) keep every shape and batch trap identical to the boxed path, and the
/// stored cells are the boxed path's bits: binary64 keeps the accumulation, binary32
/// rounds each finished cell once through [`narrow_f64`] as [`lift_result_value`] and
/// [`lift_result_tensor`] do together. `None` declines anything else — non-float, boxed,
/// deferred, short backings, or unrepresentable shapes — and the caller keeps its boxed
/// path, so every such run behaves exactly as before.
fn dense_float_matmul(
    arena: &Arena,
    state: &mut BridgeState,
    left: i64,
    right: i64,
    kind_code: i64,
) -> Option<i64> {
    let result_kind = match kind_code {
        x if x == device::DENSE_KIND_F64 => DenseKind::F64,
        x if x == device::DENSE_KIND_F32 => DenseKind::F32,
        _ => return None,
    };
    let left_tensor = lookup_tensor(arena, state, left);
    let right_tensor = lookup_tensor(arena, state, right);
    let (l_shape, r_shape) = {
        let left = left_tensor.borrow();
        let right = right_tensor.borrow();
        (left.shape.clone(), right.shape.clone())
    };
    let l_count = tensor_shape_element_count(&l_shape)?;
    let r_count = tensor_shape_element_count(&r_shape)?;
    let (a, b) = {
        let left = left_tensor.borrow();
        let right = right_tensor.borrow();
        let a = left.float_prefix(l_count)?;
        let b = right.float_prefix(r_count)?;
        (a, b)
    };
    let plan = matmul_plan(arena, &l_shape, &r_shape);
    let matrix_cells = plan.matrix_cells();
    let batch_count = usize::try_from(plan.matrices).unwrap_or_default();
    let mut data = vec![0.0_f64; matrix_cells * batch_count];
    for batch in 0..plan.matrices {
        let (left_slice, right_slice) = plan
            .batch_slices(batch, &a, &b)
            .unwrap_or_else(|message| trap(arena, message));
        let out_base = usize::try_from(batch).unwrap_or_default() * matrix_cells;
        let out = &mut data[out_base..out_base + matrix_cells];
        let rows = usize::try_from(plan.rows).unwrap_or_default();
        let inner = usize::try_from(plan.inner).unwrap_or_default();
        if plan.vector_rhs {
            dense_float_vector_into(left_slice, right_slice, out, rows, inner);
        } else {
            let columns = usize::try_from(plan.columns).unwrap_or_default();
            dense_float_matrix_into(left_slice, right_slice, out, rows, inner, columns);
        }
    }
    let storage = match result_kind {
        DenseKind::F64 => DenseStorage::F64(data),
        DenseKind::F32 => DenseStorage::F32(data.into_iter().map(narrow_f64).collect()),
        _ => return None,
    };
    let shape = plan.output_shape(&l_shape);
    let tensor = TensorValue::try_contiguous_typed(storage, shape)?;
    Some(tensor_handle(state, &Rc::new(RefCell::new(tensor))))
}

/// Apply one floating operator to all cells after selecting it once for the whole lift.
/// Monomorphized operators keep division out of the existing add/subtract/multiply cell loops.
/// Rounding rows (`sqrt`/`cbrt`) round operands and results. Division is rounded when
/// its result tensor is published; other arithmetic retains its `f64` carrier.
fn lift_float_values(
    arena: &Arena,
    kind_code: i64,
    left: &[f64],
    right: &[f64],
    count: usize,
    round_cells: bool,
    operator: impl Fn(f64, f64) -> f64,
) -> Vec<Value> {
    let float_kind = matches!(kind_code, device::DENSE_KIND_F32 | device::DENSE_KIND_F64);
    (0..count)
        .map(|index| {
            let (a, b) = (left[index], right[index]);
            let (a, b) = if round_cells && kind_code == device::DENSE_KIND_F32 {
                (narrow_operand(a), narrow_operand(b))
            } else {
                (a, b)
            };
            let value = operator(a, b);
            if float_kind && !round_cells {
                Value::Float(value)
            } else {
                lift_result_value(arena, kind_code, Some(value), None)
            }
        })
        .collect()
}

/// Compute a guarded wide integer lift without narrowing its intermediate cells.
/// The classifier permits this kind only for a private lift result consumed by a store.
fn wide_store_lift(
    arena: &Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
) -> i64 {
    let operator = match op {
        0 => radix_mir::MirBinOp::Add,
        1 => radix_mir::MirBinOp::Sub,
        2 => radix_mir::MirBinOp::Mul,
        3 => radix_mir::MirBinOp::Div,
        4 => radix_mir::MirBinOp::Mod,
        _ => trap(arena, "device bridge tensor lift operator"),
    };
    let _roots = operand_roots(
        arena,
        &tagged_roots(&[(left_tag, left_bits), (right_tag, right_bits)]),
    );
    let left = lift_operand(arena, left_tag, left_bits);
    let right = lift_operand(arena, right_tag, right_bits);
    let (shape, extra) = match (&left, &right) {
        (LiftOperand::Tensor { shape: a, .. }, LiftOperand::Tensor { shape: b, .. }) => {
            if a != b {
                trap(arena, "tensor lift shape");
            }
            (a.clone(), vec![left_bits, right_bits])
        }
        (LiftOperand::Tensor { shape, .. }, _) => (shape.clone(), vec![left_bits]),
        (_, LiftOperand::Tensor { shape, .. }) => (shape.clone(), vec![right_bits]),
        _ => trap(arena, "device bridge tensor lift operands"),
    };
    let count = tensor_shape_element_count(&shape)
        .unwrap_or_else(|| trap(arena, "tensor element count overflows"));
    let left = lift_values(&left, count);
    let right = lift_values(&right, count);
    if left.len() != count || right.len() != count {
        trap(arena, "tensor lift backing-length mismatch");
    }
    let width = radix_types::NumericWidth::SignedBits(128);
    let data = left
        .iter()
        .zip(&right)
        .map(|(a, b)| {
            let value = radix_mir_values::exact_int::exact_int_binop(
                a,
                b,
                operator,
                width,
                Span::default(),
            )
            .unwrap_or_else(|| trap(arena, "tensor lift element type mismatch"))
            .unwrap_or_else(|error| trap(arena, &error.message));
            let exact = radix_mir_values::inf::to_magnus(&value)
                .unwrap_or_else(|| trap(arena, "tensor lift element type mismatch"));
            if !width.contains_magnus(&exact) {
                trap(
                    arena,
                    &format!("{exact} does not fit in `signed[128]` (collection element)"),
                );
            }
            value
        })
        .collect();
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &extra);
        match tensor_value_kind(data, None, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor lift result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Apply one elementwise operator over a tensor and a tensor or broadcast scalar:
/// (op, left tag, left bits, right tag, right bits, result element kind) -> handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; tensor tags name registry tensors.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_lift(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if kind == device::TENSOR_KIND_WIDE_I128 {
        return wide_store_lift(arena, op, left_tag, left_bits, right_tag, right_bits);
    }
    if let Some(format) = complex_kind_format(kind) {
        // SAFETY: the lift operands obey the identical ABI; the arena is live.
        return unsafe {
            complex_tensor_lift(
                arena, op, left_tag, left_bits, right_tag, right_bits, format,
            )
        };
    }
    let kind_code = kind;
    let kind = kind_from_code(arena, kind_code);
    if !matches!(op, 0..=3) || (op == 3 && !matches!(kind, DenseKind::F32 | DenseKind::F64)) {
        trap(arena, "device bridge tensor lift operator");
    }
    let _roots = operand_roots(
        arena,
        &tagged_roots(&[(left_tag, left_bits), (right_tag, right_bits)]),
    );
    let left = lift_operand(arena, left_tag, left_bits);
    let right = lift_operand(arena, right_tag, right_bits);
    with_bridge(arena, move |state| {
        let (shape, extra) = match (&left, &right) {
            (LiftOperand::Tensor { shape: left, .. }, LiftOperand::Tensor { shape: right, .. }) => {
                if left != right {
                    trap(arena, "tensor lift shape");
                }
                (left.clone(), vec![left_bits, right_bits])
            }
            (LiftOperand::Tensor { shape, .. }, LiftOperand::Scalar(_)) => {
                let extra = vec![left_bits];
                (shape.clone(), extra)
            }
            (LiftOperand::Scalar(_), LiftOperand::Tensor { shape, .. }) => {
                let extra = vec![right_bits];
                (shape.clone(), extra)
            }
            (LiftOperand::Scalar(_), LiftOperand::Scalar(_)) => {
                trap(arena, "device bridge tensor lift operands")
            }
        };
        let count: usize = shape
            .iter()
            .try_fold(1_usize, |count, extent| {
                usize::try_from(*extent)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            })
            .unwrap_or_else(|| trap(arena, "tensor element count overflows"));
        let float_domain = matches!(kind, DenseKind::F32 | DenseKind::F64)
            || float_lifted(&left)
            || float_lifted(&right);
        let data: Vec<Value> = if float_domain {
            let left = lift_floats(arena, &left, count);
            let right = lift_floats(arena, &right, count);
            match op {
                0 => lift_float_values(arena, kind_code, &left, &right, count, false, |a, b| a + b),
                1 => lift_float_values(arena, kind_code, &left, &right, count, false, |a, b| a - b),
                2 => lift_float_values(arena, kind_code, &left, &right, count, false, |a, b| a * b),
                _ => lift_float_values(arena, kind_code, &left, &right, count, false, |a, b| a / b),
            }
        } else {
            let overflow = || trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW);
            let left = lift_ints(arena, &left, count);
            let right = lift_ints(arena, &right, count);
            (0..count)
                .map(|index| {
                    let (a, b) = (left[index], right[index]);
                    let exact = match op {
                        0 => a.checked_add(b),
                        1 => a.checked_sub(b),
                        _ => a.checked_mul(b),
                    }
                    .unwrap_or_else(|| overflow());
                    lift_result_value(arena, kind_code, None, Some(exact))
                })
                .collect()
        };
        collect_if_due(arena, state, &extra);
        let tensor = if op == 3 {
            lift_result_tensor(arena, data, kind, shape)
        } else {
            lift_arithmetic_tensor(arena, data, kind, shape)
        };
        tensor_handle(state, &tensor)
    })
}

/// Apply one elementwise operator over a tensor and a tensor or broadcast scalar:
/// (op, left tag, left bits, right tag, right bits, result element kind) -> handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; tensor tags name registry tensors.
pub(super) unsafe extern "C" fn tensor_arithmetic(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if kind == device::TENSOR_KIND_WIDE_I128 {
        return wide_store_lift(arena, op, left_tag, left_bits, right_tag, right_bits);
    }
    if let Some(format) = complex_kind_format(kind) {
        // SAFETY: the operands use the same lift ABI and the arena is live.
        return unsafe {
            complex_tensor_lift(
                arena, op, left_tag, left_bits, right_tag, right_bits, format,
            )
        };
    }
    let kind_code = kind;
    let kind = kind_from_code(arena, kind_code);
    if !matches!(op, 3..=20) {
        trap(arena, "device bridge tensor lift operator");
    }
    if matches!(op, 9 | 10) && !matches!(kind, DenseKind::F32 | DenseKind::F64) {
        trap(arena, "tensor math requires a floating element type");
    }
    let _roots = operand_roots(
        arena,
        &tagged_roots(&[(left_tag, left_bits), (right_tag, right_bits)]),
    );
    let left = lift_operand(arena, left_tag, left_bits);
    let right = if matches!(op, 5 | 9 | 10 | 17) {
        LiftOperand::Scalar(Value::Int(0))
    } else {
        lift_operand(arena, right_tag, right_bits)
    };
    with_bridge(arena, move |state| {
        let (shape, count, extra) = match (&left, &right) {
            (
                LiftOperand::Tensor {
                    shape: left,
                    values: a,
                },
                LiftOperand::Tensor {
                    shape: right,
                    values: b,
                },
            ) => {
                if left != right {
                    trap(
                        arena,
                        &format!("tensor lift shapes {left:?} and {right:?} differ"),
                    );
                }
                if a.len() != b.len() {
                    trap(arena, "tensor lift backing-length mismatch");
                }
                (left.clone(), a.len(), vec![left_bits, right_bits])
            }
            (LiftOperand::Tensor { shape, values }, LiftOperand::Scalar(_)) => {
                (shape.clone(), values.len(), vec![left_bits])
            }
            (LiftOperand::Scalar(_), LiftOperand::Tensor { shape, values }) => {
                (shape.clone(), values.len(), vec![right_bits])
            }
            (LiftOperand::Scalar(_), LiftOperand::Scalar(_)) => {
                trap(arena, "tensor lift has no tensor operand")
            }
        };
        if matches!(op, 11..=20) {
            let left_values = lift_values(&left, count);
            let right_values = lift_values(&right, count);
            let data = (0..count)
                .map(|index| match op {
                    11 | 12 => {
                        let equal = left_values[index] == right_values[index];
                        Value::Bool(if op == 11 { equal } else { !equal })
                    }
                    // The interpreter's own ordered comparison, so NaN, signed and unsigned
                    // mixes and bit patterns order exactly as there.
                    13 | 14 | 15 | 16 => radix_mir_values::value::compare_values(
                        left_values[index].clone(),
                        right_values[index].clone(),
                        match op {
                            13 => radix_mir::MirBinOp::Lt,
                            14 => radix_mir::MirBinOp::Gt,
                            15 => radix_mir::MirBinOp::LtEq,
                            _ => radix_mir::MirBinOp::GtEq,
                        },
                        Span::default(),
                    )
                    .unwrap_or_else(|error| trap(arena, &error.message)),
                    17 => Value::Bool(!value_as_bool(arena, &left_values[index])),
                    18 => Value::Bool(
                        value_as_bool(arena, &left_values[index])
                            && value_as_bool(arena, &right_values[index]),
                    ),
                    19 => Value::Bool(
                        value_as_bool(arena, &left_values[index])
                            || value_as_bool(arena, &right_values[index]),
                    ),
                    // Coalescing fills each `none` cell of the left tensor with the right
                    // carrier, the interpreter's per-element `vel` verdict: only the none
                    // value is absent, every present carrier crosses unchanged.
                    20 => {
                        if matches!(left_values[index], Value::Nil) {
                            right_values[index].clone()
                        } else {
                            left_values[index].clone()
                        }
                    }
                    _ => trap(arena, "device bridge tensor lift operator"),
                })
                .collect();
            collect_if_due(arena, state, &extra);
            return match tensor_value_kind(data, Some(kind), shape, Span::default()) {
                Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
                Ok(_) => trap(arena, "tensor comparison result carrier"),
                Err(error) => trap(arena, &error.message),
            };
        }
        let float_domain = matches!(op, 9 | 10) || float_lifted(&left) || float_lifted(&right);
        // True division converts the operands directly, just like mixed float arithmetic.
        // In particular, keep the full unsigned magnitude without per-cell result wrappers.
        let data: Vec<Value> = if float_domain || op == 6 {
            let left = lift_floats(arena, &left, count);
            let right = lift_floats(arena, &right, count);
            let round_cells = matches!(op, 9 | 10);
            lift_float_values(
                arena,
                kind_code,
                &left,
                &right,
                count,
                round_cells,
                |a, b| {
                    match op {
                        3 | 6 => {
                            // Integer true division traps on zero; float division stays IEEE.
                            if !float_domain && b == 0.0 {
                                trap(arena, "integer division failed");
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
                        _ => a.cbrt(),
                    }
                },
            )
        } else {
            let overflow = || trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW);
            let left = lift_ints(arena, &left, count);
            let right = lift_ints(arena, &right, count);
            (0..count)
                .map(|index| {
                    let (a, b) = (left[index], right[index]);
                    if matches!(op, 3 | 4) && b == 0 {
                        trap(arena, "integer division failed");
                    }
                    let exact = match op {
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
                        _ => a.min(b),
                    };
                    lift_result_value(arena, kind_code, None, Some(exact))
                })
                .collect()
        };
        collect_if_due(arena, state, &extra);
        let tensor = if (matches!(op, 9 | 10) || (matches!(op, 3 | 6) && (float_domain || op == 6)))
            && matches!(kind, DenseKind::F32 | DenseKind::F64)
        {
            lift_result_tensor(arena, data, kind, shape)
        } else {
            lift_arithmetic_tensor(arena, data, kind, shape)
        };
        tensor_handle(state, &tensor)
    })
}

/// Select tensor lanes by a boolean mask: (mask tag, mask bits, then tag, then bits,
/// else tag, else bits, result element kind) -> handle.
///
/// The mask is a `TAG_TENSOR` cell of boolean cells; each branch is a tensor of the
/// mask's shape or a broadcast scalar. Every lane of both branches is read before the
/// verdict chooses the stored cell, mirroring the eager interpreter lift: neither side
/// is skipped, and the result keeps the mask's shape under the declared element kind.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; tensor tags name registry tensors.
pub(super) unsafe extern "C" fn tensor_select(
    arena: *const Arena,
    mask_tag: i32,
    mask_bits: i64,
    then_tag: i32,
    then_bits: i64,
    else_tag: i32,
    else_bits: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let complex_format =
        complex_kind_format(kind).or_else(|| device::complex_sum_kind_format(kind));
    let dense_kind = complex_format
        .is_none()
        .then(|| kind_from_code(arena, kind));
    let _roots = operand_roots(
        arena,
        &tagged_roots(&[
            (mask_tag, mask_bits),
            (then_tag, then_bits),
            (else_tag, else_bits),
        ]),
    );
    let mask = lift_operand(arena, mask_tag, mask_bits);
    let then_operand = lift_operand(arena, then_tag, then_bits);
    let else_operand = lift_operand(arena, else_tag, else_bits);
    with_bridge(arena, move |state| {
        let LiftOperand::Tensor {
            shape,
            values: mask_values,
        } = &mask
        else {
            trap(arena, "device bridge tensor select mask");
        };
        let count = mask_values.len();
        let mut extra = vec![mask_bits];
        let then_values = select_branch(arena, &then_operand, shape, count, then_bits, &mut extra);
        let else_values = select_branch(arena, &else_operand, shape, count, else_bits, &mut extra);
        let data: Vec<Value> = (0..count)
            .map(|index| {
                if value_as_bool(arena, &mask_values[index]) {
                    then_values[index].clone()
                } else {
                    else_values[index].clone()
                }
            })
            .collect();
        collect_if_due(arena, state, &extra);
        let tensor = if let Some(format) = complex_format {
            let data = data
                .into_iter()
                .map(|value| {
                    let (re, im) = value_as_complex(arena, &value);
                    let (re, im) = radix_types::complex_math::round_pair(re, im, format);
                    Value::Complex(re, im)
                })
                .collect();
            match tensor_value_kind(data, None, shape.clone(), Span::default()) {
                Ok(Value::Tensor(tensor)) => tensor,
                Ok(_) => trap(arena, "tensor lift result carrier"),
                Err(error) => trap(arena, &error.message),
            }
        } else {
            lift_result_tensor(
                arena,
                data,
                dense_kind.unwrap_or_else(|| trap(arena, "device bridge tensor element kind")),
                shape.clone(),
            )
        };
        tensor_handle(state, &tensor)
    })
}

/// IEEE extrema propagate NaN and choose +0 for maximum and -0 for minimum.
pub(super) fn tensor_float_extremum(a: f64, b: f64, maximum: bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        return a + b;
    }
    // Only signed-zero ties can distinguish the two equal operands. Inclusive ordering
    // keeps the left operand exactly when its sign is the preferred zero sign.
    let pick_left = if maximum {
        if a.is_sign_positive() { a >= b } else { a > b }
    } else if a.is_sign_negative() {
        a <= b
    } else {
        a < b
    };
    if pick_left { a } else { b }
}

pub(super) fn lift_values(operand: &LiftOperand, count: usize) -> Vec<Value> {
    match operand {
        LiftOperand::Scalar(value) => vec![value.clone(); count],
        LiftOperand::Tensor { values, .. } => values.clone(),
    }
}

/// One select branch's lane cells: a tensor branch must share the mask's shape and
/// backing length, and a scalar branch broadcasts. A tensor branch's handle joins the
/// collect list, because only the call in progress names it.
fn select_branch(
    arena: &Arena,
    operand: &LiftOperand,
    shape: &[i64],
    count: usize,
    bits: i64,
    extra: &mut Vec<i64>,
) -> Vec<Value> {
    match operand {
        LiftOperand::Tensor {
            shape: branch_shape,
            values,
        } => {
            if branch_shape != shape {
                trap(
                    arena,
                    &format!("tensor select shapes {branch_shape:?} and {shape:?} differ"),
                );
            }
            if values.len() != count {
                trap(arena, "tensor select backing-length mismatch");
            }
            extra.push(bits);
            values.clone()
        }
        LiftOperand::Scalar(value) => vec![value.clone(); count],
    }
}

/// Whether a lift operand carries float values.
fn float_lifted(operand: &LiftOperand) -> bool {
    match operand {
        LiftOperand::Scalar(Value::Float(_)) => true,
        LiftOperand::Scalar(_) => false,
        LiftOperand::Tensor { values, .. } => values
            .first()
            .is_some_and(|value| matches!(value, Value::Float(_))),
    }
}

/// Arithmetic domain chosen for boxed [`tensor_matmul`] accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatmulArithmetic {
    Float,
    Unsigned64,
    Signed,
}

fn matmul_arithmetic(kind: DenseKind, left: &[Value], right: &[Value]) -> MatmulArithmetic {
    let has_float = left
        .first()
        .is_some_and(|value| matches!(value, Value::Float(_)))
        || right
            .first()
            .is_some_and(|value| matches!(value, Value::Float(_)));
    if matches!(kind, DenseKind::F32 | DenseKind::F64) || has_float {
        return MatmulArithmetic::Float;
    }
    if kind == DenseKind::U64 {
        return MatmulArithmetic::Unsigned64;
    }
    MatmulArithmetic::Signed
}

fn value_as_u128(value: &Value) -> Result<u128, &'static str> {
    match value {
        Value::UInt(bits) => Ok(u128::from(*bits)),
        Value::Int(bits) if *bits >= 0 => Ok(u128::try_from(*bits).unwrap_or_default()),
        _ => Err("tensor matmul element type mismatch"),
    }
}

fn checked_u64_mac(acc: u128, factor: u128, rhs: u128) -> Result<u128, &'static str> {
    let overflow = radix_runtime_contract::trap::text::NUMERUS_OVERFLOW;
    let product = factor.checked_mul(rhs).ok_or(overflow)?;
    let next = acc.checked_add(product).ok_or(overflow)?;
    if next > u128::from(u64::MAX) {
        return Err(overflow);
    }
    Ok(next)
}

fn checked_i64_mac(acc: i128, factor: i128, rhs: i128) -> Result<i128, &'static str> {
    let overflow = radix_runtime_contract::trap::text::NUMERUS_OVERFLOW;
    let product = factor.checked_mul(rhs).ok_or(overflow)?;
    let next = acc.checked_add(product).ok_or(overflow)?;
    if !(i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&next) {
        return Err(overflow);
    }
    Ok(next)
}

fn read_matmul_operands(
    arena: &Arena,
    left: i64,
    right: i64,
) -> (Vec<i64>, Vec<i64>, Vec<Value>, Vec<Value>) {
    let (left, right) = with_bridge(arena, |state| {
        (
            lookup_tensor(arena, state, left).borrow().clone(),
            lookup_tensor(arena, state, right).borrow().clone(),
        )
    });
    let l_values =
        super::views::view_logical_values(arena, &left, "tensor matmul layout is invalid");
    let r_values =
        super::views::view_logical_values(arena, &right, "tensor matmul layout is invalid");
    (left.shape.clone(), right.shape.clone(), l_values, r_values)
}

fn matmul_boxed_batches<T: Copy + Default>(
    arena: &Arena,
    plan: &MatmulPlan,
    left: &[T],
    right: &[T],
    mut mac: impl FnMut(T, T, T) -> Result<T, &'static str>,
    mut encode: impl FnMut(T) -> Value,
) -> Vec<Value> {
    let zero = T::default();
    let matrix_cells = plan.matrix_cells();
    let batch_count = usize::try_from(plan.matrices).unwrap_or_default();
    let mut out = Vec::with_capacity(matrix_cells * batch_count);
    let mut cells = vec![zero; matrix_cells];
    for batch in 0..plan.matrices {
        let (left_slice, right_slice) = plan
            .batch_slices(batch, left, right)
            .unwrap_or_else(|message| trap(arena, message));
        cells.fill(zero);
        matmul_batch_into(plan, left_slice, right_slice, &mut cells, &mut mac)
            .unwrap_or_else(|message| trap(arena, message));
        out.extend(cells.iter().copied().map(&mut encode));
    }
    out
}

fn matmul_float_values(
    arena: &Arena,
    plan: &MatmulPlan,
    l_values: &[Value],
    r_values: &[Value],
    kind_code: i64,
) -> Vec<Value> {
    let a: Vec<f64> = l_values
        .iter()
        .map(|value| value_as_float(arena, value))
        .collect();
    let b: Vec<f64> = r_values
        .iter()
        .map(|value| value_as_float(arena, value))
        .collect();
    matmul_boxed_batches(
        arena,
        plan,
        &a,
        &b,
        |acc, factor, rhs| Ok(acc + factor * rhs),
        |value| lift_result_value(arena, kind_code, Some(value), None),
    )
}

fn matmul_u64_values(
    arena: &Arena,
    plan: &MatmulPlan,
    l_values: &[Value],
    r_values: &[Value],
) -> Vec<Value> {
    let a: Vec<u128> = l_values
        .iter()
        .map(|value| value_as_u128(value).unwrap_or_else(|message| trap(arena, message)))
        .collect();
    let b: Vec<u128> = r_values
        .iter()
        .map(|value| value_as_u128(value).unwrap_or_else(|message| trap(arena, message)))
        .collect();
    matmul_boxed_batches(arena, plan, &a, &b, checked_u64_mac, |value| {
        Value::UInt(
            u64::try_from(value).unwrap_or_else(|_| {
                trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
            }),
        )
    })
}

fn matmul_signed_values(
    arena: &Arena,
    plan: &MatmulPlan,
    l_values: &[Value],
    r_values: &[Value],
    kind_code: i64,
) -> Vec<Value> {
    let a: Vec<i128> = l_values
        .iter()
        .map(|value| value_as_int(arena, value))
        .collect();
    let b: Vec<i128> = r_values
        .iter()
        .map(|value| value_as_int(arena, value))
        .collect();
    matmul_boxed_batches(arena, plan, &a, &b, checked_i64_mac, |exact| {
        lift_result_value(arena, kind_code, None, Some(exact))
    })
}

/// Multiply a rank-two-to-four tensor by a compatible tensor or vector in the
/// interpreter's i/k/j accumulation order: (left, right, result kind) -> handle.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; both handles name registry tensors.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_matmul(
    arena: *const Arena,
    left: i64,
    right: i64,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let kind_code = kind;
    // Complex cells have no dense backing: the CF kind codes branch before the dense
    // decode, which has no row for them and would trap. The contraction is plain
    // multiply-accumulate without conjugation, every finished product and sum
    // rounding under the declared component format, as the elementwise lifts do.
    if let Some(format) = complex_kind_format(kind_code) {
        let _roots = operand_roots(arena, &[left, right]);
        let (l_shape, r_shape, l_values, r_values) = read_matmul_operands(arena, left, right);
        return with_bridge(arena, move |state| {
            let plan = matmul_plan(arena, &l_shape, &r_shape);
            let left_values: Vec<(f64, f64)> = l_values
                .iter()
                .map(|value| value_as_complex(arena, value))
                .collect();
            let right_values: Vec<(f64, f64)> = r_values
                .iter()
                .map(|value| value_as_complex(arena, value))
                .collect();
            let data = matmul_boxed_batches(
                arena,
                &plan,
                &left_values,
                &right_values,
                |acc, factor, rhs| {
                    Ok(radix_types::complex_math::add(
                        acc,
                        radix_types::complex_math::mul(factor, rhs, format),
                        format,
                    ))
                },
                |value| Value::Complex(value.0, value.1),
            );
            let shape = plan.output_shape(&l_shape);
            let tensor = match tensor_value_kind(data, None, shape, Span::default()) {
                Ok(Value::Tensor(tensor)) => tensor,
                Ok(_) => trap(arena, "tensor lift result carrier"),
                Err(error) => trap(arena, &error.message),
            };
            collect_if_due(arena, state, &[left, right]);
            tensor_handle(state, &tensor)
        });
    }
    let kind = kind_from_code(arena, kind_code);
    let _roots = operand_roots(arena, &[left, right]);
    if let Some(handle) = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[left, right]);
        dense_float_matmul(arena, state, left, right, kind_code)
    }) {
        return handle;
    }
    let (l_shape, r_shape, l_values, r_values) = read_matmul_operands(arena, left, right);
    with_bridge(arena, move |state| {
        let plan = matmul_plan(arena, &l_shape, &r_shape);
        let data = match matmul_arithmetic(kind, &l_values, &r_values) {
            MatmulArithmetic::Float => {
                matmul_float_values(arena, &plan, &l_values, &r_values, kind_code)
            }
            MatmulArithmetic::Unsigned64 => matmul_u64_values(arena, &plan, &l_values, &r_values),
            MatmulArithmetic::Signed => {
                matmul_signed_values(arena, &plan, &l_values, &r_values, kind_code)
            }
        };
        let shape = plan.output_shape(&l_shape);
        let tensor = lift_result_tensor(arena, data, kind, shape);
        tensor_handle(state, &tensor)
    })
}

fn scaled_weight_value(arena: &Arena, value: &Value) -> f64 {
    match value {
        Value::Float(number) => *number,
        #[expect(
            clippy::cast_precision_loss,
            reason = "weight-to-float conversion follows the validated host scaled-contraction contract"
        )]
        Value::Int(bits) => *bits as f64,
        #[expect(
            clippy::cast_precision_loss,
            reason = "weight-to-float conversion follows the validated host scaled-contraction contract"
        )]
        Value::UInt(bits) => *bits as f64,
        _ => trap(
            arena,
            radix_runtime_contract::scaled_contraction::ERR_SCALED_CONTRACTION_ELEMENT_TYPE,
        ),
    }
}

fn scaled_float_value(arena: &Arena, value: &Value) -> f64 {
    match value {
        Value::Float(number) => *number,
        _ => trap(
            arena,
            radix_runtime_contract::scaled_contraction::ERR_SCALED_CONTRACTION_ELEMENT_TYPE,
        ),
    }
}

/// Fused host block-scaled contraction across the CLIF-JIT device bridge:
/// `(peer, weights, scales, biases, orientation, groups, expected_group_width, result_kind) -> handle`.
///
/// Thin adapter over `radix_runtime_contract::scaled_contraction`: reads each
/// weight/scale/bias/peer element on demand without materializing a `[N, K]`
/// dequantized float buffer, preserves operand rooting, and stores the dense
/// `f32`/`f64` result tensor under its declared kind.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; `peer`, `weights`, `scales`,
/// and nonzero `biases` name live registry tensors.
#[unsafe(no_mangle)]
#[expect(
    clippy::too_many_arguments,
    reason = "C ABI entry point carrying canonical tensor handles and validated contraction metadata"
)]
pub(super) unsafe extern "C" fn tensor_scaled_contraction(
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
    use radix_runtime_contract::scaled_contraction::{
        ERR_SCALED_CONTRACTION_ELEMENT_TYPE, ERR_SCALED_CONTRACTION_ORIENTATION,
        ScaledContractionPlan, ScaledFloatPrecision, ScaledOrientationCode,
        execute_scaled_contraction_into,
    };

    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let orientation = ScaledOrientationCode::from_i64(orientation)
        .unwrap_or_else(|| trap(arena, ERR_SCALED_CONTRACTION_ORIENTATION));
    let (dense_result_kind, precision) = match result_kind {
        code if code == device::DENSE_KIND_F32 => (DenseKind::F32, ScaledFloatPrecision::F32),
        code if code == device::DENSE_KIND_F64 => (DenseKind::F64, ScaledFloatPrecision::F64),
        _ => trap(arena, ERR_SCALED_CONTRACTION_ELEMENT_TYPE),
    };
    let root_buf = [peer, weights, scales, biases];
    let roots = if biases != 0 {
        &root_buf[..]
    } else {
        &root_buf[..3]
    };
    let _roots = operand_roots(arena, roots);
    let (peer_tensor, weights_tensor, scales_tensor, biases_tensor) = with_bridge(arena, |state| {
        let peer_tensor = lookup_tensor(arena, state, peer).borrow().clone();
        let weights_tensor = lookup_tensor(arena, state, weights).borrow().clone();
        let scales_tensor = lookup_tensor(arena, state, scales).borrow().clone();
        let biases_tensor =
            (biases != 0).then(|| lookup_tensor(arena, state, biases).borrow().clone());
        (peer_tensor, weights_tensor, scales_tensor, biases_tensor)
    });
    let plan = ScaledContractionPlan::validate(
        orientation,
        &weights_tensor.shape,
        &scales_tensor.shape,
        biases_tensor.as_ref().map(|bias| bias.shape.as_slice()),
        &peer_tensor.shape,
        groups,
        expected_group_width,
    )
    .unwrap_or_else(|err| trap(arena, err));

    let k_dim = plan.cols;
    let g_dim = plan.groups;
    let peer_cols = if plan.peer_is_vector {
        1
    } else {
        usize::try_from(peer_tensor.shape[1]).unwrap_or_default()
    };
    let mut out = vec![0.0_f64; plan.out_len];
    let bias_reader = biases_tensor.as_ref().map(|bias_tensor| {
        move |n: usize, g: usize| {
            let idx = n.checked_mul(g_dim)?.checked_add(g)?;
            let value = super::views::view_logical_value(
                arena,
                bias_tensor,
                idx,
                "scaled contraction bias layout is invalid",
            );
            Some(scaled_float_value(arena, &value))
        }
    });
    execute_scaled_contraction_into(
        &plan,
        precision,
        &mut out,
        |n, k| {
            let idx = n.checked_mul(k_dim)?.checked_add(k)?;
            let value = super::views::view_logical_value(
                arena,
                &weights_tensor,
                idx,
                "scaled contraction weight layout is invalid",
            );
            Some(scaled_weight_value(arena, &value))
        },
        |n, g| {
            let idx = n.checked_mul(g_dim)?.checked_add(g)?;
            let value = super::views::view_logical_value(
                arena,
                &scales_tensor,
                idx,
                "scaled contraction scale layout is invalid",
            );
            Some(scaled_float_value(arena, &value))
        },
        bias_reader,
        |row, col| {
            let idx = if plan.peer_is_vector {
                row
            } else {
                row.checked_mul(peer_cols)?.checked_add(col)?
            };
            let value = super::views::view_logical_value(
                arena,
                &peer_tensor,
                idx,
                "scaled contraction peer layout is invalid",
            );
            Some(scaled_float_value(arena, &value))
        },
    )
    .unwrap_or_else(|err| trap(arena, err));

    let storage = match dense_result_kind {
        DenseKind::F32 => DenseStorage::F32(out.into_iter().map(narrow_f64).collect()),
        DenseKind::F64 => DenseStorage::F64(out),
        _ => trap(arena, ERR_SCALED_CONTRACTION_ELEMENT_TYPE),
    };
    let shape = plan.output_shape();
    let tensor = TensorValue::try_contiguous_typed(storage, shape)
        .unwrap_or_else(|| trap(arena, "scaled contraction result layout is invalid"));
    with_bridge(arena, |state| {
        collect_if_due(arena, state, roots);
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

#[cfg(test)]
#[path = "clif_device_lift_test.rs"]
mod clif_device_lift_test;

//! Whole-row tensor operations for the JIT bridge. These operate on logical cells directly;
//! they do not invoke the MIR interpreter or dispatch extra kernels.

use super::tensor_indexed::{indexed_gather, indexed_scatter};
use super::{
    Arena, DenseKind, Span, Value, collect_if_due, device, lookup_tensor, tensor_handle,
    tensor_value_kind, trap, with_bridge,
};

#[allow(clippy::cast_precision_loss)]
fn number(arena: &Arena, value: &Value) -> f64 {
    match value {
        Value::Float(value) => *value,
        Value::Int(value) => *value as f64,
        Value::UInt(value) => *value as f64,
        _ => trap(arena, "tensor row element type mismatch"),
    }
}

/// Stable softmax, preserving the runner's f64 accumulation order and IEEE behavior.
fn softmax(arena: &Arena, row: &mut [Value]) {
    let maximum = row.iter().fold(f64::NEG_INFINITY, |maximum, value| {
        maximum.max(number(arena, value))
    });
    let mut sum = 0.0;
    for value in row.iter_mut() {
        let exp = (number(arena, value) - maximum).exp();
        sum += exp;
        *value = Value::Float(exp);
    }
    for value in row {
        if let Value::Float(probability) = value {
            *probability /= sum;
        }
    }
}

/// Sum one axis of a rank-two floating tensor, retaining the result element kind.
#[allow(clippy::cast_precision_loss)]
fn sum_axis(
    arena: &Arena,
    state: &mut super::BridgeState,
    shape: &[i64],
    values: Vec<Value>,
    source_kind: Option<DenseKind>,
    axis: i64,
    result_kind: i64,
) -> i64 {
    if !matches!(source_kind, None | Some(DenseKind::F32 | DenseKind::F64)) {
        trap(arena, "tensor sum_axis requires f32 or f64 elements");
    }
    let result_kind = match result_kind {
        device::DENSE_KIND_F32 => DenseKind::F32,
        device::DENSE_KIND_F64 => DenseKind::F64,
        _ => trap(arena, "tensor sum_axis result requires f32 or f64 elements"),
    };
    let [rows, columns] = shape else {
        trap(arena, "tensor sum_axis requires a rank-2 tensor");
    };
    let rows = usize::try_from(*rows).unwrap_or_else(|_| trap(arena, "tensor sum_axis shape"));
    let columns =
        usize::try_from(*columns).unwrap_or_else(|_| trap(arena, "tensor sum_axis shape"));
    if rows.checked_mul(columns) != Some(values.len()) {
        trap(arena, "tensor sum_axis layout is invalid");
    }
    let (result, output_shape) = match axis {
        0 => {
            let mut result = Vec::with_capacity(columns);
            for column in 0..columns {
                let mut sum = 0.0;
                for row in 0..rows {
                    sum += number(arena, &values[row * columns + column]);
                }
                result.push(Value::Float(sum));
            }
            (result, vec![i64::try_from(columns).unwrap_or(i64::MAX)])
        }
        1 => {
            let mut result = Vec::with_capacity(rows);
            for row in 0..rows {
                let start = row * columns;
                let mut sum = 0.0;
                for value in &values[start..start + columns] {
                    sum += number(arena, value);
                }
                result.push(Value::Float(sum));
            }
            (result, vec![i64::try_from(rows).unwrap_or(i64::MAX)])
        }
        _ => trap(arena, "tensor sum_axis axis out of range"),
    };
    match tensor_value_kind(result, Some(result_kind), output_shape, Span::default()) {
        Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
        Ok(_) => trap(arena, "tensor sum_axis result carrier"),
        Err(error) => trap(arena, &error.message),
    }
}

struct OperandRoots<'a> {
    arena: &'a Arena,
    base: *mut i64,
}

impl Drop for OperandRoots<'_> {
    fn drop(&mut self) {
        with_bridge(self.arena, |state| state.roots.leave(self.base));
    }
}

/// # Safety
/// `arena` is live and nonzero tensor handles belong to the installed bridge.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(super) unsafe extern "C" fn tensor_rows(
    arena: *const Arena,
    handle: i64,
    operation: i64,
    axis: i64,
    epsilon: f64,
    gamma: i64,
    beta: i64,
) -> i64 {
    // SAFETY: the generated caller supplies its live root arena.
    let arena = unsafe { &*arena };
    let roots: &[i64] = match operation {
        2 | 3 | 11 => &[handle, gamma, beta],
        4 | 6 | 7 | 8 | 10 => &[handle, gamma],
        _ => &[handle],
    };
    let _roots = with_bridge(arena, |state| {
        let base = state
            .roots
            .enter(roots.len())
            .unwrap_or_else(|| trap(arena, "device bridge frame stack"));
        // SAFETY: the new frame contains exactly roots.len() writable words.
        unsafe { std::ptr::copy_nonoverlapping(roots.as_ptr(), base, roots.len()) };
        OperandRoots { arena, base }
    });
    let source = with_bridge(arena, |state| {
        collect_if_due(arena, state, roots);
        lookup_tensor(arena, state, handle).borrow().clone()
    });
    let shape = source.shape.clone();
    let kind: Option<DenseKind> = source.data.kind();
    let mut values =
        super::views::view_logical_values(arena, &source, "tensor row layout is invalid");
    let read_peer = |handle| {
        let tensor = with_bridge(arena, |state| {
            lookup_tensor(arena, state, handle).borrow().clone()
        });
        (
            tensor.shape.clone(),
            super::views::view_logical_values(arena, &tensor, "tensor row peer layout is invalid"),
        )
    };
    let gamma_values = if matches!(operation, 2 | 3 | 4 | 6 | 7 | 8 | 10 | 11) && gamma != 0 {
        Some(read_peer(gamma))
    } else {
        None
    };
    let beta_values = if matches!(operation, 2 | 3 | 11) && beta != 0 {
        Some(read_peer(beta))
    } else {
        None
    };
    with_bridge(arena, |state| {
        if operation == 9 {
            return sum_axis(arena, state, &shape, values, kind, axis, beta);
        }
        // These take their own shapes (a norm over an empty tensor is zero; a gather may select
        // no rows), so they run before the positive-dimension requirement of the row operations.
        match operation {
            5 => return norm(arena, &values),
            6 => {
                return gather(
                    arena,
                    state,
                    &shape,
                    &values,
                    kind,
                    gamma_values
                        .as_ref()
                        .unwrap_or_else(|| trap(arena, "tensor gather ids missing")),
                );
            }
            10 => {
                return indexed_gather(
                    arena,
                    state,
                    &shape,
                    &values,
                    kind,
                    axis,
                    gamma_values
                        .as_ref()
                        .unwrap_or_else(|| trap(arena, "tensor gather ids missing")),
                );
            }
            11 => {
                return indexed_scatter(
                    arena,
                    state,
                    &shape,
                    values,
                    kind,
                    axis,
                    epsilon,
                    gamma_values
                        .as_ref()
                        .unwrap_or_else(|| trap(arena, "tensor gather ids missing")),
                    beta_values
                        .as_ref()
                        .unwrap_or_else(|| trap(arena, "tensor scatter updates missing")),
                );
            }
            7 | 8 => {
                return rope(
                    arena,
                    state,
                    (&shape, &values, kind),
                    operation == 8,
                    axis,
                    gamma_values
                        .as_ref()
                        .unwrap_or_else(|| trap(arena, "tensor rope table missing")),
                );
            }
            _ => {}
        }
        if shape.is_empty() || shape.iter().any(|extent| *extent <= 0) {
            trap(arena, "tensor row operation requires positive dimensions");
        }
        let columns = usize::try_from(shape[shape.len() - 1])
            .unwrap_or_else(|_| trap(arena, "tensor row extent is invalid"));
        let rows = values.len() / columns;
        // The logical read already owns an independent buffer. Reuse it for results,
        // leaving the source and its aliases untouched and avoiding a second full buffer.
        match operation {
            0 | 1 => {
                if operation == 1 && !(2..=4).contains(&shape.len()) {
                    trap(
                        arena,
                        "tensor causal masked softmax requires a rank-2 to rank-4 tensor",
                    );
                }
                let matrix_rows = if operation == 1 {
                    usize::try_from(shape[shape.len() - 2])
                        .unwrap_or_else(|_| trap(arena, "tensor row extent is invalid"))
                } else {
                    rows
                };
                for (index, row) in values.chunks_exact_mut(columns).enumerate() {
                    let visible = if operation == 1 {
                        (index % matrix_rows + 1).min(columns)
                    } else {
                        columns
                    };
                    softmax(arena, &mut row[..visible]);
                    row[visible..].fill(Value::Float(0.0));
                }
            }
            2 | 3 => {
                if shape.len() > 2 || usize::try_from(axis).ok() != Some(shape.len() - 1) {
                    trap(
                        arena,
                        "tensor normalization requires a rank-1 or rank-2 last axis",
                    );
                }
                let affine = |peer: Option<(Vec<i64>, Vec<Value>)>| {
                    let (peer_shape, values) = peer?;
                    if peer_shape != [shape[shape.len() - 1]] {
                        trap(arena, "tensor normalization affine shape mismatch");
                    }
                    Some(values)
                };
                let gamma = affine(gamma_values);
                let beta = affine(beta_values);
                if operation == 2 && gamma.is_none() {
                    trap(arena, "tensor rms_norm requires gamma");
                }
                for row in values.chunks_exact_mut(columns) {
                    let mean = if operation == 3 {
                        row.iter().map(|value| number(arena, value)).sum::<f64>() / columns as f64
                    } else {
                        0.0
                    };
                    let mut squares = 0.0;
                    for value in row.iter() {
                        let centered = number(arena, value) - mean;
                        squares += centered * centered;
                    }
                    // RMS deliberately rounds the mean and inverse root in binary32.
                    let scale = if operation == 2 {
                        f64::from(
                            1.0_f32 / ((squares / columns as f64) as f32 + epsilon as f32).sqrt(),
                        )
                    } else {
                        1.0 / (squares / columns as f64 + epsilon).sqrt()
                    };
                    for (column, value) in row.iter_mut().enumerate() {
                        let mut normalized = (number(arena, value) - mean) * scale;
                        if let Some(gamma) = &gamma {
                            normalized *= number(arena, &gamma[column]);
                        }
                        if let Some(beta) = &beta {
                            normalized += number(arena, &beta[column]);
                        }
                        *value = Value::Float(normalized);
                    }
                }
            }
            4 => {
                if shape.len() > 2 {
                    trap(
                        arena,
                        "tensor crux_entropia requires rank-1 or rank-2 tensor",
                    );
                }
                let (target_shape, targets) =
                    gamma_values.unwrap_or_else(|| trap(arena, "tensor row peer missing"));
                if target_shape != shape {
                    trap(arena, "tensor crux_entropia shape mismatch");
                }
                let mut loss = 0.0;
                let mut unscaled = 0.0_f64;
                for (row, targets) in values
                    .chunks_exact(columns)
                    .zip(targets.chunks_exact(columns))
                {
                    let max = row
                        .iter()
                        .map(|value| number(arena, value))
                        .fold(f64::NEG_INFINITY, f64::max);
                    // Exclude one maximum so log1p retains tiny nonmaximum tails.
                    let mut skipped_max = false;
                    let tail = row.iter().fold(0.0, |sum, value| {
                        let value = number(arena, value);
                        if max.is_finite() && !skipped_max && value == max {
                            skipped_max = true;
                            sum
                        } else {
                            sum + (value - max).exp()
                        }
                    });
                    let log_sum = tail.ln_1p();
                    for (logit, target) in row.iter().zip(targets) {
                        let target = number(arena, target);
                        if target != 0.0 {
                            let value = number(arena, logit);
                            let batch = rows as f64;
                            let distance = max - value;
                            if distance.is_infinite() {
                                loss += target * (max / batch) - target * (value / batch)
                                    + target * (log_sum / batch);
                            } else {
                                // Preserve subnormal means without overflowing
                                // the unscaled intermediate reduction.
                                for term in [target * distance, target * log_sum] {
                                    if (unscaled + term).is_infinite() && term.is_finite() {
                                        loss += unscaled / batch;
                                        unscaled = 0.0;
                                    }
                                    unscaled += term;
                                }
                            }
                        }
                    }
                }
                loss += unscaled / rows as f64;
                return i64::from_ne_bytes(loss.to_bits().to_ne_bytes());
            }
            _ => trap(arena, "tensor row operation code"),
        }
        match tensor_value_kind(values, kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor row result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// The Euclidean norm of every logical cell, accumulated in binary64, as its bits.
fn norm(arena: &Arena, values: &[Value]) -> i64 {
    let mut sum = 0.0;
    for value in values {
        let cell = number(arena, value);
        sum += cell * cell;
    }
    i64::from_ne_bytes(sum.sqrt().to_bits().to_ne_bytes())
}

/// Copy the rows of a rank-two table named by a rank-one integer id tensor, in id order.
fn gather(
    arena: &Arena,
    state: &mut super::BridgeState,
    shape: &[i64],
    table: &[Value],
    kind: Option<DenseKind>,
    (ids_shape, id_values): &(Vec<i64>, Vec<Value>),
) -> i64 {
    if shape.len() != 2 {
        trap(arena, "tensor gather requires a rank-2 table receiver");
    }
    let rows = shape[0];
    let columns = usize::try_from(shape[1]).unwrap_or(0);
    if ids_shape.len() != 1 {
        trap(arena, "tensor gather ids must be a rank-1 tensor");
    }
    let mut output = Vec::with_capacity(id_values.len() * columns);
    for value in id_values {
        let Value::Int(id) = value else {
            trap(
                arena,
                &radix_runtime_contract::trap::text::tensor_gather_non_integer(&format!(
                    "{value:?}"
                )),
            );
        };
        let row = usize::try_from(*id)
            .ok()
            .filter(|_| *id < rows)
            .unwrap_or_else(|| {
                trap(
                    arena,
                    &format!("tensor gather id {id} is out of range for table rows {rows}"),
                )
            });
        output.extend(table[row * columns..(row + 1) * columns].iter().cloned());
    }
    let result_shape = vec![
        i64::try_from(id_values.len()).unwrap_or_else(|_| trap(arena, "tensor gather overflow")),
        shape[1],
    ];
    result_handle(arena, state, output, kind, result_shape)
}

/// Rotate the leading `dim` cells of every row of a rank-one or rank-two tensor by the angles a
/// `[rows, dim / 2, 3]` table stores as (angle, cosine, sine). Consecutive pairs rotate for the
/// norm form, half-split pairs for the half form; cells past `dim` pass through.
fn rope(
    arena: &Arena,
    state: &mut super::BridgeState,
    (shape, values, kind): (&[i64], &[Value], Option<DenseKind>),
    half_split: bool,
    dim: i64,
    (table_shape, entries): &(Vec<i64>, Vec<Value>),
) -> i64 {
    if shape.is_empty() || shape.len() > 2 {
        trap(arena, "tensor rope requires rank 1 or 2");
    }
    let last = usize::try_from(shape[shape.len() - 1]).unwrap_or(0);
    let width = usize::try_from(dim)
        .ok()
        .filter(|width| *width > 0 && width % 2 == 0 && *width <= last);
    let Some(width) = width else {
        trap(
            arena,
            &format!("tensor rope dim {dim} must be even and within the last-axis extent {last}"),
        );
    };
    if values.is_empty() {
        trap(arena, "tensor rope requires non-empty tensor");
    }
    let batch = values.len() / last;
    let half = width / 2;
    let expected = vec![
        i64::try_from(batch).unwrap_or(0),
        i64::try_from(half).unwrap_or(0),
        3,
    ];
    if *table_shape != expected {
        trap(
            arena,
            &format!(
                "tensor rope table shape {:?} must be {expected:?}",
                table_shape
            ),
        );
    }
    let mut output: Vec<Value> = values.to_vec();
    for row in 0..batch {
        let base = row * last;
        for k in 0..half {
            let entry = (row * half + k) * 3;
            let cosine = number(arena, &entries[entry + 1]);
            let sine = number(arena, &entries[entry + 2]);
            let (first, second) = if half_split {
                (base + k, base + k + half)
            } else {
                (base + 2 * k, base + 2 * k + 1)
            };
            let x0 = number(arena, &output[first]);
            let x1 = number(arena, &output[second]);
            output[first] = Value::Float(x0 * cosine - x1 * sine);
            output[second] = Value::Float(x0 * sine + x1 * cosine);
        }
    }
    result_handle(arena, state, output, kind, shape.to_vec())
}

/// Register a result tensor of the source's dense kind.
pub(super) fn result_handle(
    arena: &Arena,
    state: &mut super::BridgeState,
    values: Vec<Value>,
    kind: Option<DenseKind>,
    shape: Vec<i64>,
) -> i64 {
    match tensor_value_kind(values, kind, shape, Span::default()) {
        Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
        Ok(_) => trap(arena, "tensor row result carrier"),
        Err(error) => trap(arena, &error.message),
    }
}

//! Whole-row tensor operations for the JIT bridge. These operate on logical cells directly;
//! they do not invoke the MIR interpreter or dispatch extra kernels.

use super::{
    Arena, DenseKind, Span, Value, collect_if_due, lookup_tensor, tensor_handle, tensor_value_kind,
    trap, with_bridge,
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
fn softmax(arena: &Arena, row: &[Value]) -> Vec<f64> {
    let maximum = row.iter().fold(f64::NEG_INFINITY, |maximum, value| {
        maximum.max(number(arena, value))
    });
    let mut sum = 0.0;
    let mut output = Vec::with_capacity(row.len());
    for value in row {
        let exp = (number(arena, value) - maximum).exp();
        sum += exp;
        output.push(exp);
    }
    for value in &mut output {
        *value /= sum;
    }
    output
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
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle, gamma, beta]);
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let shape = source.shape.clone();
        let kind: Option<DenseKind> = source.data.kind();
        let values = source
            .logical_values()
            .unwrap_or_else(|| trap(arena, "tensor row layout is invalid"));
        drop(source);
        if shape.is_empty() || shape.iter().any(|extent| *extent <= 0) {
            trap(arena, "tensor row operation requires positive dimensions");
        }
        let columns = usize::try_from(shape[shape.len() - 1])
            .unwrap_or_else(|_| trap(arena, "tensor row extent is invalid"));
        let rows = values.len() / columns;
        let peer = |handle| {
            let tensor = lookup_tensor(arena, state, handle);
            let tensor = tensor.borrow();
            let values = tensor
                .logical_values()
                .unwrap_or_else(|| trap(arena, "tensor row peer layout is invalid"));
            (tensor.shape.clone(), values)
        };
        let mut output = Vec::with_capacity(values.len());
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
                for (index, row) in values.chunks_exact(columns).enumerate() {
                    let visible = if operation == 1 {
                        (index % matrix_rows + 1).min(columns)
                    } else {
                        columns
                    };
                    output.extend(
                        softmax(arena, &row[..visible])
                            .into_iter()
                            .map(Value::Float),
                    );
                    output.extend((visible..columns).map(|_| Value::Float(0.0)));
                }
            }
            2 | 3 => {
                if shape.len() > 2 || usize::try_from(axis).ok() != Some(shape.len() - 1) {
                    trap(
                        arena,
                        "tensor normalization requires a rank-1 or rank-2 last axis",
                    );
                }
                let affine = |handle| {
                    if handle == 0 {
                        return None;
                    }
                    let (peer_shape, values) = peer(handle);
                    if peer_shape != [shape[shape.len() - 1]] {
                        trap(arena, "tensor normalization affine shape mismatch");
                    }
                    Some(values)
                };
                let gamma = affine(gamma);
                let beta = affine(beta);
                if operation == 2 && gamma.is_none() {
                    trap(arena, "tensor rms_norm requires gamma");
                }
                for row in values.chunks_exact(columns) {
                    let mean = if operation == 3 {
                        row.iter().map(|value| number(arena, value)).sum::<f64>() / columns as f64
                    } else {
                        0.0
                    };
                    let mut squares = 0.0;
                    for value in row {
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
                    for (column, value) in row.iter().enumerate() {
                        let mut normalized = (number(arena, value) - mean) * scale;
                        if let Some(gamma) = &gamma {
                            normalized *= number(arena, &gamma[column]);
                        }
                        if let Some(beta) = &beta {
                            normalized += number(arena, &beta[column]);
                        }
                        output.push(Value::Float(normalized));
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
                let (target_shape, targets) = peer(gamma);
                if target_shape != shape {
                    trap(arena, "tensor crux_entropia shape mismatch");
                }
                let mut loss = 0.0;
                for (row, targets) in values
                    .chunks_exact(columns)
                    .zip(targets.chunks_exact(columns))
                {
                    let probabilities = softmax(arena, row);
                    let mut row_loss = 0.0;
                    for (probability, target) in probabilities.into_iter().zip(targets) {
                        row_loss -= number(arena, target) * (probability + 1e-7).ln();
                    }
                    loss += row_loss;
                }
                return i64::from_ne_bytes((loss / rows as f64).to_bits().to_ne_bytes());
            }
            _ => trap(arena, "tensor row operation code"),
        }
        match tensor_value_kind(output, kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor row result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

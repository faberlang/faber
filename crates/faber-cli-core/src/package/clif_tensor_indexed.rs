//! Indexed gather and scatter operations for the JIT tensor bridge.

use super::tensor_rows::result_handle;
use super::{Arena, DenseKind, Span, Value, trap};
use radix_mir_values::RunnerError;
use radix_mir_values::value::{
    ieee_maximum, ieee_minimum, uint_width_checked_add, uint_width_checked_mul, width_checked_add,
    width_checked_mul,
};
use radix_types::NumericWidth;

/// Validate the axis and id cells of an indexed row operation, mirroring the runner's
/// indexed-inputs checks, and return the axis with the resolved index lanes.
fn indexed_axis_and_ids(
    arena: &Arena,
    shape: &[i64],
    axis: i64,
    ids_shape: &[i64],
    id_values: &[Value],
) -> (usize, Vec<usize>) {
    let axis = usize::try_from(axis)
        .ok()
        .filter(|&axis| axis < shape.len())
        .unwrap_or_else(|| trap(arena, "tensor indexed axis out of range"));
    if ids_shape.len() != 1 {
        trap(arena, "tensor gather ids must be a rank-1 tensor");
    }
    let extent = shape[axis];
    let indices = id_values
        .iter()
        .map(|value| {
            let (index, id) = match value {
                Value::Int(id) => (usize::try_from(*id).ok(), id.to_string()),
                Value::UInt(id) => (usize::try_from(*id).ok(), id.to_string()),
                _ => trap(
                    arena,
                    &radix_runtime_contract::trap::text::tensor_gather_non_integer(&format!(
                        "{value:?}"
                    )),
                ),
            };
            index
                .filter(|index| (*index as i128) < i128::from(extent))
                .unwrap_or_else(|| {
                    trap(
                        arena,
                        &format!("tensor gather id {id} is out of range for table rows {extent}"),
                    )
                })
        })
        .collect();
    (axis, indices)
}

/// Product of one shape slice as a checked `usize`, or `None` on overflow or a bad extent.
fn extent_product(extents: &[i64]) -> Option<usize> {
    extents.iter().try_fold(1_usize, |total, extent| {
        usize::try_from(*extent)
            .ok()
            .and_then(|extent| total.checked_mul(extent))
    })
}

fn gather_shape_invalid(arena: &Arena) -> ! {
    trap(arena, "tensor gather invalid table shape")
}

fn scatter_shape_invalid(arena: &Arena) -> ! {
    trap(arena, "tensor scatter-add invalid shape")
}

/// Copy the slices a rank-one i32/u32 id tensor selects along any static axis, in id order.
pub(super) fn indexed_gather(
    arena: &Arena,
    state: &mut super::BridgeState,
    shape: &[i64],
    table: &[Value],
    kind: Option<DenseKind>,
    axis: i64,
    (ids_shape, id_values): &(Vec<i64>, Vec<Value>),
) -> i64 {
    let (axis, indices) = indexed_axis_and_ids(arena, shape, axis, ids_shape, id_values);
    let extent = usize::try_from(shape[axis]).unwrap_or_else(|_| gather_shape_invalid(arena));
    let outer = extent_product(&shape[..axis]).unwrap_or_else(|| gather_shape_invalid(arena));
    let inner = extent_product(&shape[axis + 1..]).unwrap_or_else(|| gather_shape_invalid(arena));
    let count = outer
        .checked_mul(indices.len())
        .and_then(|count| count.checked_mul(inner))
        .unwrap_or_else(|| gather_shape_invalid(arena));
    if outer
        .checked_mul(extent)
        .and_then(|total| total.checked_mul(inner))
        != Some(table.len())
    {
        gather_shape_invalid(arena);
    }
    let mut output = Vec::with_capacity(count);
    for prefix in 0..outer {
        for &index in &indices {
            let start = (prefix * extent + index) * inner;
            output.extend_from_slice(&table[start..start + inner]);
        }
    }
    let mut result_shape = shape.to_vec();
    result_shape[axis] =
        i64::try_from(indices.len()).unwrap_or_else(|_| gather_shape_invalid(arena));
    result_handle(arena, state, output, kind, result_shape)
}

/// One indexed scatter reduction policy, as packed in the floating slot.
const SCATTER_OVERWRITE: i64 = 0;

/// Combine one scatter cell under a policy, mirroring the runner's numeric pair rules: checked
/// integer arithmetic at the destination's backing width, IEEE extrema and f64 arithmetic for
/// floats, and a fail-closed refusal for cells that are not numeric.
fn scatter_combine(
    arena: &Arena,
    policy: i64,
    width: Option<NumericWidth>,
    current: &Value,
    update: &Value,
) -> Value {
    if policy == SCATTER_OVERWRITE {
        return update.clone();
    }
    let width = width.unwrap_or_else(|| trap(arena, "tensor numeric element type mismatch"));
    match (current, update) {
        (Value::Int(a), Value::Int(b)) => Value::Int(match policy {
            1 => checked(arena, width_checked_add(*a, *b, width, Span::default())),
            2 => checked(arena, width_checked_mul(*a, *b, width, Span::default())),
            3 => (*a).max(*b),
            _ => (*a).min(*b),
        }),
        (Value::UInt(a), Value::UInt(b)) => Value::UInt(match policy {
            1 => checked(
                arena,
                uint_width_checked_add(*a, *b, width, Span::default()),
            ),
            2 => checked(
                arena,
                uint_width_checked_mul(*a, *b, width, Span::default()),
            ),
            3 => (*a).max(*b),
            _ => (*a).min(*b),
        }),
        _ => {
            let cell = |value: &Value| match value {
                Value::Int(value) => *value as f64,
                Value::UInt(value) => *value as f64,
                Value::Float(value) => *value,
                _ => trap(arena, "tensor numeric element type mismatch"),
            };
            let (a, b) = (cell(current), cell(update));
            Value::Float(match policy {
                1 => a + b,
                2 => a * b,
                3 => ieee_maximum(a, b),
                _ => ieee_minimum(a, b),
            })
        }
    }
}

fn checked<T>(arena: &Arena, result: Result<T, RunnerError>) -> T {
    result.unwrap_or_else(|error| trap(arena, &error.message))
}

/// The destination's arithmetic width, or `None` for boolean, packed and boxed backings, which
/// carry no scalar width to check against.
fn scatter_width(kind: Option<DenseKind>) -> Option<NumericWidth> {
    match kind {
        Some(DenseKind::F16) => Some(NumericWidth::F16),
        Some(DenseKind::BF16) => Some(NumericWidth::BF16),
        Some(DenseKind::F32) => Some(NumericWidth::F32),
        Some(DenseKind::F64) => Some(NumericWidth::F64),
        Some(DenseKind::I32) => Some(NumericWidth::I32),
        Some(DenseKind::I64) => Some(NumericWidth::I64),
        Some(DenseKind::U8) => Some(NumericWidth::U8),
        Some(DenseKind::U32) => Some(NumericWidth::U32),
        Some(DenseKind::U64) => Some(NumericWidth::U64),
        _ => None,
    }
}

/// Combine the update slices a rank-one i32/u32 id tensor names into a destination along any
/// static axis, under the packed policy. Repeated ids resolve in logical lane order, so an
/// overwrite keeps the last lane's update and the reductions accumulate in lane order.
pub(super) fn indexed_scatter(
    arena: &Arena,
    state: &mut super::BridgeState,
    shape: &[i64],
    mut destination: Vec<Value>,
    kind: Option<DenseKind>,
    axis: i64,
    policy: f64,
    (ids_shape, id_values): &(Vec<i64>, Vec<Value>),
    (updates_shape, update_values): &(Vec<i64>, Vec<Value>),
) -> i64 {
    let (axis, indices) = indexed_axis_and_ids(arena, shape, axis, ids_shape, id_values);
    let policy = policy as i64;
    if !(0..=4).contains(&policy) {
        trap(arena, "tensor indexed scatter policy");
    }
    let extent = usize::try_from(shape[axis]).unwrap_or_else(|_| scatter_shape_invalid(arena));
    let outer = extent_product(&shape[..axis]).unwrap_or_else(|| scatter_shape_invalid(arena));
    let inner = extent_product(&shape[axis + 1..]).unwrap_or_else(|| scatter_shape_invalid(arena));
    let lanes = indices.len();
    let output_len = outer
        .checked_mul(extent)
        .and_then(|total| total.checked_mul(inner))
        .unwrap_or_else(|| scatter_shape_invalid(arena));
    let updates_len = outer
        .checked_mul(lanes)
        .and_then(|total| total.checked_mul(inner))
        .unwrap_or_else(|| scatter_shape_invalid(arena));
    let mut expected = shape.to_vec();
    expected[axis] = i64::try_from(lanes).unwrap_or_else(|_| scatter_shape_invalid(arena));
    if *updates_shape != expected
        || destination.len() != output_len
        || update_values.len() != updates_len
        || indices.iter().any(|&index| index >= extent)
    {
        scatter_shape_invalid(arena);
    }
    let width = scatter_width(kind);
    for prefix in 0..outer {
        for (lane, &index) in indices.iter().enumerate() {
            let source = (prefix * lanes + lane) * inner;
            let target = (prefix * extent + index) * inner;
            for column in 0..inner {
                destination[target + column] = scatter_combine(
                    arena,
                    policy,
                    width,
                    &destination[target + column],
                    &update_values[source + column],
                );
            }
        }
    }
    result_handle(arena, state, destination, kind, shape.to_vec())
}

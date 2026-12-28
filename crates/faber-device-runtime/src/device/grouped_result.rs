//! Reconstruct optional grouped coordinates from decoded device result cells.

use radix_mir_values::Value;
use radix_mir_values::value::TensorValue;

/// Invalid grouped-result shape or device output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum GroupedResultError {
    InvalidShape,
    LengthMismatch,
    InvalidPresence { index: usize, value: u32 },
    InvalidCoordinate { index: usize },
}

/// Reconstruct one optional coordinate per group in the declared row-major shape.
///
/// Payload cells for absent groups are never inspected; their device contents may
/// be unwritten. Present coordinates retain their signed or unsigned value carrier.
pub(super) fn reconstruct_grouped_coordinates(
    shape: &[i64],
    coordinates: &[Value],
    presence: &[u32],
) -> Result<TensorValue, GroupedResultError> {
    let len = shape
        .iter()
        .try_fold(1_usize, |product, extent| {
            usize::try_from(*extent)
                .ok()
                .and_then(|n| product.checked_mul(n))
        })
        .ok_or(GroupedResultError::InvalidShape)?;
    if coordinates.len() != len || presence.len() != len {
        return Err(GroupedResultError::LengthMismatch);
    }
    let mut cells = Vec::with_capacity(len);
    for (index, (&seen, coordinate)) in presence.iter().zip(coordinates).enumerate() {
        match seen {
            0 => cells.push(Value::Nil),
            1 if matches!(coordinate, Value::Int(_) | Value::UInt(_)) => {
                cells.push(coordinate.clone())
            }
            1 => return Err(GroupedResultError::InvalidCoordinate { index }),
            value => return Err(GroupedResultError::InvalidPresence { index, value }),
        }
    }
    let mut tensor = TensorValue::try_contiguous(cells, shape.to_vec())
        .ok_or(GroupedResultError::InvalidShape)?;
    tensor.optional_elements = true;
    Ok(tensor)
}

#[cfg(test)]
#[path = "grouped_result_test.rs"]
mod tests;

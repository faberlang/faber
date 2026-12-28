use super::*;

#[test]
fn reconstructs_optional_coordinates_in_shape_and_preserves_carriers() {
    let tensor = reconstruct_grouped_coordinates(
        &[2, 2],
        &[
            Value::Int(-2),
            Value::Bool(false),
            Value::UInt(u64::MAX),
            Value::Int(7),
        ],
        &[1, 0, 1, 1],
    )
    .expect("grouped result");
    assert_eq!(tensor.shape, vec![2, 2]);
    assert_eq!(
        tensor.logical_values(),
        Some(vec![
            Value::Int(-2),
            Value::Nil,
            Value::UInt(u64::MAX),
            Value::Int(7)
        ])
    );
}

#[test]
fn handles_empty_domains_and_rank_zero() {
    let empty = reconstruct_grouped_coordinates(&[2, 0], &[], &[]).expect("empty tensor");
    assert_eq!(empty.shape, vec![2, 0]);
    assert_eq!(empty.logical_values(), Some(vec![]));
    let scalar = reconstruct_grouped_coordinates(&[], &[Value::UInt(3)], &[1]).expect("rank zero");
    assert_eq!(scalar.logical_values(), Some(vec![Value::UInt(3)]));
}

#[test]
fn refuses_malformed_shape_lengths_flags_and_present_payloads() {
    assert!(matches!(
        reconstruct_grouped_coordinates(&[-1], &[], &[]),
        Err(GroupedResultError::InvalidShape)
    ));
    assert!(matches!(
        reconstruct_grouped_coordinates(&[i64::MAX, 3], &[], &[]),
        Err(GroupedResultError::InvalidShape)
    ));
    assert!(matches!(
        reconstruct_grouped_coordinates(&[0, i64::MAX, 2], &[], &[]),
        Err(GroupedResultError::InvalidShape)
    ));
    assert!(matches!(
        reconstruct_grouped_coordinates(&[2], &[Value::Int(1)], &[1, 0]),
        Err(GroupedResultError::LengthMismatch)
    ));
    assert!(matches!(
        reconstruct_grouped_coordinates(&[1], &[Value::Int(1)], &[]),
        Err(GroupedResultError::LengthMismatch)
    ));
    assert!(matches!(
        reconstruct_grouped_coordinates(&[1], &[Value::Int(1)], &[2]),
        Err(GroupedResultError::InvalidPresence { index: 0, value: 2 })
    ));
    assert!(matches!(
        reconstruct_grouped_coordinates(&[1], &[Value::Bool(true)], &[1]),
        Err(GroupedResultError::InvalidCoordinate { index: 0 })
    ));
}

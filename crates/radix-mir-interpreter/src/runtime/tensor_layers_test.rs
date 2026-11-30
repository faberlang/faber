use super::{NumericWidth, Span, Value, gather_axis_values, scatter_add_axis_values};

fn ints(values: &[Value]) -> Vec<i64> {
    values
        .iter()
        .map(|v| match v {
            Value::Int(n) => *n,
            other => panic!("expected integer, got {other:?}"),
        })
        .collect()
}

#[test]
fn scatter_add_axis_accumulates_slices_and_checks_shapes() {
    let mut output = vec![Value::Int(0); 12];
    let updates: Vec<_> = (1..=12).map(Value::Int).collect();
    scatter_add_axis_values(
        &mut output,
        &[2, 3, 2],
        1,
        &[2, 0, 2],
        &updates,
        NumericWidth::I64,
        Span::default(),
    )
    .unwrap();
    assert_eq!(ints(&output), [3, 4, 0, 0, 6, 8, 9, 10, 0, 0, 18, 20]);
    assert!(
        scatter_add_axis_values(
            &mut output,
            &[2, 3, 2],
            1,
            &[3],
            &updates[..4],
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert!(
        scatter_add_axis_values(
            &mut output,
            &[2, 3, 2],
            1,
            &[0],
            &updates[..3],
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert!(
        scatter_add_axis_values(
            &mut [],
            &[usize::MAX, 2],
            1,
            &[],
            &[],
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert!(
        scatter_add_axis_values(
            &mut [],
            &[2, 0, 3],
            1,
            &[],
            &[],
            NumericWidth::I64,
            Span::default()
        )
        .is_ok()
    );
}

#[test]
fn gather_axis_copies_logical_slices_and_duplicates() {
    let data: Vec<_> = (0..12).map(Value::Int).collect();
    let result = gather_axis_values(&data, &[2, 3, 2], 1, &[2, 0, 2]).unwrap();
    assert_eq!(ints(&result), [4, 5, 0, 1, 4, 5, 10, 11, 6, 7, 10, 11]);
    let last = gather_axis_values(&data, &[2, 3, 2], 2, &[1, 0]).unwrap();
    assert_eq!(ints(&last), [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]);
}

#[test]
fn gather_axis_checks_empty_and_invalid_inputs() {
    let data: Vec<_> = (0..6).map(Value::Int).collect();
    assert!(
        gather_axis_values(&data, &[2, 3], 1, &[])
            .unwrap()
            .is_empty()
    );
    assert!(
        gather_axis_values(&[], &[2, 0, 3], 1, &[])
            .unwrap()
            .is_empty()
    );
    assert!(
        gather_axis_values(&[], &[usize::MAX, 1, 0], 1, &[0])
            .unwrap()
            .is_empty()
    );
    assert!(gather_axis_values(&data, &[2, 3], 1, &[3]).is_none());
    assert!(gather_axis_values(&data, &[2, 3], 2, &[0]).is_none());
    assert!(gather_axis_values(&data, &[2, 2], 1, &[0]).is_none());
    assert!(gather_axis_values(&[], &[usize::MAX, 2], 1, &[]).is_none());
}

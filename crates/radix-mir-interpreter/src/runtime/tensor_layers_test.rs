use super::{NumericWidth, ScatterPolicy, Span, Value, gather_axis_values, scatter_axis_values};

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
    scatter_axis_values(
        &mut output,
        &[2, 3, 2],
        1,
        &[2, 0, 2],
        &updates,
        ScatterPolicy::Sum,
        NumericWidth::I64,
        Span::default(),
    )
    .unwrap();
    assert_eq!(ints(&output), [3, 4, 0, 0, 6, 8, 9, 10, 0, 0, 18, 20]);
    assert!(
        scatter_axis_values(
            &mut output,
            &[2, 3, 2],
            1,
            &[3],
            &updates[..4],
            ScatterPolicy::Sum,
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert!(
        scatter_axis_values(
            &mut output,
            &[2, 3, 2],
            1,
            &[0],
            &updates[..3],
            ScatterPolicy::Sum,
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert!(
        scatter_axis_values(
            &mut [],
            &[usize::MAX, 2],
            1,
            &[],
            &[],
            ScatterPolicy::Sum,
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert!(
        scatter_axis_values(
            &mut [],
            &[2, 0, 3],
            1,
            &[],
            &[],
            ScatterPolicy::Sum,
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

#[test]
fn scatter_axis_policies_preserve_destination_and_order_duplicates() {
    let updates = [Value::Int(2), Value::Int(3), Value::Int(4)];
    for (policy, expected) in [
        (ScatterPolicy::Overwrite, [10, 4, 20]),
        (ScatterPolicy::Sum, [10, 14, 20]),
        (ScatterPolicy::Product, [10, 120, 20]),
        (ScatterPolicy::Max, [10, 5, 20]),
        (ScatterPolicy::Min, [10, 2, 20]),
    ] {
        let mut output = vec![Value::Int(10), Value::Int(5), Value::Int(20)];
        scatter_axis_values(
            &mut output,
            &[3],
            0,
            &[1, 1, 1],
            &updates,
            policy,
            NumericWidth::I64,
            Span::default(),
        )
        .unwrap();
        assert_eq!(ints(&output), expected);
    }
    let mut output = vec![Value::Int(7)];
    assert!(
        scatter_axis_values(
            &mut output,
            &[1],
            0,
            &[1],
            &[Value::Int(9)],
            ScatterPolicy::Overwrite,
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
    assert_eq!(ints(&output), [7]);
}

#[test]
fn scatter_axis_policies_cover_inner_slices_and_overflow() {
    let mut output = vec![Value::Int(10); 8];
    let updates: Vec<_> = (1..=8).map(Value::Int).collect();
    scatter_axis_values(
        &mut output,
        &[2, 2, 2],
        1,
        &[1, 1],
        &updates,
        ScatterPolicy::Overwrite,
        NumericWidth::I64,
        Span::default(),
    )
    .unwrap();
    assert_eq!(ints(&output), [10, 10, 3, 4, 10, 10, 7, 8]);
    let mut output = vec![Value::Int(i64::MAX)];
    assert!(
        scatter_axis_values(
            &mut output,
            &[1],
            0,
            &[0],
            &[Value::Int(2)],
            ScatterPolicy::Product,
            NumericWidth::I64,
            Span::default()
        )
        .is_err()
    );
}

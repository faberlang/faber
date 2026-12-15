use super::{Value, compare_sort_values};
use std::cmp::Ordering;

#[test]
fn sort_tuple_keys_lexicographically() {
    let key = |first, second| {
        Value::Tuple(vec![
            Value::Int(first),
            Value::Tuple(vec![Value::Float(second), Value::Bool(false)]),
        ])
    };
    assert_eq!(
        compare_sort_values(&key(2, 1.0), &key(10, 0.0)),
        Ordering::Less
    );
    assert_eq!(
        compare_sort_values(&key(2, -0.0), &key(2, 0.0)),
        Ordering::Less
    );
    assert_eq!(
        compare_sort_values(&key(2, 1.0), &key(2, 1.0)),
        Ordering::Equal
    );
    assert_eq!(
        compare_sort_values(&key(2, f64::INFINITY), &key(2, f64::NAN)),
        Ordering::Less
    );
    assert_eq!(
        compare_sort_values(
            &Value::Tuple(vec![Value::Bool(false)]),
            &Value::Tuple(vec![Value::Bool(true)])
        ),
        Ordering::Less
    );
    let mut ascending = [(key(2, 1.0), 0), (key(1, 0.0), 1), (key(2, 1.0), 2)];
    ascending.sort_by(|a, b| compare_sort_values(&a.0, &b.0));
    assert_eq!(ascending.map(|row| row.1), [1, 0, 2]);
    let mut rows = [(key(2, 1.0), 0), (key(1, 0.0), 1), (key(2, 1.0), 2)];
    rows.sort_by(|a, b| compare_sort_values(&b.0, &a.0));
    assert_eq!(rows.map(|row| row.1), [0, 2, 1]);
}

#[test]
fn sort_unsupported_and_unequal_tuple_pairs_keep_debug_fallback() {
    let pairs = [
        (Value::Int(1), Value::Float(1.0)),
        (
            Value::Tuple(vec![Value::Int(2)]),
            Value::Tuple(vec![Value::Int(10), Value::Int(0)]),
        ),
    ];
    for (left, right) in pairs {
        assert_eq!(
            compare_sort_values(&left, &right),
            format!("{left:?}").cmp(&format!("{right:?}"))
        );
    }
}

#[test]
fn big_integer_key_round_trips_and_bytes_remain_unhashable() {
    use super::MapKey;
    use radix_lexer::Span;
    use std::rc::Rc;

    let integer = handroll::Magnus::from_i128(i128::from(u64::MAX) + 1);
    let value = Value::BigInt(Rc::new(integer.clone()));
    let key = value.to_key(Span::default()).unwrap();
    assert_eq!(key, MapKey::BigInt(integer));
    assert_eq!(key.to_value(), value);
    assert!(
        Value::Bytes(vec![1].into())
            .to_key(Span::default())
            .is_err()
    );
}

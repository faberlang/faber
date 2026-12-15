use crate::value::{Value, values_equal};
use handroll::{Magnus, Rational};
use radix_lexer::Span;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    rc::Rc,
};

fn rational(n: &str, d: &str) -> Value {
    Value::Rational(Rc::new(
        Rational::new(
            Magnus::parse_decimal(n).unwrap(),
            Magnus::parse_decimal(d).unwrap(),
        )
        .unwrap(),
    ))
}

#[test]
fn rational_keys_and_copy_preserve_canonical_identity() {
    let a = rational("1", "2");
    let b = rational("2", "4");
    let c = rational("-3", "-6");
    assert!(values_equal(&a, &b) && values_equal(&b, &c));
    let key = a.to_key(Span::default()).unwrap();
    let other = b.to_key(Span::default()).unwrap();
    let hash = |k: &crate::MapKey| {
        let mut h = DefaultHasher::new();
        k.hash(&mut h);
        h.finish()
    };
    assert_eq!(hash(&key), hash(&other));
    let set: HashSet<_> = [
        key.clone(),
        other.clone(),
        c.to_key(Span::default()).unwrap(),
    ]
    .into_iter()
    .collect();
    assert_eq!(set.len(), 1);
    let map = HashMap::from([(key.clone(), 42)]);
    assert_eq!(map.get(&other), Some(&42));
    assert!(!set.contains(&rational("2", "3").to_key(Span::default()).unwrap()));
    let large = rational(
        "-123456789012345678901234567891",
        "200000000000000000000000000003",
    );
    assert_eq!(large, large.to_key(Span::default()).unwrap().to_value());
    for (n, integer) in [("0", 0), ("7", 7)] {
        let value = rational(n, "1");
        assert!(matches!(
            value.to_key(Span::default()).unwrap().to_value(),
            Value::Rational(_)
        ));
        assert!(!values_equal(&value, &Value::Int(integer)));
        assert_ne!(
            value.to_key(Span::default()).unwrap(),
            Value::Int(integer).to_key(Span::default()).unwrap()
        );
    }
    let original = Value::Array(Rc::new(RefCell::new(vec![a.clone()])));
    let copied = original.deep_copy();
    let cloned = copied.clone();
    if let Value::Array(items) = cloned {
        items.borrow_mut()[0] = rational("3", "4");
    } else {
        panic!()
    }
    if let Value::Array(items) = original {
        assert_eq!(items.borrow()[0], a);
    } else {
        panic!()
    }
    assert_eq!(key, a.to_key(Span::default()).unwrap());
}

#[test]
fn rational_display_preserves_components_for_values_and_keys() {
    use crate::value::{FieldOrder, StructFieldOrder};
    use radix_lexer::Interner;
    let interner = Interner::new();
    let order = StructFieldOrder::default();
    let span = Span::default();
    let value = rational("-7", "1");
    let key = value.to_key(span).unwrap();
    assert_eq!(key.document_key(), "-7/1");
    assert_eq!(
        value
            .display(&interner, FieldOrder::new(&order, &order), span)
            .unwrap(),
        "-7/1"
    );
    let map = Value::Map(Rc::new(RefCell::new([(key, value)].into_iter().collect())));
    assert_eq!(
        map.display(&interner, FieldOrder::new(&order, &order), span)
            .unwrap(),
        "{-7/1: -7/1}"
    );
}

use super::*;

#[test]
fn checked_prefill_list_rejects_negative_and_accepts_zero_and_positive() {
    assert!(checked_prefill_list(-1, Value::Int(7)).is_none());
    assert!(checked_prefill_list(i64::MIN, Value::Int(7)).is_none());
    let Some(Value::Array(empty)) = checked_prefill_list(0, Value::Int(7)) else {
        panic!("expected empty list");
    };
    assert!(empty.borrow().is_empty());
    let Some(Value::Array(filled)) = checked_prefill_list(2, Value::Int(7)) else {
        panic!("expected list");
    };
    assert!(matches!(
        filled.borrow().as_slice(),
        [Value::Int(7), Value::Int(7)]
    ));
}

#[test]
fn prefill_list_preserves_shared_values_and_has_fresh_outer_storage() {
    let shared = Rc::new(RefCell::new(vec![Value::Int(1)]));
    let Value::Array(filled) = prefill_list(3, Value::Array(Rc::clone(&shared))) else {
        panic!("expected list");
    };
    assert!(!Rc::ptr_eq(&filled, &shared));
    assert_eq!(filled.borrow().len(), 3);
    shared.borrow_mut().push(Value::Int(2));
    for item in filled.borrow().iter() {
        let Value::Array(item) = item else {
            panic!("expected nested list")
        };
        assert!(Rc::ptr_eq(item, &shared));
        assert_eq!(item.borrow().len(), 2);
    }
}

#[test]
fn prefill_list_handles_zero_and_scalar_values() {
    let Value::Array(empty) = prefill_list(0, Value::Int(7)) else {
        panic!("expected list")
    };
    assert!(empty.borrow().is_empty());
    let Value::Array(filled) = prefill_list(2, Value::Int(7)) else {
        panic!("expected list")
    };
    assert!(matches!(
        filled.borrow().as_slice(),
        [Value::Int(7), Value::Int(7)]
    ));
}

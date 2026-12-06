use super::Value;
use std::rc::Rc;

#[test]
fn bytes_borrow_shares_backing_but_explicit_copy_does_not() {
    let source = Value::Bytes(vec![1, 2].into());
    let Value::Bytes(view) = source.clone() else {
        panic!("byte carrier was lost at a read");
    };
    let Value::Bytes(copied) = source.deep_copy() else {
        panic!("byte carrier was lost at an explicit copy");
    };
    let Value::Bytes(mut source) = source else {
        unreachable!();
    };
    assert!(Rc::ptr_eq(&source, &view));
    assert!(!Rc::ptr_eq(&source, &copied));
    assert_eq!(source, copied);

    // Append must write back a new value, not change other holders of the old value.
    Rc::make_mut(&mut source).push(3);
    assert_eq!(source.as_slice(), &[1, 2, 3]);
    assert_eq!(view.as_slice(), &[1, 2]);
}

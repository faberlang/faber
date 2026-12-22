#[test]
fn layout_arithmetic_rejects_overflow() {
    let mut n = usize::MAX;
    assert!(super::add(&mut n, 1).is_err());
    assert!(super::mul(usize::MAX, 2).is_err());
}

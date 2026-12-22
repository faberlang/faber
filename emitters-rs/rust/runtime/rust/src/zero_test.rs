use super::FaberZero;

#[test]
fn standard_zeroes_are_typed_and_recursive() {
    assert_eq!(<i64 as FaberZero>::faber_zero(), 0);
    assert!(!<bool as FaberZero>::faber_zero());
    assert_eq!(<String as FaberZero>::faber_zero(), "");
    assert_eq!(<Option<String> as FaberZero>::faber_zero(), None);
    assert_eq!(<[i64; 3] as FaberZero>::faber_zero(), [0; 3]);
}

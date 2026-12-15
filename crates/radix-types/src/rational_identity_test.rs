use super::{NumericWidth, Primitive, Type, TypeTable};
use crate::DefId;

#[test]
fn rational_identity_interns_and_survives_snapshot() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    assert_eq!(rational, types.intern(Type::Rational));
    let alias = types.intern(Type::Alias(DefId(123), rational));
    assert!(types.equals(alias, rational));
    let restored = TypeTable::from_snapshot(types.snapshot()).unwrap();
    assert_eq!(restored.get(rational), &Type::Rational);
    assert!(restored.equals(alias, rational));
    assert!(!restored.contains_tensor_edge_policy(rational));
}

#[test]
fn rational_identity_is_distinct_from_numeric_carriers() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let decimal = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let complex = types.complex(f64);
    for other in [inf, decimal, f64, complex] {
        assert_ne!(rational, other);
        assert!(!types.equals(rational, other));
        assert!(!types.is_assignable(rational, other));
        assert!(!types.is_assignable(other, rational));
    }
}

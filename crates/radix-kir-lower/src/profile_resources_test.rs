use super::resource_scalar;
use radix_kir::ScalarType;
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn resource_scalar_maps_trapping_f32_and_aliases_to_f32() {
    let mut types = TypeTable::new();
    let trapping_f32 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let aliased = types.intern(Type::Alias(radix_types::DefId(1), trapping_f32));
    assert_eq!(resource_scalar(&types, trapping_f32), Some(ScalarType::F32));
    assert_eq!(resource_scalar(&types, aliased), Some(ScalarType::F32));
}

#[test]
fn resource_scalar_keeps_packed_non_native_integers_unmapped() {
    let mut types = TypeTable::new();
    let signed_24 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(24));
    assert_eq!(resource_scalar(&types, signed_24), None);
}

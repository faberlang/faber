use super::device_helpers::is_device_value_type;
use super::kernel_legality::{
    DEVICE_EXCLUDED, allowed_device_methods, is_allowed_device_method, struct_def_from_type,
};
use crate::{IndexExpr, Primitive, SemanticMutability, Type, TypeTable};
use radix_hir::DefId;
use std::collections::BTreeSet;

#[test]
fn device_methods_are_a_derived_subset_of_tensor_intrinsics() {
    use super::air_tensor_intrinsics::allowed_tensor_intrinsics;

    let tensor: BTreeSet<&str> = allowed_tensor_intrinsics().iter().copied().collect();
    let device: BTreeSet<&str> = allowed_device_methods().iter().copied().collect();

    assert!(
        device.is_subset(&tensor),
        "device methods must be a subset of the tensor intrinsics; extra: {:?}",
        device.difference(&tensor).collect::<Vec<_>>()
    );

    let delta: BTreeSet<&str> = tensor.difference(&device).copied().collect();
    let excluded: BTreeSet<&str> = DEVICE_EXCLUDED
        .iter()
        .map(|id| id.canonical_key())
        .collect();
    assert_eq!(
        delta.len(),
        9,
        "device/tensor delta must be the 9-name exclusion set"
    );
    assert_eq!(
        delta, excluded,
        "device/tensor delta must equal DEVICE_EXCLUDED"
    );
    assert!(is_allowed_device_method("addita"));
    assert!(!is_allowed_device_method("maxima"));
    assert!(!is_allowed_device_method("not_a_device_method"));
    assert!(tensor.contains("attention"));
    assert!(!device.contains("attention"));
}

#[test]
fn struct_type_lookup_peels_alias_reference_and_application_wrappers() {
    let mut types = TypeTable::new();
    let strukt = types.intern(Type::Struct(DefId(17)));
    let alias = types.intern(Type::Alias(DefId(18), strukt));
    let reference = types.intern(Type::Ref(SemanticMutability::Immutable, alias));
    let applied = types.intern(Type::Applied(reference, Vec::new()));
    let scalar = types.primitive(Primitive::Int);
    let optional = types.intern(Type::Option(strukt));

    assert_eq!(struct_def_from_type(optional, &types), None);
    assert_eq!(struct_def_from_type(strukt, &types), Some(DefId(17)));
    assert_eq!(struct_def_from_type(applied, &types), Some(DefId(17)));
    assert_eq!(struct_def_from_type(scalar, &types), None);
}

#[test]
fn device_value_lookup_accepts_tensor_families_and_their_wrappers() {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Int);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.intern(Type::Tensor(elem, shape));
    let vector = types.intern(Type::Vector(elem, shape));
    let matrix = types.intern(Type::Matrix(elem, shape));
    let sparsa = types.intern(Type::Sparse(elem, shape));
    let alias = types.intern(Type::Alias(DefId(20), tensor));
    let reference = types.intern(Type::Ref(SemanticMutability::Immutable, alias));
    let applied = types.intern(Type::Applied(reference, Vec::new()));
    let optional = types.intern(Type::Option(tensor));

    for ty in [tensor, vector, matrix, sparsa, applied] {
        assert!(
            is_device_value_type(ty, &types),
            "expected device value: {ty:?}"
        );
    }
    assert!(!is_device_value_type(elem, &types));
    assert!(!is_device_value_type(optional, &types));
}

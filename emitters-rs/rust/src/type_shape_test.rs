use super::{type_id_is_map, type_id_is_shared_collection};
use radix_types::{AppliedArg, DefId, Primitive, SemanticMutability, Type, TypeTable};

#[test]
fn generic_alias_applications_keep_their_collection_carrier_shape() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let map = types.intern(Type::Map(text, number));
    let map_alias = types.intern(Type::Alias(DefId(700), map));
    let applied_alias = types.intern(Type::Applied(
        map_alias,
        vec![AppliedArg::Type(text), AppliedArg::Type(number)],
    ));
    let referenced_alias = types.intern(Type::Ref(SemanticMutability::Mutable, applied_alias));

    assert!(type_id_is_map(applied_alias, &types));
    assert!(type_id_is_map(referenced_alias, &types));
    assert!(type_id_is_shared_collection(applied_alias, &types));
    assert!(type_id_is_shared_collection(referenced_alias, &types));

    let set = types.intern(Type::Set(number));
    let set_alias = types.intern(Type::Alias(DefId(701), set));
    let applied_set = types.intern(Type::Applied(set_alias, vec![AppliedArg::Type(number)]));
    assert!(!type_id_is_map(applied_set, &types));
    assert!(type_id_is_shared_collection(applied_set, &types));
}

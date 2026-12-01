use super::*;
use crate::{Resolver, TypeTable};
use radix_lexer::Interner;
use radix_target::Target;

#[test]
fn equality_comparability_walks_collections_and_variant_payloads() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let set = types.set(int);
    let list = types.array(set);
    let tuple = types.tuple(vec![int, list]);
    let enum_id = DefId(20);
    let variant_id = DefId(21);
    let union = types.intern(Type::Enum(enum_id));
    let mut interner = Interner::new();
    let field = interner.intern("payload");
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.variant_parent.insert(variant_id, enum_id);
    checker.variant_fields.insert(variant_id, vec![tuple]);
    checker.variant_field_names.insert(variant_id, vec![field]);
    assert_eq!(
        checker.equality_non_comparable_field(union),
        (true, Some(field))
    );
    assert_eq!(checker.equality_non_comparable_field(int), (false, None));
    assert_eq!(checker.equality_non_comparable_field(list), (true, None));
}

#[test]
fn equality_comparability_preserves_explicit_fallback_cases() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let json = types.primitive(Primitive::Json);
    let set = types.set(int);
    let intersection = types.intern(Type::Intersection(vec![set]));
    let mut fields = FxHashMap::default();
    let mut interner = Interner::new();
    fields.insert(interner.intern("field"), set);
    let record = types.intern(Type::Record(fields));
    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    assert_eq!(checker.equality_non_comparable_field(json), (true, None));
    assert_eq!(checker.equality_non_comparable_field(int), (false, None));
    assert_eq!(checker.equality_non_comparable_field(record), (false, None));
    assert_eq!(
        checker.equality_non_comparable_field(intersection),
        (false, None)
    );
}

#[test]
fn equality_comparability_uses_class_field_order() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let set = types.set(int);
    let owner = DefId(40);
    let class = types.intern(Type::Struct(owner));
    let mut interner = Interner::new();
    let first = interner.intern("first");
    let second = interner.intern("second");
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let field = |ty| StructFieldInfo {
        ty,
        optional: false,
        required: true,
        span: Default::default(),
        modifier: None,
        visibility: radix_syntax::MemberVisibility::Public,
    };
    let mut fields = FxHashMap::default();
    fields.insert(second, field(set));
    fields.insert(first, field(set));
    checker.structs.insert(
        owner,
        StructInfo {
            fields,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    checker
        .struct_field_order
        .insert(owner, vec![first, second]);
    assert_eq!(
        checker.equality_non_comparable_field(class),
        (true, Some(first))
    );
}

#[test]
fn equality_comparability_terminates_on_recursive_variants() {
    let mut types = TypeTable::new();
    let enum_id = DefId(30);
    let variant_id = DefId(31);
    let union = types.intern(Type::Enum(enum_id));
    let int = types.primitive(Primitive::Int);
    let set = types.set(int);
    let mut interner = Interner::new();
    let next = interner.intern("next");
    let bad = interner.intern("bad");
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.variant_parent.insert(variant_id, enum_id);
    checker.variant_fields.insert(variant_id, vec![union, set]);
    checker
        .variant_field_names
        .insert(variant_id, vec![next, bad]);
    assert_eq!(
        checker.equality_non_comparable_field(union),
        (true, Some(bad))
    );
}

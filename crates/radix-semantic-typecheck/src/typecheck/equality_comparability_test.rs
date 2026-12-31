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
    checker.variants.variant_parent.insert(variant_id, enum_id);
    checker
        .variants
        .variant_fields
        .insert(variant_id, vec![tuple]);
    checker
        .variants
        .variant_field_names
        .insert(variant_id, vec![field]);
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
    let field = interner.intern("field");
    fields.insert(field, set);
    let record = types.intern(Type::Record(fields));
    let mut comparable_fields = FxHashMap::default();
    comparable_fields.insert(field, int);
    let comparable_record = types.intern(Type::Record(comparable_fields));
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    assert_eq!(checker.equality_non_comparable_field(json), (true, None));
    assert_eq!(checker.equality_non_comparable_field(int), (false, None));
    assert_eq!(
        checker.equality_non_comparable_field(record),
        (true, Some(field))
    );
    assert_eq!(
        checker.equality_non_comparable_field(comparable_record),
        (false, None)
    );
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
    checker.nominals.structs.insert(
        owner,
        StructInfo {
            fields,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    checker
        .nominals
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
    checker.variants.variant_parent.insert(variant_id, enum_id);
    checker
        .variants
        .variant_fields
        .insert(variant_id, vec![union, set]);
    checker
        .variants
        .variant_field_names
        .insert(variant_id, vec![next, bad]);
    assert_eq!(
        checker.equality_non_comparable_field(union),
        (true, Some(bad))
    );
}

#[test]
fn equality_comparability_substitutes_only_stored_generic_fields() {
    use radix_types::AppliedArg;
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let param_name = interner.intern("T");
    let field_name = interner.intern("value");
    let param = types.intern(Type::Param(param_name));
    let int = types.primitive(Primitive::Int);
    let set = types.set(int);
    let owner = DefId(60);
    let base = types.intern(Type::Struct(owner));
    let good = types.intern(Type::Applied(base, vec![AppliedArg::Type(int)]));
    let bad = types.intern(Type::Applied(base, vec![AppliedArg::Type(set)]));
    let siblings = types.tuple(vec![good, bad]);
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .nominals
        .type_params_by_def
        .insert(owner, vec![param_name]);
    checker
        .nominals
        .struct_field_order
        .insert(owner, vec![field_name]);
    let field = StructFieldInfo {
        ty: param,
        optional: false,
        required: true,
        span: Default::default(),
        modifier: None,
        visibility: radix_syntax::MemberVisibility::Public,
    };
    let mut fields = FxHashMap::default();
    fields.insert(field_name, field);
    checker.nominals.structs.insert(
        owner,
        StructInfo {
            fields,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    assert_eq!(checker.equality_non_comparable_field(good), (false, None));
    assert_eq!(
        checker.equality_non_comparable_field(bad),
        (true, Some(field_name))
    );
    assert_eq!(
        checker.equality_non_comparable_field(siblings),
        (true, Some(field_name))
    );
    // A type argument not stored in any field must not itself cause refusal.
    checker
        .nominals
        .structs
        .get_mut(&owner)
        .unwrap()
        .fields
        .get_mut(&field_name)
        .unwrap()
        .ty = int;
    assert_eq!(checker.equality_non_comparable_field(bad), (false, None));
}

#[test]
fn equality_comparability_walks_deep_collection_fields() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut bad = types.set(int);
    let mut good = int;
    for _ in 0..130 {
        bad = types.array(bad);
        good = types.array(good);
    }
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    assert_eq!(checker.equality_non_comparable_field(bad), (true, None));
    assert_eq!(checker.equality_non_comparable_field(good), (false, None));
}

#[test]
fn equality_comparability_node_budget_exhaustion_fails_closed() {
    // 300 wrappers exhaust the 256-node walk budget before the comparable
    // `int` leaf is reached: comparability is undecided, so the walk reports
    // non-comparable instead of silently admitting structural equality.
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut deep = int;
    for _ in 0..300 {
        deep = types.array(deep);
    }
    let shallow = types.array(int);
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    assert_eq!(checker.equality_non_comparable_field(deep), (true, None));
    assert_eq!(
        checker.equality_non_comparable_field(shallow),
        (false, None)
    );
}

#[test]
fn equality_comparability_application_budget_exhaustion_fails_closed() {
    use radix_types::AppliedArg;
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut deep = int;
    for _ in 0..200 {
        deep = types.intern(Type::Applied(deep, vec![AppliedArg::Type(int)]));
    }
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    assert_eq!(checker.equality_non_comparable_field(deep), (true, None));
}

#[test]
fn equality_comparability_cycle_admits_below_budget() {
    // A recursive variant whose cycle is comparable admits (false), which is
    // the behaviour budget exhaustion no longer shares: a cycle is decided,
    // an exhausted budget is not.
    let mut types = TypeTable::new();
    let enum_id = DefId(80);
    let variant_id = DefId(81);
    let union = types.intern(Type::Enum(enum_id));
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let next = interner.intern("next");
    let depth = interner.intern("depth");
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.variants.variant_parent.insert(variant_id, enum_id);
    checker
        .variants
        .variant_fields
        .insert(variant_id, vec![union, int]);
    checker
        .variants
        .variant_field_names
        .insert(variant_id, vec![next, depth]);
    assert_eq!(checker.equality_non_comparable_field(union), (false, None));
}

#[test]
fn equality_comparability_cycle_at_node_budget_boundary_admits() {
    // 255 array wrappers over a recursive union: the walk revisits the union
    // with the path already holding 256 nodes. A cycle is decided, so the
    // revisit must admit before the exhausted node budget fails closed; the
    // order in `equality_field_walk` is what this pins.
    let mut types = TypeTable::new();
    let enum_id = DefId(90);
    let variant_id = DefId(91);
    let union = types.intern(Type::Enum(enum_id));
    let int = types.primitive(Primitive::Int);
    let mut chain = union;
    for _ in 0..255 {
        chain = types.array(chain);
    }
    let mut interner = Interner::new();
    let next = interner.intern("next");
    let depth = interner.intern("depth");
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.variants.variant_parent.insert(variant_id, enum_id);
    checker
        .variants
        .variant_fields
        .insert(variant_id, vec![chain, int]);
    checker
        .variants
        .variant_field_names
        .insert(variant_id, vec![next, depth]);
    assert_eq!(checker.equality_non_comparable_field(union), (false, None));
}

#[test]
fn equality_comparability_cycle_at_application_budget_boundary_admits() {
    use radix_types::AppliedArg;
    // A 128-long cycle of distinct applied nominals: the walk revisits the
    // first applied node with 128 applied nodes already on the path, so the
    // cycle must admit before the exhausted application budget fails closed.
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let next = interner.intern("next");
    let resolver = Resolver::new();
    let cycle_len = 128;
    let owners: Vec<_> = (0..cycle_len)
        .map(|index| DefId(100 + index as u32))
        .collect();
    let mut bases = Vec::with_capacity(cycle_len);
    for owner in &owners {
        bases.push(types.intern(Type::Struct(*owner)));
    }
    let mut applied = Vec::with_capacity(cycle_len);
    for index in 0..cycle_len {
        applied.push(types.intern(Type::Applied(
            bases[(index + 1) % cycle_len],
            vec![AppliedArg::Type(int)],
        )));
    }
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    for (index, owner) in owners.iter().enumerate() {
        checker
            .nominals
            .struct_field_order
            .insert(*owner, vec![next]);
        let mut fields = FxHashMap::default();
        fields.insert(
            next,
            StructFieldInfo {
                ty: applied[index],
                optional: false,
                required: true,
                span: Default::default(),
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            },
        );
        checker.nominals.structs.insert(
            *owner,
            StructInfo {
                fields,
                methods: FxHashMap::default(),
                method_visibility: FxHashMap::default(),
            },
        );
    }
    assert_eq!(
        checker.equality_non_comparable_field(applied[0]),
        (false, None)
    );
}

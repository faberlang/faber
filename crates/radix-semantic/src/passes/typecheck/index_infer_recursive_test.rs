use super::*;
use radix_types::AppliedArg;

#[test]
fn finite_recursive_reapplication_collects_nested_tensor() {
    let mut interner = radix_lexer::Interner::new();
    let param = interner.intern("T");
    let next = interner.intern("next");
    let value = interner.intern("value");
    let left = interner.intern("left");
    let right = interner.intern("right");
    let def = DefId(42);
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Float);
    let dim = types.intern_index(IndexExpr::Param(interner.intern("N")));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(scalar, shape);
    let base = types.intern(Type::Struct(def));
    let ty_param = types.intern(Type::Param(param));
    let recursive = types.intern(Type::Applied(base, vec![AppliedArg::Type(tensor)]));
    let initial = types.intern(Type::Applied(base, vec![AppliedArg::Type(scalar)]));
    let field = |ty| StructFieldInfo {
        ty,
        optional: false,
        required: true,
        span: Span::default(),
        modifier: None,
        visibility: radix_syntax::MemberVisibility::Public,
    };
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.nominals.type_params_by_def.insert(def, vec![param]);
    checker.nominals.structs.insert(
        def,
        StructInfo {
            fields: [(next, field(recursive)), (value, field(ty_param))]
                .into_iter()
                .collect(),
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    let mut shapes = Vec::new();
    checker.collect_tensor_shapes(
        (0, Span::default(), false),
        initial,
        &mut Vec::new(),
        &mut FxHashSet::default(),
        &mut shapes,
    );
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0].fields, vec![next, value]);
    assert!(checker.types.index_equals(shapes[0].shape, shape));

    let record = checker
        .types
        .record(vec![(left, initial), (right, initial)]);
    let mut siblings = Vec::new();
    checker.collect_tensor_shapes(
        (0, Span::default(), false),
        record,
        &mut Vec::new(),
        &mut FxHashSet::default(),
        &mut siblings,
    );
    let paths: FxHashSet<_> = siblings.into_iter().map(|shape| shape.fields).collect();
    assert_eq!(
        paths,
        [vec![left, next, value], vec![right, next, value]]
            .into_iter()
            .collect()
    );
}

#[test]
fn growing_recursive_reapplication_bounds_shape_walk() {
    let mut interner = radix_lexer::Interner::new();
    let param = interner.intern("T");
    let next = interner.intern("next");
    let value = interner.intern("value");
    let other = interner.intern("other");
    let def = DefId(43);
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Float);
    let dim = types.intern_index(IndexExpr::Param(interner.intern("N")));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(scalar, shape);
    let base = types.intern(Type::Struct(def));
    let ty_param = types.intern(Type::Param(param));
    let list = types.intern(Type::Array(ty_param));
    let recursive = types.intern(Type::Applied(base, vec![AppliedArg::Type(list)]));
    let initial = types.intern(Type::Applied(base, vec![AppliedArg::Type(scalar)]));
    let field = |ty| StructFieldInfo {
        ty,
        optional: false,
        required: true,
        span: Span::default(),
        modifier: None,
        visibility: radix_syntax::MemberVisibility::Public,
    };
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.nominals.type_params_by_def.insert(def, vec![param]);
    checker.nominals.structs.insert(
        def,
        StructInfo {
            fields: [
                (next, field(recursive)),
                (other, field(recursive)),
                (value, field(tensor)),
            ]
            .into_iter()
            .collect(),
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    let mut shapes = Vec::new();
    checker.collect_tensor_shapes(
        (0, Span::default(), false),
        initial,
        &mut Vec::new(),
        &mut FxHashSet::default(),
        &mut shapes,
    );
    assert_eq!(shapes.len(), 64);
    assert!(checker.errors.iter().any(|error| {
        error.diagnostic_id == Some(
        radix_diagnostics::DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded
    )
    }));
    assert!(shapes.iter().any(|witness| witness.fields == vec![value]));
    assert!(
        shapes
            .iter()
            .any(|witness| witness.fields == vec![next, value])
    );
}

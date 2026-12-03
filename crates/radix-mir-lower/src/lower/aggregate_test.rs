//! Matrix ascription keeps a register aggregate, including synthesized typed zeros.
use super::*;
use radix_hir::HirId;

#[test]
fn matrix_verte_constructs_flat_register_cells_instead_of_retyping_nested_arrays() {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let matrix = types.intern(Type::Matrix(float, shape));
    let row_ty = types.array(float);
    let rows_ty = types.array(row_ty);
    let span = Span::default();
    let cell = |id| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Float(0.0)),
        ty: Some(float),
        span,
    };
    let row = |id| {
        HirArrayElement::Expr(HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Array(vec![
                HirArrayElement::Expr(cell(id + 1)),
                HirArrayElement::Expr(cell(id + 2)),
            ]),
            ty: Some(row_ty),
            span,
        })
    };
    let source =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Array(vec![row(2), row(5)]), ty: Some(rows_ty), span };
    let expr = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: matrix, entries: None },
        ty: Some(matrix),
        span,
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder
        .lower_verte(&source, matrix, None, &expr)
        .expect("typed matrix zero lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let statements = &builder.blocks[usize::try_from(entry.0).expect("block")].statements;
    let MirStatementKind::Construct { aggregate, .. } = &statements.last().expect("construct").kind else {
        panic!("matrix constructor")
    };
    assert_eq!(aggregate.kind, MirAggregateKind::Matrix);
    let MirAggregateFields::Ordered(cells) = &aggregate.fields else {
        panic!("ordered cells")
    };
    assert_eq!(cells.len(), 4);
}

#[test]
fn applied_generic_enum_value_survives_bare_enum_ascription() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let enum_def = DefId(31);
    let enum_ty = types.intern(Type::Enum(enum_def));
    let applied_ty = types.intern(Type::Applied(enum_ty, vec![AppliedArg::Type(number)]));
    let span = Span::default();
    let source_def = DefId(32);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(applied_ty), false);
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(applied_ty), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: enum_ty, entries: None },
        ty: Some(applied_ty),
        span,
    };

    builder
        .lower_verte(&source, enum_ty, None, &expr)
        .expect("applied enum value retypes");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let MirStatementKind::Assign { value, .. } = &builder.blocks[entry.0 as usize]
        .statements
        .last()
        .unwrap()
        .kind
    else {
        panic!("ascription assignment")
    };
    assert_eq!(value.ty, MirType::semantic(applied_ty));
}

#[test]
fn applied_generic_struct_value_survives_bare_struct_ascription() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let struct_def = DefId(41);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let applied_ty = types.intern(Type::Applied(struct_ty, vec![AppliedArg::Type(number)]));
    let span = Span::default();
    let source_def = DefId(42);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(applied_ty), false);
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(applied_ty), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: struct_ty, entries: None },
        ty: Some(applied_ty),
        span,
    };

    builder
        .lower_verte(&source, struct_ty, None, &expr)
        .expect("applied struct value retypes");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let MirStatementKind::Assign { value, .. } = &builder.blocks[entry.0 as usize]
        .statements
        .last()
        .unwrap()
        .kind
    else {
        panic!("ascription assignment")
    };
    assert_eq!(value.ty, MirType::semantic(applied_ty));
}

#[test]
fn generic_struct_source_uses_applied_ascription_type_when_checked_result_has_it() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let struct_def = DefId(45);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let applied_ty = types.intern(Type::Applied(struct_ty, vec![AppliedArg::Type(number)]));
    let span = Span::default();
    let source_def = DefId(46);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(struct_ty), false);
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(struct_ty), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: applied_ty, entries: None },
        ty: Some(applied_ty),
        span,
    };

    builder
        .lower_verte(&source, applied_ty, None, &expr)
        .expect("checked generic result forwards under applied ascription");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let MirStatementKind::Assign { value, .. } = &builder.blocks[entry.0 as usize]
        .statements
        .last()
        .unwrap()
        .kind
    else {
        panic!("applied result retyping")
    };
    assert_eq!(value.ty, MirType::semantic(applied_ty));
}

#[test]
fn applied_ascription_types_a_bare_generic_struct_literal_and_its_fields() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let struct_def = DefId(47);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let applied_ty = types.intern(Type::Applied(struct_ty, vec![AppliedArg::Type(number)]));
    let field = Symbol(7);
    let span = Span::default();
    let value =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(number), span };
    let source = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Struct(struct_def, vec![(field, value)]),
        ty: Some(struct_ty),
        span,
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: applied_ty, entries: None },
        ty: Some(applied_ty),
        span,
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    builder
        .lower_verte(&source, applied_ty, None, &expr)
        .expect("generic literal lowers at the checked application");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let MirStatementKind::Construct { aggregate, .. } = &builder.blocks[entry.0 as usize]
        .statements
        .last()
        .unwrap()
        .kind
    else {
        panic!("struct aggregate")
    };
    assert_eq!(aggregate.ty, MirType::semantic(applied_ty));
    assert!(matches!(aggregate.fields, MirAggregateFields::Named(_)));
}

#[test]
fn bare_nominal_ascription_does_not_forward_a_different_struct() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let source_struct = types.intern(Type::Struct(DefId(51)));
    let target_struct = types.intern(Type::Struct(DefId(52)));
    let applied_source = types.intern(Type::Applied(source_struct, vec![AppliedArg::Type(number)]));
    let span = Span::default();
    let source_def = DefId(53);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder.add_test_binding(source_def, MirType::semantic(applied_source), false);
    let source =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(applied_source), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: target_struct, entries: None },
        ty: Some(target_struct),
        span,
    };

    assert!(
        builder
            .lower_verte(&source, target_struct, None, &expr)
            .is_none()
    );
    assert!(builder.errors.iter().any(|error| {
        error.issue.starts_with("unsupported_mir_lowering")
            && error
                .issue
                .contains("struct_construction_without_object_entries")
    }));
}

#[test]
fn record_copy_with_changes_projects_unchanged_collection_fields_from_the_source() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let list_ty = types.array(int_ty);
    let scalar = Symbol(1);
    let xs = Symbol(2);
    let record_ty = types.record([(scalar, int_ty), (xs, list_ty)]);
    let span = Span::default();
    let source_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let source_local = builder.add_test_binding(source_def, MirType::semantic(record_ty), false);
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(record_ty), span };
    let override_value =
        HirExpression { id: HirId(2), kind: HirExpressionKind::Literal(HirLiteral::Int(9)), ty: Some(int_ty), span };
    let entries = vec![
        HirObjectField { key: HirObjectKey::Ident(scalar), value: Some(override_value) },
        HirObjectField { key: HirObjectKey::Spread(source.clone()), value: None },
    ];
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(source.clone()),
            target: record_ty,
            entries: Some(entries.clone()),
        },
        ty: Some(record_ty),
        span,
    };
    builder
        .lower_verte(&source, record_ty, Some(&entries), &expr)
        .expect("record copy lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);

    let aggregate = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Record => {
                Some(aggregate)
            }
            _ => None,
        })
        .expect("record construct");
    let MirAggregateFields::Named(items) = &aggregate.fields else {
        panic!("named record fields")
    };
    let inherited = items
        .iter()
        .find(|item| item.name == xs)
        .expect("unchanged list field");
    let MirOperand::Place(place) = &inherited.value else {
        panic!("unchanged list field must be a direct place, got {:?}", inherited.value);
    };
    assert_eq!(place.base, MirPlaceBase::Local(source_local));
    assert_eq!(place.projections, vec![MirProjection::Field(xs)]);

    let copied = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Duplicate
            )
        });
    assert!(!copied, "record copy must not duplicate an unchanged collection field");
}

/// Genus copy-with-changes rebuilds an inherited field of the ruled bounded
/// explicit-value family through `Duplicate` instead of projecting the
/// source place, so the copy never shares the source's storage even though
/// the family no longer classifies as an aliasing container. A `ref`-marked
/// view field keeps its view semantics and stays a direct projection.
#[test]
fn struct_copy_with_changes_duplicates_inherited_bounded_explicit_value_fields() {
    use radix_types::AccessMarker;

    let span = Span::default();
    let cases: [(&'static str, fn(&mut TypeTable, TypeId, IndexId) -> TypeId); 7] = [
        ("bounded list", |types, int, n| types.bounded_array(int, n)),
        ("ranged list with a maximum", |types, int, n| {
            types.ranged_array(int, 1, Some(4))
        }),
        ("bounded bytes", |types, _, n| types.bounded_octeti(n)),
        ("bounded string", |types, _, n| types.bounded_textus(n)),
        ("bounded ascii", |types, _, n| types.bounded_ascii(n)),
        ("bounded queue", |types, int, n| types.bounded_queue(int, n)),
        ("bounded stack", |types, int, n| types.bounded_stack(int, n)),
    ];
    for (case, build) in cases {
        for marked in [false, true] {
            let mut types = TypeTable::new();
            let int = types.primitive(Primitive::Int);
            let n = types.intern_index(IndexExpr::Literal(4));
            let mut field_ty = build(&mut types, int, n);
            if marked {
                field_ty = types.access_marker(AccessMarker::Ref, field_ty);
            }
            let struct_def = DefId(80);
            let struct_ty = types.intern(Type::Struct(struct_def));
            let tag = Symbol(901);
            let buf = Symbol(902);
            let fields = [
                HirField {
                    def_id: DefId(81),
                    name: tag,
                    ty: int,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span,
                },
                HirField {
                    def_id: DefId(82),
                    name: buf,
                    ty: field_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span,
                },
            ];
            let mut structs: FxHashMap<DefId, Vec<&HirField>> = FxHashMap::default();
            structs.insert(struct_def, fields.iter().collect());
            let mut builder = FunctionBuilder::new(&types);
            builder.context.body_tables_mut().structs = structs;
            let entry = builder.fresh_block(span);
            builder.switch_to(entry);
            let source_def = DefId(83);
            let source_local = builder.add_test_binding(source_def, MirType::semantic(struct_ty), false);
            let source =
                HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(struct_ty), span };
            let override_value = HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(9)),
                ty: Some(int),
                span,
            };
            let entries = vec![
                HirObjectField { key: HirObjectKey::Ident(tag), value: Some(override_value) },
                HirObjectField { key: HirObjectKey::Spread(source.clone()), value: None },
            ];
            let expr = HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Ascribe {
                    source: Box::new(source.clone()),
                    target: struct_ty,
                    entries: Some(entries.clone()),
                },
                ty: Some(struct_ty),
                span,
            };
            builder
                .lower_verte(&source, struct_ty, Some(&entries), &expr)
                .unwrap_or_else(|| panic!("{case} copy-with-changes lowers"));
            assert!(builder.errors.is_empty(), "{case}: {:?}", builder.errors);

            let duplicated = builder
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if call.intrinsic == MirIntrinsic::Duplicate
                                && matches!(
                                    call.args.first(),
                                    Some(MirOperand::Place(place))
                                        if place.base == MirPlaceBase::Local(source_local)
                                            && place.projections
                                                == vec![MirProjection::Field(buf)]
                                )
                    )
                });
            assert_eq!(
                duplicated, !marked,
                "{case}: the inherited bounded field is duplicated unmarked, projected as a ref view"
            );

            let construct = builder
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| match &statement.kind {
                    MirStatementKind::Construct { aggregate, .. }
                        if matches!(aggregate.kind, MirAggregateKind::Struct(_)) =>
                    {
                        Some(aggregate)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{case}: struct construct"));
            let MirAggregateFields::Named(items) = &construct.fields else {
                panic!("{case}: named struct fields")
            };
            let inherited = items
                .iter()
                .find(|item| item.name == buf)
                .unwrap_or_else(|| panic!("{case}: inherited bounded field"));
            let projects_source = matches!(
                &inherited.value,
                MirOperand::Place(place)
                    if place.base == MirPlaceBase::Local(source_local)
                        && place.projections == vec![MirProjection::Field(buf)]
            );
            assert_eq!(
                projects_source, marked,
                "{case}: a marked view field keeps its view semantics, an unmarked value is rebuilt"
            );
        }
    }
}

#[test]
fn alias_named_record_construction_lowers_through_alias_chain() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let field = Symbol(1);
    let record = types.record([(field, int_ty)]);
    let alias = types.intern(Type::Alias(DefId(1), record));
    let alias_chain = types.intern(Type::Alias(DefId(2), alias));
    let span = Span::default();
    let value =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(9)), ty: Some(int_ty), span };
    let entries = vec![HirObjectField { key: HirObjectKey::Ident(field), value: Some(value.clone()) }];
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(value.clone()),
            target: alias_chain,
            entries: Some(entries.clone()),
        },
        ty: Some(record),
        span,
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder
        .lower_verte(&value, alias_chain, Some(&entries), &expr)
        .expect("alias record lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(builder.blocks.iter().flat_map(|block| &block.statements).any(|statement| matches!(&statement.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Record)));
}

#[test]
fn alias_named_record_without_entries_is_refused() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let record = types.record([(Symbol(1), int_ty)]);
    let alias = types.intern(Type::Alias(DefId(1), record));
    let span = Span::default();
    let source =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(int_ty), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: alias, entries: None },
        ty: Some(record),
        span,
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    assert!(builder.lower_verte(&source, alias, None, &expr).is_none());
    assert!(builder.errors.iter().any(|error| {
        error
            .issue
            .contains("record_construction_without_object_entries")
    }));
}

#[test]
fn alias_named_record_identity_ascription_lowers() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let record = types.record([(Symbol(1), int_ty)]);
    let alias = types.intern(Type::Alias(DefId(1), record));
    let chain = types.intern(Type::Alias(DefId(2), alias));
    let span = Span::default();
    let def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let local = builder.add_test_binding(def, MirType::semantic(record), false);
    for source_ty in [record, alias, chain] {
        let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(def), ty: Some(source_ty), span };
        let expr = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: chain, entries: None },
            ty: Some(chain),
            span,
        };
        let result = builder
            .lower_verte(&source, chain, None, &expr)
            .expect("record identity lowers");
        assert!(matches!(result, MirOperand::Place(place) if place.base == MirPlaceBase::Local(local)));
    }
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
}

#[test]
fn alias_named_collection_identity_ascription_and_incompatible_refusal() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let width = types.intern_index(IndexExpr::Literal(2));
    let array = types.array(int);
    let vector = types.intern(Type::Vector(int, width));
    let set = types.set(int);
    let map = types.map(text, int);
    let ledger = types.ledger(text, int);
    let wrong_array = types.array(text);
    let wrong_vector = types.intern(Type::Vector(text, width));
    let wrong_set = types.set(text);
    let wrong_map = types.map(text, text);
    let wrong_ledger = types.ledger(text, text);
    let span = Span::default();
    for (i, (target, wrong, issue)) in [
        (array, wrong_array, "array_construction_from_non_array_source"),
        (vector, wrong_vector, "vector_construction_from_non_array_source"),
        (set, wrong_set, "set_construction_from_non_array_source"),
        (map, wrong_map, "map_construction_without_object_entries"),
        (ledger, wrong_ledger, "map_construction_without_object_entries"),
    ]
    .into_iter()
    .enumerate()
    {
        let alias = types.intern(Type::Alias(DefId(100 + i as u32), target));
        let chain = types.intern(Type::Alias(DefId(110 + i as u32), alias));
        let def = DefId(17);
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let local = builder.add_test_binding(def, MirType::semantic(target), false);
        for source_ty in [target, alias, chain] {
            let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(def), ty: Some(source_ty), span };
            let expr = HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: chain, entries: None },
                ty: Some(chain),
                span,
            };
            let result = builder
                .lower_verte(&source, chain, None, &expr)
                .expect("identity lowers");
            let MirOperand::Temp(temp) = result else {
                panic!("identity must materialize at the target type");
            };
            assert!(builder.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                matches!(&statement.kind, MirStatementKind::Assign { place, value }
                    if place.base == MirPlaceBase::Temp(temp)
                        && value.ty == MirType::semantic(target)
                        && matches!(&value.kind, MirValueKind::Operand(MirOperand::Place(source_place)) if source_place.base == MirPlaceBase::Local(local)))
            }));
        }
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let source = HirExpression { id: HirId(3), kind: HirExpressionKind::Path(def), ty: Some(wrong), span };
        let expr = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Ascribe { source: Box::new(source.clone()), target: chain, entries: None },
            ty: Some(chain),
            span,
        };
        assert!(
            builder.lower_verte(&source, chain, None, &expr).is_none(),
            "incompatible target {i}"
        );
        assert!(
            builder
                .errors
                .iter()
                .any(|error| error.issue.contains(issue)),
            "incompatible target {i}: {:?}",
            builder.errors
        );
        if target == array {
            builder.errors.clear();
            let source = HirExpression { id: HirId(5), kind: HirExpressionKind::Path(def), ty: Some(target), span };
            let entries = vec![];
            assert!(
                builder
                    .lower_verte(&source, chain, Some(&entries), &expr)
                    .is_none()
            );
            assert!(
                builder
                    .errors
                    .iter()
                    .any(|error| error.issue.contains(issue))
            );
        }
    }
}

#[test]
fn record_copy_with_changes_duplicates_bounded_fields_but_not_ref_views() {
    use radix_types::AccessMarker;
    for marked in [false, true] {
        let mut types = TypeTable::new();
        let int = types.primitive(Primitive::Int);
        let n = types.intern_index(IndexExpr::Literal(2));
        let bounded = types.bounded_array(int, n);
        let field_ty = if marked {
            types.access_marker(AccessMarker::Ref, bounded)
        } else {
            bounded
        };
        let tag = Symbol(1);
        let buf = Symbol(2);
        let record_ty = types.record([(tag, int), (buf, field_ty)]);
        let span = Span::default();
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let def = DefId(17);
        let local = builder.add_test_binding(def, MirType::semantic(record_ty), false);
        let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(def), ty: Some(record_ty), span };
        let override_value =
            HirExpression { id: HirId(2), kind: HirExpressionKind::Literal(HirLiteral::Int(9)), ty: Some(int), span };
        let entries = vec![
            HirObjectField { key: HirObjectKey::Ident(tag), value: Some(override_value) },
            HirObjectField { key: HirObjectKey::Spread(source.clone()), value: None },
        ];
        let expr = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Ascribe {
                source: Box::new(source.clone()),
                target: record_ty,
                entries: Some(entries.clone()),
            },
            ty: Some(record_ty),
            span,
        };
        builder
            .lower_verte(&source, record_ty, Some(&entries), &expr)
            .expect("record copy lowers");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let duplicated = builder.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
            matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Duplicate
                && matches!(call.args.first(), Some(MirOperand::Place(place))
                    if place.base == MirPlaceBase::Local(local) && place.projections == vec![MirProjection::Field(buf)]))
        });
        assert_eq!(duplicated, !marked);
    }
}

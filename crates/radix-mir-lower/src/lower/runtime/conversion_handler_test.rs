use super::*;

fn lower_with_handler(types: &TypeTable, error_ty: TypeId) -> (FunctionBuilder<'_>, Option<MirOperand>) {
    lower_with_handler_result(types, error_ty, types.primitive(Primitive::Int))
}

fn lower_with_handler_result(
    types: &TypeTable,
    error_ty: TypeId,
    result_ty: TypeId,
) -> (FunctionBuilder<'_>, Option<MirOperand>) {
    let mut builder = FunctionBuilder::new(types);
    let span = Span::default();
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let error_block = builder.fresh_block(span);
    let error_ty = MirType::semantic(error_ty);
    let error_place = MirPlace::temp(builder.push_temp(error_ty, span));
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let source = MirOperand::Temp(builder.push_temp(MirType::semantic(text), span));
    let result = builder.lower_handled_conversio(HandledConversio {
        flavor: MirConversionFlavor::Runtime,
        source,
        shape: None,
        source_ty: MirType::semantic(text),
        target: number,
        params: &[],
        return_ty: MirType::semantic(result_ty),
        struct_defaults: Vec::new(),
        handler: HandlerContext {
            error_place,
            error_ty,
            error_block,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: 1,
        },
        span,
    });
    (builder, result)
}

#[test]
fn handled_conversion_refuses_union_helper_channel() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![text, number]));
    let (builder, result) = lower_with_handler(&types, union);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_conversion_into_a_union_handler_requires_error_payload_injection"
    );
    assert!(builder.synthetics.functions.is_empty());
}

#[test]
fn handled_conversion_refuses_aliased_union_helper_channel() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![text, number]));
    let alias = types.intern(Type::Alias(DefId(42), union));
    let (builder, result) = lower_with_handler(&types, alias);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert!(builder.synthetics.functions.is_empty());
}

#[test]
fn handled_conversion_keeps_text_helper_channel() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let (builder, result) = lower_with_handler(&types, text);
    assert!(result.is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
}

#[test]
fn handled_conversion_routes_error_through_typed_temporary() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    for result_ty in [types.primitive(Primitive::Int), types.primitive(Primitive::Void)] {
        let (builder, result) = lower_with_handler_result(&types, text, result_ty);
        assert!(result.is_some());
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let entry = &builder.blocks[0];
        let Some(MirTerminatorKind::TryCall { destination, error_place, error_block, .. }) =
            entry.terminator.as_ref().map(|t| &t.kind)
        else {
            panic!("expected conversion TryCall")
        };
        assert_eq!(destination.is_none(), result_ty == types.primitive(Primitive::Void));
        let block = builder.block(*error_block);
        let [statement] = block.statements.as_slice() else {
            panic!("expected one transfer")
        };
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            panic!("expected assignment")
        };
        assert_ne!(place, error_place);
        assert_eq!(*place, MirPlace::temp(radix_mir::MirTempId(0)));
        assert_eq!(value.ty, MirType::semantic(text));
        let MirPlaceBase::Temp(error_temp) = error_place.base else {
            panic!("expected temporary")
        };
        assert_eq!(value.kind, MirValueKind::Operand(MirOperand::Temp(error_temp)));
        assert!(matches!(
            block.terminator.as_ref().map(|t| &t.kind),
            Some(MirTerminatorKind::Goto(MirBlockId(1)))
        ));
    }
}

#[test]
fn record_genus_conversio_duplicates_bounded_fields_but_not_ref_views() {
    use radix_hir::HirId;
    use radix_types::AccessMarker;
    for marked in [false, true] {
        let mut types = TypeTable::new();
        let int = types.primitive(Primitive::Int);
        let n = types.intern_index(IndexExpr::Literal(4));
        let bounded = types.bounded_array(int, n);
        let field_ty = if marked {
            types.access_marker(AccessMarker::Ref, bounded)
        } else {
            bounded
        };
        let struct_def = DefId(80);
        let struct_ty = types.intern(Type::Struct(struct_def));
        let tag = Symbol(901);
        let buf = Symbol(902);
        let span = Span::default();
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
        let record_ty = types.record([(tag, int), (buf, field_ty)]);
        let mut structs: FxHashMap<DefId, Vec<&HirField>> = FxHashMap::default();
        structs.insert(struct_def, fields.iter().collect());
        let mut builder = FunctionBuilder::new(&types);
        builder.context.body_tables_mut().structs = structs;
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let source_def = DefId(83);
        let _local = builder.add_test_binding(source_def, MirType::semantic(record_ty), false);
        let source =
            HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(record_ty), span };
        let expr = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Conversion {
                source: Box::new(source.clone()),
                target: HirConversionTarget::Type(struct_ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            },
            ty: Some(struct_ty),
            span,
        };
        let result = builder.lower_conversio(&source, struct_ty, &[], None, None, &expr);
        assert!(result.is_some(), "record to genus conversio lowers");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let duplicated = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Duplicate
                    && matches!(call.args.first(), Some(MirOperand::Place(place))
                        if place.projections == vec![MirProjection::Field(buf)]))
            });
        assert_eq!(duplicated, !marked);
    }
}

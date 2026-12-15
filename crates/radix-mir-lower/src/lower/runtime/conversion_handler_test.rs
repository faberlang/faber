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
        faber_served: false,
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

/// Lower a handled conversion under a handler whose slot type is `handler_ty`,
/// returning the builder, the result, and the handler's error slot and block.
fn lower_with_handler_slot(
    types: &TypeTable,
    handler_ty: TypeId,
) -> (FunctionBuilder<'_>, Option<MirOperand>, MirPlace, MirBlockId) {
    let mut builder = FunctionBuilder::new(types);
    builder.context.frozen_mut().enums.conversion_fault = Some(DefId(77));
    let span = Span::default();
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let error_block = builder.fresh_block(span);
    let handler_ty = MirType::semantic(handler_ty);
    let error_place = MirPlace::temp(builder.push_temp(handler_ty, span));
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let source = MirOperand::Temp(builder.push_temp(MirType::semantic(text), span));
    let result = builder.lower_handled_conversio(HandledConversio {
        flavor: MirConversionFlavor::Runtime,
        source,
        shape: None,
        source_ty: MirType::semantic(text),
        faber_served: false,
        target: number,
        params: &[],
        return_ty: MirType::semantic(number),
        struct_defaults: Vec::new(),
        handler: HandlerContext {
            error_place: error_place.clone(),
            error_ty: handler_ty,
            error_block,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: 1,
        },
        span,
    });
    (builder, result, error_place, error_block)
}

/// A union catch slot (`ConversioFault ∪ int`) takes the conversion's nominal payload:
/// the helper carries the member channel and the error edge widens the member
/// into the union slot, like a failable call's member payload does.
#[test]
fn handled_conversion_widens_fault_payload_into_union_handler() {
    let mut types = TypeTable::new();
    let fault = types.intern(Type::Enum(DefId(77)));
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![fault, number]));
    let (builder, result, error_place, error_block) = lower_with_handler_slot(&types, union);
    assert!(result.is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
    assert_eq!(
        builder.synthetics.functions[0].error_ty,
        Some(MirType::semantic(fault)),
        "the helper carries the payload member, not the handler union"
    );
    let transfers = assigned_error_edge(&builder, &error_place);
    assert_eq!(transfers.len(), 1, "one widen into the union slot");
    assert_eq!(transfers[0].1, MirType::semantic(fault));
    assert!(has_goto(&builder, transfers[0].0, error_block));
}

/// An alias over a union slot takes the same member-widening edge.
#[test]
fn handled_conversion_widens_payload_into_aliased_union_handler() {
    let mut types = TypeTable::new();
    let fault = types.intern(Type::Enum(DefId(77)));
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![fault, number]));
    let alias = types.intern(Type::Alias(DefId(42), union));
    let (builder, result, error_place, error_block) = lower_with_handler_slot(&types, alias);
    assert!(result.is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
    assert_eq!(builder.synthetics.functions[0].error_ty, Some(MirType::semantic(fault)));
    let transfers = assigned_error_edge(&builder, &error_place);
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].1, MirType::semantic(fault));
    assert!(has_goto(&builder, transfers[0].0, error_block));
}

/// A union slot without the payload member still refuses at the handler edge.
#[test]
fn handled_conversion_refuses_union_handler_without_payload_member() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    types.intern(Type::Enum(DefId(77)));
    let nothing = types.primitive(Primitive::String);
    let union = types.intern(Type::Union(vec![number, nothing]));
    let (builder, result, _error_place, _error_block) = lower_with_handler_slot(&types, union);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_throw_into_a_union_handler_requires_a_union_member"
    );
    assert!(builder.synthetics.functions.is_empty());
}

/// Lower a handled conversion whose operand type is `source_ty` under a handler
/// whose slot type is `handler_ty`, registering `sermo_def` as the `sermo`
/// channel struct and marking the source faber-served per `faber_served`.
/// Returns the builder, the result, the handler's error slot, and the handler's
/// error block.
fn lower_source_with_handler_slot(
    types: &TypeTable,
    handler_ty: TypeId,
    source_ty: TypeId,
    sermo_def: DefId,
    faber_served: bool,
) -> (FunctionBuilder<'_>, Option<MirOperand>, MirPlace, MirBlockId) {
    let mut builder = FunctionBuilder::new(types);
    builder.context.frozen_mut().channels.sermo = Some(sermo_def);
    let span = Span::default();
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let error_block = builder.fresh_block(span);
    let handler_ty = MirType::semantic(handler_ty);
    let error_place = MirPlace::temp(builder.push_temp(handler_ty, span));
    let source = MirOperand::Temp(builder.push_temp(MirType::semantic(source_ty), span));
    let number = types.primitive(Primitive::Int);
    let result = builder.lower_handled_conversio(HandledConversio {
        flavor: MirConversionFlavor::Runtime,
        source,
        shape: None,
        source_ty: MirType::semantic(source_ty),
        faber_served,
        target: number,
        params: &[],
        return_ty: MirType::semantic(number),
        struct_defaults: Vec::new(),
        handler: HandlerContext {
            error_place: error_place.clone(),
            error_ty: handler_ty,
            error_block,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: 1,
        },
        span,
    });
    (builder, result, error_place, error_block)
}

/// A `sermo` source served directly by a visible Faber `ad` route takes the
/// checker's text failure payload (`check_sermo_failure_channel` routes it
/// through `check_text_failure_channel`): the helper carries the `string`
/// member and widens it into a union slot that holds no `valor` member.
#[test]
fn handled_sermo_conversion_served_by_route_takes_text_payload_into_union_handler() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![text, number]));
    let sermo_def = DefId(7);
    let sermo = types.intern(Type::Struct(sermo_def));
    let (builder, result, error_place, error_block) =
        lower_source_with_handler_slot(&types, union, sermo, sermo_def, true);
    assert!(result.is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
    assert_eq!(
        builder.synthetics.functions[0].error_ty,
        Some(MirType::semantic(text)),
        "the faber-served sermo helper carries the text payload, not valor"
    );
    let transfers = assigned_error_edge(&builder, &error_place);
    assert_eq!(transfers.len(), 1, "one widen into the union slot");
    assert_eq!(transfers[0].1, MirType::semantic(text));
    assert!(has_goto(&builder, transfers[0].0, error_block));
}

/// A `sermo` source no visible Faber handler serves keeps the checker's
/// `valor` payload: the helper carries the `valor` member into a union slot
/// that holds it.
#[test]
fn handled_sermo_conversion_keeps_valor_payload_into_union_handler() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let valor = types.primitive(Primitive::Value);
    let union = types.intern(Type::Union(vec![valor, number]));
    let sermo_def = DefId(7);
    let sermo = types.intern(Type::Struct(sermo_def));
    let (builder, result, error_place, error_block) =
        lower_source_with_handler_slot(&types, union, sermo, sermo_def, false);
    assert!(result.is_some());
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
    assert_eq!(
        builder.synthetics.functions[0].error_ty,
        Some(MirType::semantic(valor)),
        "the unserved sermo helper carries the valor payload"
    );
    let transfers = assigned_error_edge(&builder, &error_place);
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].1, MirType::semantic(valor));
    assert!(has_goto(&builder, transfers[0].0, error_block));
}

/// A `sermo` source no visible Faber handler serves still refuses a union slot
/// without its `valor` member at the handler edge.
#[test]
fn handled_sermo_conversion_refuses_union_handler_without_valor_member() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![text, number]));
    let sermo_def = DefId(7);
    let sermo = types.intern(Type::Struct(sermo_def));
    let (builder, result, _error_place, _error_block) =
        lower_source_with_handler_slot(&types, union, sermo, sermo_def, false);
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_throw_into_a_union_handler_requires_a_union_member"
    );
    assert!(builder.synthetics.functions.is_empty());
}

/// Assign statements targeting `place` anywhere in the function, with the
/// owning block's id and the assigned value's type, in block order.
fn assigned_error_edge(builder: &FunctionBuilder<'_>, place: &MirPlace) -> Vec<(MirBlockId, MirType)> {
    builder
        .blocks
        .iter()
        .flat_map(|block| {
            block
                .statements
                .iter()
                .filter_map(move |statement| match &statement.kind {
                    MirStatementKind::Assign { place: dest, value } if dest == place => Some((block.id, value.ty)),
                    _ => None,
                })
        })
        .collect()
}

fn has_goto(builder: &FunctionBuilder<'_>, from: MirBlockId, to: MirBlockId) -> bool {
    builder
        .block(from)
        .terminator
        .as_ref()
        .is_some_and(|terminator| matches!(terminator.kind, MirTerminatorKind::Goto(target) if target == to))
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

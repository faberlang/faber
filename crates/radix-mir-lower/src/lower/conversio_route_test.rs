//! `conversio_route` lowering pins: the emitted CFG of the three `ordo` rows
//! and the failure routing of `fail_with_textus`.
//!
//! Hand-built HIR drives `lower_conversio_route` on an isolated builder, the
//! same style as `path_test.rs` and `control_test.rs`: a literal source for
//! `numerus ↦ Ordo`, a unit-variant path source for `Ordo ↦ …` (the context
//! maps `LoweringContextMaps` fills for an analyzed indexed enum), and route
//! members exactly as `ordo_route_members` produces them, duplicate
//! discriminants already suppressed to `value: None`.
//!
//! The pins assert identity, never prose: the ordered equality chain probes
//! one block per carried discriminant and writes one shared result temp, the
//! recovery constructs only on the miss edge, and a miss without `⊥` routes
//! the pre-interned no-member payload through the declared error channel, the
//! innermost handler, the innermost trap, or a runtime panic — never silently.
//! End-to-end behavior belongs to the `conversio/ordo-conversio` and
//! `conversio/conversio-functio` corpus exempla.

use super::*;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};

/// A fresh builder with an open entry block and unit-variant path metadata for
/// every `(variant, ordo)` pair: `variant_parents` plus empty `variant_fields`
/// is what makes a fieldless variant path lower to a construct.
fn route_builder<'a>(types: &'a TypeTable, unit_variants: &[(DefId, DefId)]) -> FunctionBuilder<'a> {
    let mut builder = FunctionBuilder::new(types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.context.frozen_mut().enums.variant_parents = FxHashMap::from_iter(unit_variants.iter().copied());
    builder.context.variant_fields = Arc::new(FxHashMap::from_iter(
        unit_variants
            .iter()
            .map(|&(variant, _)| (variant, Vec::new())),
    ));
    builder
}

/// A typed expression shell: the route reader consults only `ty` and `span`.
fn typed_shell(id: HirId, ty: TypeId, kind: HirExpressionKind) -> HirExpression {
    HirExpression { id, kind, ty: Some(ty), span: Span::default() }
}

fn route_member(variant: DefId, name: Symbol, value: Option<i64>) -> HirEnumConversionMember {
    HirEnumConversionMember { variant, name, value }
}

/// Blocks whose terminator branches on one chain probe.
fn branch_count(builder: &FunctionBuilder<'_>) -> usize {
    builder
        .blocks
        .iter()
        .filter(|block| {
            matches!(
                block.terminator.as_ref().map(|terminator| &terminator.kind),
                Some(MirTerminatorKind::Branch { .. })
            )
        })
        .count()
}

/// Operand writes that landed in `place`, in block allocation order.
fn assigned_operands(builder: &FunctionBuilder<'_>, place: &MirPlace) -> Vec<MirOperand> {
    builder
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { place: target, value } if target == place => match &value.kind {
                MirValueKind::Operand(operand) => Some(operand.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// How many fieldless `EnumVariant(variant)` constructions were emitted.
fn unit_variant_constructs(builder: &FunctionBuilder<'_>, variant: DefId) -> usize {
    builder
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Construct { aggregate, .. }
                    if matches!(&aggregate.kind, MirAggregateKind::EnumVariant(v) if *v == variant)
                        && matches!(&aggregate.fields, MirAggregateFields::Ordered(fields) if fields.is_empty())
            )
        })
        .count()
}

/// Whether some block ends in the given terminator kind (matched by closure).
fn has_terminator(builder: &FunctionBuilder<'_>, matches_kind: impl Fn(&MirTerminatorKind) -> bool) -> bool {
    builder.blocks.iter().any(|block| {
        block
            .terminator
            .as_ref()
            .is_some_and(|terminator| matches_kind(&terminator.kind))
    })
}

const ORDO: DefId = DefId(50);
const FIRST: DefId = DefId(51);
const SUPPRESSED: DefId = DefId(52);
const LAST: DefId = DefId(53);
const RECOVERY_VARIANT: DefId = DefId(54);
const NAME_FIRST: Symbol = Symbol(61);
const NAME_LAST: Symbol = Symbol(62);

/// `numerus ↦ Ordo ⊥ recovery`: one probe per carried discriminant, the
/// suppressed duplicate emits nothing, every surviving edge writes the same
/// result temp, and the recovery constructs only on the miss edge.
#[test]
fn int_to_enum_skips_suppressed_duplicates_and_joins_through_one_result_temp() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let int_ty = types.primitive(Primitive::Int);
    let mut builder = route_builder(&types, &[(FIRST, ORDO), (LAST, ORDO), (RECOVERY_VARIANT, ORDO)]);
    let source = typed_shell(HirId(1), int_ty, HirExpressionKind::Literal(HirLiteral::Int(3)));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::FromInt,
        members: vec![
            route_member(FIRST, NAME_FIRST, Some(0)),
            route_member(SUPPRESSED, Symbol(63), None),
            route_member(LAST, NAME_LAST, Some(5)),
        ],
    };
    let recovery = typed_shell(HirId(2), enum_ty, HirExpressionKind::Path(RECOVERY_VARIANT));

    let result = builder.lower_conversio_route(
        &source,
        &route,
        Some(&recovery),
        &typed_shell(HirId(3), enum_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    let Some(MirOperand::Place(result_place)) = result else {
        panic!("the route must return its shared result place");
    };
    assert_eq!(branch_count(&builder), 2, "a duplicate suppressed to value None emits no probe");
    assert_eq!(unit_variant_constructs(&builder, SUPPRESSED), 0);
    assert_eq!(
        unit_variant_constructs(&builder, RECOVERY_VARIANT),
        1,
        "the recovery evaluates only on the miss edge"
    );
    assert_eq!(
        assigned_operands(&builder, &result_place).len(),
        3,
        "two member edges plus the recovery write one temp"
    );
    assert!(builder.current_is_open(), "a reaching edge leaves the join selected");
}

/// `numerus ↦ Ordo` without `⊥` in a body with a declared error channel: the
/// miss returns the pre-interned no-member payload through that channel.
#[test]
fn int_to_enum_miss_routes_the_payload_through_the_declared_error_channel() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let int_ty = types.primitive(Primitive::Int);
    let text_ty = types.primitive(Primitive::String);
    let mut builder = route_builder(&types, &[]);
    builder.signature.error_ty = Some(MirType::semantic(text_ty));
    let source = typed_shell(HirId(1), int_ty, HirExpressionKind::Literal(HirLiteral::Int(9)));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::FromInt,
        members: vec![route_member(FIRST, NAME_FIRST, Some(0))],
    };

    let result = builder.lower_conversio_route(
        &source,
        &route,
        None,
        &typed_shell(HirId(2), enum_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(result.is_some(), "the matching edge still yields the result temp");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    let payload = MirOperand::Constant(MirConstant::String(builder.context.diagnostics.ordo_no_member));
    assert!(
        has_terminator(
            &builder,
            |kind| matches!(kind, MirTerminatorKind::ReturnError(operand) if *operand == payload)
        ),
        "the miss must return the no-member payload through the declared channel"
    );
    assert!(builder.current_is_open());
}

/// A failed authored numeric conversion becomes a failable helper whose error type is
/// the `trapped<R, T>` thrown slot, and its `TryCall` edge writes the tagged error result.
#[test]
fn explicit_conversion_inside_a_trap_uses_the_checker_selected_thrown_type() {
    let mut types = TypeTable::new();
    let source_ty = types.primitive(Primitive::Int);
    let target_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let error_ty = types.primitive(Primitive::String);
    let trapped_def = DefId(80);
    let trapped_base = types.intern(Type::Enum(trapped_def));
    let trapped_ty = types.intern(Type::Applied(
        trapped_base,
        vec![
            radix_types::AppliedArg::Type(target_ty),
            radix_types::AppliedArg::Type(error_ty),
        ],
    ));
    let thrown_variant = DefId(82);
    let mut builder = route_builder(&types, &[]);
    let thrown_field = Symbol(0);
    builder.context.variant_fields = Arc::new(FxHashMap::from_iter([(thrown_variant, vec![thrown_field])]));
    let handler_error_place = MirPlace::temp(builder.push_temp(MirType::semantic(error_ty), Span::default()));
    let handler_error_block = builder.fresh_block(Span::default());
    builder
        .scopes
        .push_handler(handler_error_place.clone(), MirType::semantic(error_ty), handler_error_block);
    let destination = MirPlace::temp(builder.push_temp(MirType::semantic(trapped_ty), Span::default()));
    let join_block = builder.fresh_block(Span::default());
    let trap = builder.scopes.next_trap_context(
        destination,
        join_block,
        TrapCarrier::Tagged { ty: MirType::semantic(trapped_ty), returned_variant: DefId(81), thrown_variant },
        0,
    );
    builder.scopes.push_trap(trap);
    let source = typed_shell(HirId(1), source_ty, HirExpressionKind::Literal(HirLiteral::Int(200)));
    let expr = typed_shell(HirId(2), target_ty, HirExpressionKind::Literal(HirLiteral::Int(0)));

    let result = builder.lower_conversio(&source, target_ty, &[], None, None, &expr);

    assert!(result.is_some(), "the conversion helper call must yield its success result");
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
    assert_eq!(builder.synthetics.functions[0].error_ty, Some(MirType::semantic(error_ty)));
    assert!(
        builder.blocks.iter().any(|block| {
            matches!(
                block.terminator.as_ref().map(|terminator| &terminator.kind),
                Some(MirTerminatorKind::TryCall { callee: MirCallee::Function(id), .. })
                    if *id == builder.synthetics.functions[0].id
            )
        }),
        "the conversion helper must use the common recoverable-call edge"
    );
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Construct { aggregate, .. }
                        if matches!(aggregate.kind, MirAggregateKind::EnumVariant(variant) if variant == thrown_variant)
                )
            }),
        "the captured error must construct the thrown variant"
    );
    assert!(assigned_operands(&builder, &handler_error_place).is_empty());
    assert!(
        !builder.blocks.iter().any(|block| {
            matches!(
                block.terminator.as_ref().map(|terminator| &terminator.kind),
                Some(MirTerminatorKind::TryCall { error_block, .. }) if *error_block == handler_error_block
            )
        }),
        "the deeper trap must own the failure rather than the outer handler"
    );
}

/// A tensor-valued authored conversion inside a trap uses the checker's `textus` thrown
/// payload and failable helper route.
#[test]
fn tensor_conversion_inside_a_trap_uses_the_checker_selected_thrown_type() {
    let mut types = TypeTable::new();
    let source_element = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16));
    let target_element = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let shape = types.intern_index(IndexExpr::Literal(2));
    let source_ty = types.intern(Type::Tensor(source_element, shape));
    let target_ty = types.intern(Type::Tensor(target_element, shape));
    let error_ty = types.primitive(Primitive::String);
    let trapped_def = DefId(80);
    let trapped_base = types.intern(Type::Enum(trapped_def));
    let trapped_ty = types.intern(Type::Applied(
        trapped_base,
        vec![AppliedArg::Type(target_ty), AppliedArg::Type(error_ty)],
    ));
    let thrown_variant = DefId(82);
    let mut builder = route_builder(&types, &[]);
    let binding = DefId(90);
    let local = MirLocalId(0);
    builder.storage.locals.push(MirLocalDecl {
        id: local,
        name: None,
        ty: MirType::semantic(source_ty),
        mutable: false,
        span: Span::default(),
    });
    builder
        .bindings
        .insert(binding, LocalBinding { local, ty: MirType::semantic(source_ty) });
    let thrown_field = Symbol(0);
    builder.context.variant_fields = Arc::new(FxHashMap::from_iter([(thrown_variant, vec![thrown_field])]));
    let handler_error_place = MirPlace::temp(builder.push_temp(MirType::semantic(error_ty), Span::default()));
    let handler_error_block = builder.fresh_block(Span::default());
    builder
        .scopes
        .push_handler(handler_error_place.clone(), MirType::semantic(error_ty), handler_error_block);
    let destination = MirPlace::temp(builder.push_temp(MirType::semantic(trapped_ty), Span::default()));
    let join_block = builder.fresh_block(Span::default());
    let trap = builder.scopes.next_trap_context(
        destination,
        join_block,
        TrapCarrier::Tagged { ty: MirType::semantic(trapped_ty), returned_variant: DefId(81), thrown_variant },
        0,
    );
    builder.scopes.push_trap(trap);
    let source = typed_shell(HirId(1), source_ty, HirExpressionKind::Path(binding));
    let expr = typed_shell(HirId(2), target_ty, HirExpressionKind::Literal(HirLiteral::Int(0)));

    let result = builder.lower_conversio(&source, target_ty, &[], None, None, &expr);

    assert!(
        result.is_some(),
        "the tensor conversion helper call must yield its success result"
    );
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(builder.synthetics.functions.len(), 1);
    assert_eq!(builder.synthetics.functions[0].params[0].ty, MirType::semantic(source_ty));
    assert_eq!(builder.synthetics.functions[0].error_ty, Some(MirType::semantic(error_ty)));
    assert!(
        builder.blocks.iter().any(|block| {
            matches!(
                block.terminator.as_ref().map(|terminator| &terminator.kind),
                Some(MirTerminatorKind::TryCall { callee: MirCallee::Function(id), .. })
                    if *id == builder.synthetics.functions[0].id
            )
        }),
        "tensor conversion helper must use the common recoverable-call edge"
    );
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Construct { aggregate, .. }
                        if matches!(aggregate.kind, MirAggregateKind::EnumVariant(variant) if variant == thrown_variant)
                )
            }),
        "the captured tensor conversion error must construct the thrown variant"
    );
    assert!(assigned_operands(&builder, &handler_error_place).is_empty());
}

/// A miss with neither `⊥`, a channel, a handler, nor a trap: the miss edge
/// panics at runtime with the payload and seals itself unreachable.
#[test]
fn int_to_enum_miss_without_recovery_or_channel_emits_a_runtime_panic() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let int_ty = types.primitive(Primitive::Int);
    let mut builder = route_builder(&types, &[]);
    let source = typed_shell(HirId(1), int_ty, HirExpressionKind::Literal(HirLiteral::Int(9)));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::FromInt,
        members: vec![route_member(FIRST, NAME_FIRST, Some(0))],
    };

    builder.lower_conversio_route(
        &source,
        &route,
        None,
        &typed_shell(HirId(2), enum_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    let payload = MirOperand::Constant(MirConstant::String(builder.context.diagnostics.ordo_no_member));
    let panics_and_seals = builder.blocks.iter().any(|block| {
        let panics = block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
                    if args == &[payload.clone()]
            )
        });
        let seals = matches!(
            block.terminator.as_ref().map(|terminator| &terminator.kind),
            Some(MirTerminatorKind::Unreachable)
        );
        panics && seals
    });
    assert!(panics_and_seals, "the miss must panic with the payload and end unreachable");
}

/// A miss inside an active handler: the payload is stored into the handler's
/// error place and control jumps to its error block.
#[test]
fn int_to_enum_miss_inside_a_handler_stores_the_payload_and_jumps_to_the_error_block() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let int_ty = types.primitive(Primitive::Int);
    let text_ty = types.primitive(Primitive::String);
    let mut builder = route_builder(&types, &[]);
    let error_place = MirPlace::temp(builder.push_temp(MirType::semantic(text_ty), Span::default()));
    let error_block = builder.fresh_block(Span::default());
    builder
        .scopes
        .push_handler(error_place.clone(), MirType::semantic(text_ty), error_block);
    let source = typed_shell(HirId(1), int_ty, HirExpressionKind::Literal(HirLiteral::Int(9)));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::FromInt,
        members: vec![route_member(FIRST, NAME_FIRST, Some(0))],
    };

    builder.lower_conversio_route(
        &source,
        &route,
        None,
        &typed_shell(HirId(2), enum_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    let payload = MirOperand::Constant(MirConstant::String(builder.context.diagnostics.ordo_no_member));
    assert_eq!(assigned_operands(&builder, &error_place), vec![payload]);
    assert!(has_terminator(
        &builder,
        |kind| matches!(kind, MirTerminatorKind::Goto(target) if *target == error_block)
    ));
}

/// `fail_with_textus` at a raw-error trap boundary: the payload is stored
/// unwrapped into the trap destination, the edge joins the trap's join block,
/// and the boundary learns that an error path exists.
#[test]
fn text_failure_routes_to_the_innermost_trap_and_stores_the_raw_payload() {
    let types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let mut builder = route_builder(&types, &[]);
    let destination = MirPlace::temp(builder.push_temp(MirType::semantic(text_ty), Span::default()));
    let join_block = builder.fresh_block(Span::default());
    let resource_depth = builder.scopes.resource_scopes.len();
    let trap = builder
        .scopes
        .next_trap_context(destination.clone(), join_block, TrapCarrier::RawError, resource_depth);
    builder.scopes.push_trap(trap);
    let payload = MirOperand::Constant(MirConstant::String(Symbol(77)));

    builder.fail_with_textus(payload.clone(), Span::default());

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(assigned_operands(&builder, &destination), vec![payload]);
    assert!(has_terminator(
        &builder,
        |kind| matches!(kind, MirTerminatorKind::Goto(target) if *target == join_block)
    ));
    assert!(
        builder.storage.frontier.current().is_none(),
        "routing the failure seals the emission frontier"
    );
    assert!(
        builder
            .scopes
            .traps
            .last()
            .is_some_and(|trap| trap.error_paths),
        "the boundary must record that an error edge joined it"
    );
}

/// `Ordo ↦ textus`: every member (string-valued ones included, their
/// discriminants absent) is probed by a fieldless variant construction and the
/// member names are written into the shared result temp.
#[test]
fn enum_to_string_probes_unit_variants_and_writes_member_names() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let text_ty = types.primitive(Primitive::String);
    let mut builder = route_builder(&types, &[(FIRST, ORDO), (LAST, ORDO)]);
    let source = typed_shell(HirId(1), enum_ty, HirExpressionKind::Path(FIRST));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::ToString,
        members: vec![
            route_member(FIRST, NAME_FIRST, None),
            route_member(LAST, NAME_LAST, None),
        ],
    };

    let result = builder.lower_conversio_route(
        &source,
        &route,
        None,
        &typed_shell(HirId(2), text_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(branch_count(&builder), 2, "every member is probed, discriminant or not");
    // One construct for the source path plus one probe per member.
    assert_eq!(unit_variant_constructs(&builder, FIRST), 2);
    assert_eq!(unit_variant_constructs(&builder, LAST), 1);
    let Some(MirOperand::Place(result_place)) = result else {
        panic!("the route must return its shared result place");
    };
    assert_eq!(
        assigned_operands(&builder, &result_place),
        vec![
            MirOperand::Constant(MirConstant::String(NAME_FIRST)),
            MirOperand::Constant(MirConstant::String(NAME_LAST)),
        ]
    );
    assert!(builder.current_is_open());
}

/// `Ordo ↦ numerus`: the declared discriminants are written in declaration
/// order and the analyzed-table miss edge is unreachable, not failing.
#[test]
fn enum_to_int_writes_each_declared_discriminant() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let int_ty = types.primitive(Primitive::Int);
    let mut builder = route_builder(&types, &[(FIRST, ORDO), (LAST, ORDO)]);
    let source = typed_shell(HirId(1), enum_ty, HirExpressionKind::Path(FIRST));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::ToInt,
        members: vec![
            route_member(FIRST, NAME_FIRST, Some(2)),
            route_member(LAST, NAME_LAST, Some(-3)),
        ],
    };

    let result = builder.lower_conversio_route(
        &source,
        &route,
        None,
        &typed_shell(HirId(2), int_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
    assert_eq!(branch_count(&builder), 2);
    let Some(MirOperand::Place(result_place)) = result else {
        panic!("the route must return its shared result place");
    };
    assert_eq!(
        assigned_operands(&builder, &result_place),
        vec![
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(-3))
        ]
    );
    assert!(
        has_terminator(&builder, |kind| matches!(kind, MirTerminatorKind::Unreachable)),
        "a miss on an infallible row ends unreachable"
    );
    assert!(builder.current_is_open());
}

/// `Ordo ↦ numerus` trusts the analyzed table: a member without a
/// discriminant stops lowering silently, by contract, without a diagnostic.
#[test]
fn enum_to_int_with_a_missing_discriminant_stops_lowering_without_a_diagnostic() {
    let mut types = TypeTable::new();
    let enum_ty = types.intern(Type::Enum(ORDO));
    let int_ty = types.primitive(Primitive::Int);
    let mut builder = route_builder(&types, &[(FIRST, ORDO)]);
    let source = typed_shell(HirId(1), enum_ty, HirExpressionKind::Path(FIRST));
    let route = HirConversionRoute::Enum {
        row: HirEnumConversionRow::ToInt,
        members: vec![route_member(FIRST, NAME_FIRST, None)],
    };

    let result = builder.lower_conversio_route(
        &source,
        &route,
        None,
        &typed_shell(HirId(2), int_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
    );

    assert!(result.is_none(), "a malformed table stops lowering");
    assert!(
        builder.errors.is_empty(),
        "the trust in the analyzed table is silent by contract"
    );
}

#[test]
fn union_handler_widens_text_failure_on_error_edge() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = types.intern(Type::Union(vec![text, number]));
    let mut builder = route_builder(&types, &[]);
    let span = Span::default();
    let place = MirPlace::temp(builder.push_temp(MirType::semantic(union), span));
    let error_block = builder.fresh_block(span);
    builder.scopes.handlers.push(HandlerContext {
        error_place: place.clone(),
        error_ty: MirType::semantic(union),
        error_block,
        resource_locals: Vec::new(),
        resource_temps: Vec::new(),
        depth: 1,
    });
    builder.fail_with_textus(MirOperand::Constant(MirConstant::String(Symbol(77))), span);
    assert!(builder.errors.is_empty());
    assert_eq!(assigned_operands(&builder, &place).len(), 1);
    assert!(has_terminator(
        &builder,
        |kind| matches!(kind, MirTerminatorKind::Goto(target) if *target == error_block)
    ));
}

#[test]
fn union_handler_call_widens_member_but_preserves_union_payload() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let unit = types.primitive(Primitive::Void);
    let union = types.intern(Type::Union(vec![text, number]));
    for (error_ty, direct, result_ty) in [(text, false, unit), (text, false, number), (union, true, unit)] {
        let mut builder = route_builder(&types, &[]);
        let span = Span::default();
        let place = MirPlace::temp(builder.push_temp(MirType::semantic(union), span));
        let error_block = builder.fresh_block(span);
        builder.scopes.handlers.push(HandlerContext {
            error_place: place.clone(),
            error_ty: MirType::semantic(union),
            error_block,
            resource_locals: Vec::new(),
            resource_temps: Vec::new(),
            depth: 1,
        });
        builder.lower_failable_call(
            MirCallee::Function(radix_mir::MirFunctionId(1)),
            vec![],
            MirType::semantic(result_ty),
            MirType::semantic(error_ty),
            None,
            span,
        );
        assert!(builder.errors.is_empty());
        let stores = assigned_operands(&builder, &place);
        assert_eq!(stores.len(), usize::from(!direct));
        if !direct {
            let MirOperand::Temp(temp) = stores[0] else {
                panic!("member must be copied from call error temp")
            };
            assert!(has_terminator(&builder, |kind| matches!(kind,
                MirTerminatorKind::TryCall { error_place, .. } if *error_place == MirPlace::temp(temp))));
            assert!(has_terminator(&builder, |kind| matches!(kind,
                MirTerminatorKind::Goto(target) if *target == error_block)));
            assert!(
                builder
                    .blocks
                    .iter()
                    .flat_map(|block| &block.statements)
                    .any(|stmt| matches!(
                        &stmt.kind, MirStatementKind::Assign { place: dest, value }
                            if *dest == place && value.ty == MirType::semantic(text)
                    ))
            );
        }
        assert_eq!(
            has_terminator(
                &builder,
                |kind| matches!(kind, MirTerminatorKind::TryCall { error_block: target, .. } if *target == error_block)
            ),
            direct
        );
    }
}

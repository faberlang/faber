use super::{DefId, Interner, ValidatedMir};
use radix_diagnostics::DiagnosticId;
use radix_lexer::Span;
use radix_mir::device::{
    LosslessMirCompanionEntry, MirCompanionDerivativeKind, MirCompanionMap,
    MirCompanionSelectedInput,
};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirProgram, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext,
};
use radix_types::{Primitive, TypeTable};

#[test]
fn tuple_trace_rejects_unsupported_projection_as_copy() {
    use radix_mir::{
        MirLocalId, MirOperand, MirPlace, MirProjection, MirStatement, MirStatementKind, MirTempId,
        MirValue, MirValueId, MirValueKind,
    };
    let span = Span::default();
    let local = MirLocalId(0);
    let temp = MirTempId(0);
    let assign = |id, operand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(local),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Operand(operand),
                ty: MirType::semantic(TypeTable::new().primitive(Primitive::Int)),
                span,
            },
        },
        span,
    };
    let mut function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![assign(0, MirOperand::Temp(temp))],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(TypeTable::new().primitive(Primitive::Int)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let mut trace = super::FlowTrace::default();
    trace.set_temp(temp, [super::Origin::Tuple(temp)].into());
    trace.statement(&function.blocks[0].statements[0]);
    assert_eq!(trace.local(local), [super::Origin::Tuple(temp)].into());
    function.blocks[0].statements.push(assign(
        1,
        MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Temp(temp),
            projections: vec![MirProjection::SharedCell],
        }),
    ));
    trace.statement(&function.blocks[0].statements[1]);
    assert_eq!(trace.local(local), [super::Origin::Unknown].into());
    function.blocks[0].statements.push(assign(
        2,
        MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Temp(temp),
            projections: vec![MirProjection::Index(MirOperand::Constant(
                radix_mir::MirConstant::Int(1),
            ))],
        }),
    ));
    trace.statement(&function.blocks[0].statements[2]);
    assert_eq!(trace.local(local), [super::Origin::Element(temp, 1)].into());
}

#[test]
fn training_identity_requires_whole_local() {
    use radix_mir::{MirLocalId, MirOperand, MirPlace, MirProjection};
    let local = MirLocalId(3);
    let plain = MirOperand::Place(MirPlace::local(local));
    assert_eq!(super::whole_operand_local(&plain), Some(local));
    let mut interner = Interner::new();
    for projection in [
        MirProjection::Field(interner.intern("left")),
        MirProjection::Field(interner.intern("right")),
        MirProjection::SharedCell,
    ] {
        let projected = MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Local(local),
            projections: vec![projection],
        });
        assert_eq!(super::whole_operand_local(&projected), None);
    }
}

#[test]
fn tuple_return_rejects_untraceable_fields_without_shifting_slots() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirConstant,
        MirLocalId, MirOperand, MirPlace, MirProjection, MirStatement, MirStatementKind, MirTempId,
    };
    let span = Span::default();
    let ty = MirType::semantic(TypeTable::new().primitive(Primitive::Int));
    let temp = MirTempId(0);
    let item = MirAggregateItem::Operand;
    let plain = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let mut function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::temp(temp),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tuple,
                        ty,
                        fields: MirAggregateFields::Ordered(vec![
                            item(plain.clone()),
                            item(plain.clone()),
                        ]),
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(temp))),
                span,
            },
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    assert_eq!(
        super::tuple_return_locals(&function),
        Some(vec![MirLocalId(1), MirLocalId(1)])
    );
    let MirStatementKind::Construct { aggregate, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    aggregate.fields = MirAggregateFields::Ordered(vec![
        item(MirOperand::Constant(MirConstant::Int(0))),
        item(plain.clone()),
    ]);
    assert_eq!(super::tuple_return_locals(&function), None);
    let MirStatementKind::Construct { aggregate, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    aggregate.fields = MirAggregateFields::Ordered(vec![
        item(MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
            projections: vec![MirProjection::SharedCell],
        })),
        item(plain),
    ]);
    assert_eq!(super::tuple_return_locals(&function), None);
}

#[test]
fn projected_companion_selection_preserves_refusal_gate() {
    use radix_mir::{
        MirCallee, MirLocalId, MirOperand, MirPlace, MirProjection, MirStatement, MirStatementKind,
    };
    let span = Span::default();
    let mut interner = Interner::new();
    let field = interner.intern("weight");
    let mut types = TypeTable::new();
    let ty = types.primitive(Primitive::Int);
    let record_ty = types.record([(field, ty)]);
    let local = MirLocalId(0);
    let call = |source, arg| MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::definition(DefId(source)),
            args: vec![arg],
        },
        span,
    };
    let mut entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![call(
                11,
                MirOperand::Place(MirPlace {
                    base: radix_mir::MirPlaceBase::Local(local),
                    projections: vec![MirProjection::Field(field)],
                }),
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let program = MirProgram { functions: vec![] };
    let mut companions = MirCompanionMap::default();
    companions.insert(LosslessMirCompanionEntry {
        primal: DefId(10),
        companion: DefId(11),
        derivative: MirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: vec![MirCompanionSelectedInput {
            param: DefId(12),
            position: 0,
            ty,
            gradient_slot: 0,
            gradient_plan: None,
        }],
        selected_outputs: vec![],
        device_resident: true,
    });
    companions.insert(LosslessMirCompanionEntry {
        primal: DefId(20),
        companion: DefId(21),
        derivative: MirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: vec![MirCompanionSelectedInput {
            param: DefId(22),
            position: 0,
            ty: record_ty,
            gradient_slot: 0,
            gradient_plan: None,
        }],
        selected_outputs: vec![],
        device_resident: true,
    });
    let validated = ValidatedMir::new(
        MirProgram { functions: vec![] },
        MirValidationContext::new(&types),
    )
    .expect("empty program validates");
    let _calls = super::companion_calls(
        &entry,
        &program,
        &companions,
        &super::tuple_flow(&entry),
        &validated,
    );
    assert!(
        super::record_carried_training(&entry, &validated, &interner, &companions).is_ok(),
        "an unrelated record companion must not be refused"
    );
    entry.blocks[0].statements = vec![call(
        21,
        MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Local(local),
            projections: vec![MirProjection::Field(field)],
        }),
    )];
    let record_calls = super::companion_calls(
        &entry,
        &program,
        &companions,
        &super::tuple_flow(&entry),
        &validated,
    );
    assert!(record_calls.selected_locals.is_empty());
    let selection = super::record_carried_training(&entry, &validated, &interner, &companions)
        .expect_err("a called record selection must still be refused even when projected");
    let diagnostics = [selection.diagnostic()];
    assert_eq!(
        diagnostics[0].diagnostic_id,
        Some(DiagnosticId::TrainingRecordGradientSlotNotYet)
    );
    entry.blocks[0].statements = vec![call(
        11,
        MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Local(local),
            projections: vec![MirProjection::Field(field)],
        }),
    )];
    let calls = super::companion_calls(
        &entry,
        &program,
        &companions,
        &super::tuple_flow(&entry),
        &validated,
    );
    assert!(calls.selected_calls.contains(&11));
    assert!(calls.selected_locals.is_empty());
    entry.blocks[0].statements = vec![call(11, MirOperand::Place(MirPlace::local(local)))];
    let calls = super::companion_calls(
        &entry,
        &program,
        &companions,
        &super::tuple_flow(&entry),
        &validated,
    );
    assert!(calls.selected_calls.contains(&11));
    assert!(calls.selected_locals.contains(&local));
    entry.blocks[0].statements = vec![call(11, MirOperand::Temp(radix_mir::MirTempId(0)))];
    let calls = super::companion_calls(
        &entry,
        &program,
        &companions,
        &super::tuple_flow(&entry),
        &validated,
    );
    assert!(calls.selected_calls.contains(&11));
    assert!(calls.selected_locals.is_empty());
    assert!(
        super::record_carried_training(&entry, &validated, &interner, &companions).is_ok(),
        "a temporary tensor argument must not trigger an unrelated record refusal"
    );
}

#[test]
fn gradient_links_follow_producing_call_and_reject_ambiguity() {
    use radix_mir::{MirLocalId, MirTempId};
    let params = vec![super::TrainableParam {
        step_function: MirFunctionId(7),
        param_position: 0,
        update_output: 0,
        entry_local: MirLocalId(1),
        carried_path: Default::default(),
        param_path: Default::default(),
        update_path: Default::default(),
        selected_by: None,
        companion_input: None,
    }];
    let mut calls = super::CompanionCalls {
        selected_calls: Default::default(),
        selected_locals: Default::default(),
        selected_gradient_slots: [(MirLocalId(1), vec![(11, 0, MirTempId(1))])].into(),
    };
    let mut steps = vec![super::StepCall {
        function: MirFunctionId(7),
        destination: MirTempId(3),
        args: vec![(0, MirLocalId(1)), (1, MirLocalId(2)), (2, MirLocalId(3))],
        provenance: [
            (1, [super::Origin::Element(MirTempId(1), 0)].into()),
            (2, [super::Origin::Element(MirTempId(2), 0)].into()),
        ]
        .into(),
    }];
    let links = super::gradient_links(&params, &calls, &steps).unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].gradient_position, 1);
    // Another invocation of the same companion selects a different primal: its gradient
    // must not be attributed to this parameter even when it is also passed to the step.
    steps[0].args.remove(1);
    assert!(
        super::gradient_links(&params, &calls, &steps)
            .unwrap()
            .is_empty()
    );
    // If this primal is selected by both calls and both gradients are consumed, the
    // producer/consumer relation is ambiguous and must not be guessed.
    calls
        .selected_gradient_slots
        .get_mut(&MirLocalId(1))
        .unwrap()
        .push((11, 0, MirTempId(2)));
    steps[0].args.push((1, MirLocalId(2)));
    assert!(super::gradient_links(&params, &calls, &steps).is_err());
    // Both producers flow into the same local and position: slot-only deduplication
    // would hide the ambiguity, despite distinct producing call destinations.
    steps[0].provenance.insert(
        1,
        [
            super::Origin::Element(MirTempId(1), 0),
            super::Origin::Element(MirTempId(2), 0),
        ]
        .into(),
    );
    assert!(super::gradient_links(&params, &calls, &steps).is_err());
    steps[0]
        .provenance
        .insert(1, [super::Origin::Element(MirTempId(1), 0)].into());
    assert!(super::gradient_links(&params, &calls, &steps).is_err());
    // Likewise distinct consuming calls cannot be collapsed to one slot-based link.
    calls
        .selected_gradient_slots
        .get_mut(&MirLocalId(1))
        .unwrap()
        .pop();
    steps.push(super::StepCall {
        function: MirFunctionId(7),
        destination: MirTempId(4),
        args: steps[0].args.clone(),
        provenance: steps[0].provenance.clone(),
    });
    assert!(super::gradient_links(&params, &calls, &steps).is_err());
}

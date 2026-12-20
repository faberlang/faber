//! Tests for shared generator frame planning and lowering.

use crate::generator_frame::{
    GeneratorFrameError, GeneratorFrameField, GeneratorFrameLayout, GeneratorYieldState,
    analyze_generator, lower_generator,
};
use crate::validate::{MirValidationContext, validate_program};
use crate::{
    MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirConstant, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, TypeId, TypeTable};

fn function(blocks: Vec<MirBlock>, params: Vec<MirParam>, locals: Vec<MirLocal>) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks,
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn cede() -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Suspend,
                args: Vec::new(),
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    }
}

fn yields(ty: MirType, local: MirLocalId) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Suspend,
                args: vec![MirOperand::Place(crate::MirPlace::local(local))],
                return_ty: ty,
            },
        },
        span: Span::default(),
    }
}

fn assign_local(id: u32, value: i64, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: crate::MirPlace::local(MirLocalId(id)),
            value: crate::MirValue {
                id: crate::MirValueId(id + 100),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(value))),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    }
}

fn parameter(local: u32) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty: MirType::semantic(TypeId(0)),
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn local(id: u32) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty: MirType::semantic(TypeId(0)),
        mutable: true,
        span: Span::default(),
    }
}

fn typed_parameter(local: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn typed_local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: Span::default(),
    }
}

#[test]
fn no_yield_plan_retains_parameters_but_not_other_locals() {
    let function = function(
        vec![block(0, Vec::new())],
        vec![parameter(2)],
        vec![local(2), local(9)],
    );
    let plan = analyze_generator(&function);
    assert_eq!(
        plan.fields,
        vec![GeneratorFrameField {
            local: MirLocalId(2),
            parameter: true
        }]
    );
    assert_eq!(plan.yields.len(), 0);
    assert_eq!(plan.done_state, -1);
}

#[test]
fn yield_states_follow_block_and_statement_source_order() {
    let function = function(
        vec![block(7, vec![cede(), cede()]), block(3, vec![cede()])],
        vec![parameter(1)],
        vec![local(2), local(1), local(3)],
    );
    let plan = analyze_generator(&function);
    assert_eq!(
        plan.yields,
        vec![
            GeneratorYieldState {
                state: 1,
                block: MirBlockId(7),
                statement: 0
            },
            GeneratorYieldState {
                state: 2,
                block: MirBlockId(7),
                statement: 1
            },
            GeneratorYieldState {
                state: 3,
                block: MirBlockId(3),
                statement: 0
            },
        ]
    );
    assert_eq!(
        plan.fields,
        vec![
            GeneratorFrameField {
                local: MirLocalId(1),
                parameter: true
            },
            GeneratorFrameField {
                local: MirLocalId(2),
                parameter: false
            },
            GeneratorFrameField {
                local: MirLocalId(3),
                parameter: false
            },
        ]
    );
    assert_eq!(plan.done_state, -1);
}

fn lazy_generator() -> (MirFunction, TypeTable, GeneratorFrameLayout) {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mir_int = MirType::semantic(int);
    let mut interner = Interner::new();
    let state: Symbol = interner.intern("state");
    let first: Symbol = interner.intern("first");
    let second: Symbol = interner.intern("second");
    let third: Symbol = interner.intern("third");
    let frame_ty =
        MirType::semantic(types.record([(state, int), (first, int), (second, int), (third, int)]));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![typed_parameter(0, mir_int)],
        locals: vec![
            typed_local(0, mir_int),
            typed_local(1, mir_int),
            typed_local(2, mir_int),
        ],
        temps: Vec::new(),
        blocks: vec![
            block(
                0,
                vec![
                    assign_local(1, 1, mir_int),
                    yields(mir_int, MirLocalId(0)),
                    assign_local(2, 2, mir_int),
                    yields(mir_int, MirLocalId(1)),
                ],
            ),
            block(1, Vec::new()),
        ],
        return_ty: mir_int,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let layout = GeneratorFrameLayout {
        frame_ty,
        state_field: state,
        state_ty: mir_int,
        fields: vec![first, second, third],
        temp_fields: Vec::new(),
        defaults: vec![
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Int(0)),
        ],
        temp_defaults: Vec::new(),
        status_ty: mir_int,
        yielded: 0,
        done: 1,
        error: 2,
        resume_id: MirFunctionId(1),
    };
    (function, types, layout)
}

#[test]
fn lowering_builds_initializer_and_dispatch_machine() {
    let (function, _types, layout) = lazy_generator();
    let machine = lower_generator(&function, &layout).expect("layout matches plan");

    assert_eq!(machine.entry_state, 0);
    assert_eq!(machine.done_state, -1);
    assert_eq!(machine.init.return_ty, layout.frame_ty);
    assert!(!machine.init.is_generator);
    assert_eq!(machine.init.blocks.len(), 1);
    let MirStatementKind::Construct {
        aggregate,
        destination,
    } = &machine.init.blocks[0].statements[0].kind
    else {
        panic!("initializer must construct the frame");
    };
    assert_eq!(aggregate.kind, MirAggregateKind::Record);
    assert_eq!(aggregate.ty, layout.frame_ty);
    let MirAggregateFields::Named(fields) = &aggregate.fields else {
        panic!("frame must be a named record");
    };
    assert_eq!(fields.len(), 4);
    assert_eq!(fields[0].name, layout.state_field);
    assert_eq!(fields[0].value, MirOperand::Constant(MirConstant::Int(0)));
    assert_eq!(destination.projections.len(), 0);

    assert_eq!(machine.resume.id, MirFunctionId(1));
    assert!(!machine.resume.is_generator);
    assert_eq!(machine.resume.params.len(), 2);
    assert_eq!(machine.resume.params[0].ty, layout.frame_ty);
    assert_eq!(machine.resume.params[0].mode, MirParamMode::MutRef);
    assert_eq!(machine.resume.params[1].ty, layout.status_ty);
    assert_eq!(machine.resume.params[1].mode, MirParamMode::MutRef);

    let MirTerminatorKind::Switch { cases, default, .. } =
        &machine.resume.blocks[0].terminator.kind
    else {
        panic!("resume entry must dispatch on the frame state");
    };
    assert_eq!(cases.len(), 3, "entry plus two cede continuations");
    assert_eq!(cases[0].value, MirConstant::Int(0));
    assert_eq!(cases[1].value, MirConstant::Int(1));
    assert_eq!(cases[2].value, MirConstant::Int(2));

    let mut yielded = 0;
    let mut restore_blocks = 0;
    for case in &cases[1..] {
        let target = machine
            .resume
            .blocks
            .iter()
            .find(|block| block.id == case.target)
            .expect("continuation block exists");
        if target.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: crate::MirValue {
                        kind: MirValueKind::Operand(MirOperand::Place(place)),
                        ..
                    },
                    ..
                } if !place.projections.is_empty()
            )
        }) {
            restore_blocks += 1;
        }
    }
    assert_eq!(restore_blocks, 2, "each continuation restores frame slots");

    let mut saved_last_fields = Vec::new();
    for block in &machine.resume.blocks {
        if let MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(value)))) =
            &block.terminator.kind
        {
            if *value == layout.yielded {
                yielded += 1;
                let last = block
                    .statements
                    .last()
                    .expect("yield exit stores the frame");
                let MirStatementKind::Assign { place, .. } = &last.kind else {
                    panic!("yield exit must store a frame field");
                };
                let [crate::MirProjection::Field(field)] = place.projections.as_slice() else {
                    panic!("the last save is one frame field");
                };
                assert!(layout.fields.contains(field));
                saved_last_fields.push(*field);
            }
        }
    }
    assert_eq!(yielded, 2, "each cede becomes one yield exit");
    assert_eq!(
        saved_last_fields,
        vec![layout.fields[1], layout.fields[2]],
        "each yield saves exactly the locals definitely assigned before it"
    );

    let done = machine
        .resume
        .blocks
        .iter()
        .find(|block| block.id == *default)
        .expect("done block exists");
    assert_eq!(
        done.terminator.kind,
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(layout.done))))
    );
    assert!(machine.resume.blocks.iter().all(|block| {
        !matches!(
            &block.terminator.kind,
            MirTerminatorKind::Switch { cases, .. }
                if cases.iter().any(|case| case.value == MirConstant::Int(-1))
        )
    }));
}

#[test]
fn lowered_functions_pass_the_mir_validator() {
    let (function, types, layout) = lazy_generator();
    let machine = lower_generator(&function, &layout).expect("layout matches plan");
    let program = MirProgram {
        functions: vec![machine.init, machine.resume],
    };
    let context = MirValidationContext::new(&types);
    if let Err(errors) = validate_program(&program, &context) {
        panic!(
            "lowered generator frame machine must validate: {:?}",
            errors
                .into_iter()
                .map(|error| error.message)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn field_count_mismatch_is_refused() {
    let (function, _types, mut layout) = lazy_generator();
    layout.fields.pop();
    assert_eq!(
        lower_generator(&function, &layout),
        Err(GeneratorFrameError::FieldCount {
            planned: 3,
            named: 2,
        })
    );
}

#[test]
fn analysis_retains_temps_across_a_yield() {
    let mut function = function(
        vec![block(0, vec![cede()])],
        vec![parameter(1)],
        vec![local(1)],
    );
    function.temps.push(crate::MirTemp {
        id: crate::MirTempId(4),
        ty: MirType::semantic(TypeId(0)),
        span: Span::default(),
    });
    let plan = analyze_generator(&function);
    assert_eq!(plan.temps, vec![crate::MirTempId(4)]);
}

#[test]
fn lowering_restores_temps_and_assigns_the_cede_destination() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mir_int = MirType::semantic(int);
    let mut interner = Interner::new();
    let state: Symbol = interner.intern("state");
    let first: Symbol = interner.intern("first");
    let temp_field: Symbol = interner.intern("temp");
    let frame_ty = MirType::semantic(types.record([(state, int), (first, int), (temp_field, int)]));
    let cede_temp = crate::MirTempId(7);
    let destination = crate::MirPlace {
        base: crate::MirPlaceBase::Temp(cede_temp),
        projections: Vec::new(),
    };
    let cede_statement = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(destination.clone()),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Suspend,
                args: vec![MirOperand::Place(crate::MirPlace::local(MirLocalId(0)))],
                return_ty: mir_int,
            },
        },
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![typed_parameter(0, mir_int)],
        locals: vec![typed_local(0, mir_int)],
        temps: vec![crate::MirTemp {
            id: cede_temp,
            ty: mir_int,
            span: Span::default(),
        }],
        blocks: vec![block(0, vec![cede_statement])],
        return_ty: mir_int,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let layout = GeneratorFrameLayout {
        frame_ty,
        state_field: state,
        state_ty: mir_int,
        fields: vec![first],
        temp_fields: vec![temp_field],
        defaults: vec![MirOperand::Constant(MirConstant::Int(0))],
        temp_defaults: vec![MirOperand::Constant(MirConstant::Int(0))],
        status_ty: mir_int,
        yielded: 0,
        done: 1,
        error: 2,
        resume_id: MirFunctionId(1),
    };
    let machine = lower_generator(&function, &layout).expect("layout matches plan");

    let continuation = machine
        .resume
        .blocks
        .iter()
        .find(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { place, .. }
                        if place.base == crate::MirPlaceBase::Temp(cede_temp)
                            && place.projections.is_empty()
                            && matches!(
                                &statement.kind,
                                MirStatementKind::Assign {
                                    value: crate::MirValue {
                                        kind: MirValueKind::Operand(MirOperand::Constant(
                                            MirConstant::Unit
                                        )),
                                        ..
                                    },
                                    ..
                                }
                            )
                )
            })
        })
        .expect("continuation assigns the cede result");
    assert!(
        !continuation.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign { place, value }
                    if place.base == crate::MirPlaceBase::Temp(cede_temp)
                        && place.projections.is_empty()
                        && matches!(
                            &value.kind,
                            MirValueKind::Operand(MirOperand::Place(source))
                                if !source.projections.is_empty()
                        )
            )
        }),
        "the cede destination is not assigned yet, so it is not restored"
    );
    assert!(
        !machine.resume.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { place, .. }
                        if place.projections == vec![crate::MirProjection::Field(temp_field)]
                )
            })
        }),
        "the yield exit must not read the unassigned cede destination"
    );

    let program = MirProgram {
        functions: vec![machine.init, machine.resume],
    };
    let context = MirValidationContext::new(&types);
    assert!(validate_program(&program, &context).is_ok());
}

#[test]
fn initializer_reads_only_parameters_and_layout_defaults() {
    let (function, _types, layout) = lazy_generator();
    let machine = lower_generator(&function, &layout).expect("layout matches plan");
    let MirStatementKind::Construct { aggregate, .. } = &machine.init.blocks[0].statements[0].kind
    else {
        panic!("initializer must construct the frame");
    };
    let MirAggregateFields::Named(fields) = &aggregate.fields else {
        panic!("frame is a named record");
    };
    let read_locals: Vec<MirLocalId> = fields
        .iter()
        .filter_map(|field| match &field.value {
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                crate::MirPlaceBase::Local(id) => Some(id),
                crate::MirPlaceBase::Temp(_) => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        read_locals,
        vec![MirLocalId(0)],
        "only the parameter is read; retained locals start at their defaults"
    );
    assert!(
        fields
            .iter()
            .all(|field| !matches!(field.value, MirOperand::Temp(_))),
        "no temporary is read before it is assigned"
    );
    let state = fields
        .iter()
        .find(|field| field.name == layout.state_field)
        .expect("state field");
    assert_eq!(state.value, MirOperand::Constant(MirConstant::Int(0)));
}

#[test]
fn done_and_error_returns_store_the_reserved_done_state() {
    let (function, _types, layout) = lazy_generator();
    let mut function = function;
    function.error_ty = Some(layout.status_ty);
    function.blocks[1].terminator = MirTerminator {
        kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(1))),
        span: Span::default(),
    };
    let machine = lower_generator(&function, &layout).expect("layout matches plan");
    let mut done_stores = 0;
    for block in &machine.resume.blocks {
        let is_exit = match &block.terminator.kind {
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(value)))) => {
                *value != layout.yielded
            }
            MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnError(_) => true,
            _ => false,
        };
        if !is_exit || block.statements.is_empty() {
            continue;
        }
        let store = block
            .statements
            .iter()
            .rev()
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign { place, value }
                    if place.projections
                        == vec![crate::MirProjection::Field(layout.state_field)] =>
                {
                    Some(value)
                }
                _ => None,
            })
            .expect("a done/error return stores the state first");
        assert_eq!(
            store.kind,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::from(
                machine.done_state
            ))))
        );
        done_stores += 1;
    }
    assert!(
        done_stores >= 1,
        "the alternate return and the dispatch default carry the done state"
    );
}

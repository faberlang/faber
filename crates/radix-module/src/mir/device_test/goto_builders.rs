//! Raw control-flow fixtures for goto recognition and rejection in device-safety tests.
//!
//! These builders isolate scalar-return and indexed-write CFG shapes from the assertions in
//! `device_test.rs`. They intern types into the supplied arena and return a single-function
//! `MirProgram`, with function 0/source definition 1 and shared test spans. The parent supplies
//! device roles, device-handle layouts, validation, and classification; construction itself
//! neither proves validity nor emits diagnostics, runs the program, or performs I/O.
//!
//! Blocks and storage IDs are fixture-local. Indexed cases use four-element f32 tensors and a
//! u32 index; no dynamic bounds proof is supplied. False/true branch constants keep data setup
//! small, not permission to ignore the other CFG edges during structural classification. Extra
//! assignments distinguish a transparent goto from a block whose work cannot be skipped. Cycle
//! switches deliberately produce MIR rejected by validation, before device classification.
//!
//! Counted-chain callers must use small counts strictly below `u32::MAX` so the final block ID
//! and all successor arithmetic fit; no runtime bound check is made here. Keep returned types
//! with their arena, and remap fixed IDs before combining independently constructed fixtures.
//!
//! These fixtures pin structural recognition/refusal, not numerical results, shader compilation,
//! or device execution. In particular, an overwritten scratch store still obstructs transparent
//! goto recognition: the classifier is not a dead-store optimizer. The parent's `classify` helper
//! installs device tensor layouts and validates first; negative-cycle tests instead assert that
//! validation fails before there can be a target verdict.

use super::*;

/// Intern `(tensor<f32, 4>, f32, u32, vacuum)` in one arena, with semantic-only MIR types.
/// The caller installs device layouts separately so classification tests can choose that policy.
fn indexed_goto_types(types: &mut TypeTable) -> (MirType, MirType, MirType, MirType) {
    let f32_type_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let len = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_type_id, len)));
    let f32_ty = MirType::semantic(f32_type_id);
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    (tensor_ty, f32_ty, u32_ty, vacuum_ty)
}

/// Build `0 -> 1 -> ... -> target` with `intermediate_count` intermediate blocks.
///
/// The caller must give `target_block` ID `intermediate_count + 1` and keep the count below
/// `u32::MAX`; neither requirement is checked. Only intermediate block 1 receives a clone of
/// `first_statements`; with zero intermediates those statements are ignored. The target's
/// statements and terminator are retained unchanged, letting tests vary only chain transparency.
fn goto_chain(intermediate_count: usize, first_statements: &[MirStatement], target_block: MirBlock) -> Vec<MirBlock> {
    let mut blocks = vec![MirBlock {
        id: MirBlockId(0),
        statements: Vec::new(),
        terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: test_span() },
        span: test_span(),
    }];
    for index in 1..=intermediate_count {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirBlockId is u32 by design; test goto-chain block count is bounded by u32::MAX"
        )]
        blocks.push(MirBlock {
            id: MirBlockId(index as u32),
            statements: if index == 1 {
                first_statements.to_vec()
            } else {
                Vec::new()
            },
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(index as u32 + 1)),
                span: test_span(),
            },
            span: test_span(),
        });
    }
    blocks.push(target_block);
    blocks
}

/// Wrap an operand with the fixture's span; `id` must be available in its block's value namespace.
/// Type compatibility is left to the parent's validator rather than inferred here.
fn operand_value(id: MirValueId, operand: MirOperand, ty: MirType) -> MirValue {
    MirValue { id, kind: MirValueKind::Operand(operand), ty, span: test_span() }
}

/// Construct an assignment without checking destination declarations or operand compatibility.
fn assign_stmt(place: MirPlace, value: MirValue) -> MirStatement {
    MirStatement { kind: MirStatementKind::Assign { place, value }, span: test_span() }
}

/// Declare an unnamed owned parameter; `local` must not collide with another storage declaration.
fn mir_param(local: MirLocalId, ty: MirType) -> MirParam {
    MirParam { local, name: None, ty, mode: MirParamMode::Owned, span: test_span() }
}

/// Declare an unnamed mutable local, with initialization supplied by the surrounding CFG.
fn mir_local(local: MirLocalId, ty: MirType) -> MirLocal {
    MirLocal { id: local, name: None, ty, mutable: true, span: test_span() }
}

/// Package raw storage declarations and blocks as function 0/source 1, without a shader stage.
/// Empty locals are allowed; no temps, alternate exit, async, or generator state is introduced.
/// This does not check block zero, unique IDs, definite initialization, or return compatibility.
fn goto_program(params: Vec<MirParam>, locals: Vec<MirLocal>, blocks: Vec<MirBlock>, return_ty: MirType) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: Some(DefId(1)),
            name: None,
            params,
            locals,
            temps: Vec::new(),
            blocks,
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: test_span(),
        }],
    }
}

/// Build a goto chain ending in `output[index] = input[index]` and a vacuum return.
///
/// Parameters 0/1 are four-element f32 tensors, parameter 2 is the u32 index, and local 3 is
/// scratch f32 storage. The two extra-statement flags independently add a scratch assignment
/// to the first intermediate block and after the target write. With zero intermediates the
/// first flag has no effect. Count/arena requirements are described in the module header.
pub(super) fn indexed_write_goto_program(
    types: &mut TypeTable,
    intermediate_count: usize,
    extra_intermediate_statement: bool,
    extra_target_statement: bool,
) -> MirProgram {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_goto_types(types);
    let mut target_statements = vec![assign_stmt(
        indexed_local_place(MirLocalId(1), MirLocalId(2)),
        operand_value(
            MirValueId(0),
            MirOperand::Place(indexed_local_place(MirLocalId(0), MirLocalId(2))),
            f32_ty,
        ),
    )];
    if extra_target_statement {
        target_statements.push(assign_stmt(
            MirPlace::local(MirLocalId(3)),
            operand_value(MirValueId(1), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        ));
    }
    let intermediate_statements = if extra_intermediate_statement {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(3)),
            operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "MirBlockId is u32 by design; test goto-chain block count is bounded by u32::MAX"
    )]
    let target_block = MirBlock {
        id: MirBlockId((intermediate_count + 1) as u32),
        statements: target_statements,
        terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
        span: test_span(),
    };
    let blocks = goto_chain(intermediate_count, &intermediate_statements, target_block);
    goto_program(
        vec![
            mir_param(MirLocalId(0), tensor_ty),
            mir_param(MirLocalId(1), tensor_ty),
            mir_param(MirLocalId(2), u32_ty),
        ],
        vec![mir_local(MirLocalId(3), f32_ty)],
        blocks,
        vacuum_ty,
    )
}

/// Build a scalar loop reached through an otherwise transparent entry block 4.
///
/// Entry 0 copies parameter 0 into result local 1, then goes through block 4 to loop header 1.
/// Header/body/exit are 1/2/3. `side_effecting_entry_goto` writes scratch local 2 in block 4;
/// `cyclic_entry_goto` instead makes its edge self-referential, deliberately failing validation.
/// The loop condition is constant false, but the structural tests still inspect the body edge.
pub(super) fn scalar_loop_entry_goto_program(
    types: &mut TypeTable,
    side_effecting_entry_goto: bool,
    cyclic_entry_goto: bool,
) -> MirProgram {
    let f32_ty = f32_type(types);
    let side_statements = if side_effecting_entry_goto {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(2)),
            operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![mir_param(MirLocalId(0), f32_ty)],
        vec![mir_local(MirLocalId(1), f32_ty), mir_local(MirLocalId(2), f32_ty)],
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    operand_value(MirValueId(0), MirOperand::Place(MirPlace::local(MirLocalId(0))), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(false)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    operand_value(MirValueId(1), MirOperand::Constant(MirConstant::Float(0.0)), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: side_statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(if cyclic_entry_goto {
                        MirBlockId(4)
                    } else {
                        MirBlockId(1)
                    }),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        f32_ty,
    )
}

/// Build an indexed-write loop with an optional obstructing entry block 4.
///
/// Parameters 0/1/2 are input tensor, output tensor, and u32 index. Local 3 is loop state;
/// local 4 is scratch. The body copies one indexed element and updates local 3. The entry
/// block can gain a scratch write or a self-cycle via the two flags, distinguishing transparent
/// entry threading from work that must be preserved or a graph validation must reject.
pub(super) fn indexed_loop_entry_goto_program(
    types: &mut TypeTable,
    side_effecting_entry_goto: bool,
    cyclic_entry_goto: bool,
) -> MirProgram {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_goto_types(types);
    let side_statements = if side_effecting_entry_goto {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(4)),
            operand_value(MirValueId(3), MirOperand::Constant(MirConstant::Int(1)), u32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![
            mir_param(MirLocalId(0), tensor_ty),
            mir_param(MirLocalId(1), tensor_ty),
            mir_param(MirLocalId(2), u32_ty),
        ],
        vec![mir_local(MirLocalId(3), u32_ty), mir_local(MirLocalId(4), u32_ty)],
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(3)),
                    operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Int(0)), u32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(false)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    assign_stmt(
                        indexed_local_place(MirLocalId(1), MirLocalId(2)),
                        operand_value(
                            MirValueId(1),
                            MirOperand::Place(indexed_local_place(MirLocalId(0), MirLocalId(2))),
                            f32_ty,
                        ),
                    ),
                    assign_stmt(
                        MirPlace::local(MirLocalId(3)),
                        operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Int(1)), u32_ty),
                    ),
                ],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: side_statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(if cyclic_entry_goto {
                        MirBlockId(4)
                    } else {
                        MirBlockId(1)
                    }),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        vacuum_ty,
    )
}

/// Build a counted goto chain returning f32 parameter 0 in its final block.
///
/// Each extra-statement flag writes `1.0` to parameter 0, either in the first intermediate
/// block or in the return block. This can change the returned value, so those blocks cannot be
/// treated as transparent edges. The intermediate flag is ignored at count zero; counts must
/// meet the module's block-ID bound. No locals or temps are added.
pub(super) fn scalar_return_goto_program(
    types: &mut TypeTable,
    intermediate_count: usize,
    extra_intermediate_statement: bool,
    extra_target_statement: bool,
) -> MirProgram {
    let f32_ty = f32_type(types);
    let intermediate_statements = if extra_intermediate_statement {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(0)),
            operand_value(MirValueId(1), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    let target_statements = if extra_target_statement {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(0)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "MirBlockId is u32 by design; test goto-chain block count is bounded by u32::MAX"
    )]
    let return_block = MirBlock {
        id: MirBlockId((intermediate_count + 1) as u32),
        statements: target_statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
            span: test_span(),
        },
        span: test_span(),
    };
    let blocks = goto_chain(intermediate_count, &intermediate_statements, return_block);
    goto_program(vec![mir_param(MirLocalId(0), f32_ty)], Vec::new(), blocks, f32_ty)
}

/// Build the deliberate two-block cycle `0 -> 1 -> 0` with no returning path.
///
/// The function has an f32 parameter/result but no return terminator. The parent asserts MIR
/// validation rejection, not a target classifier verdict or runtime termination behavior.
pub(super) fn scalar_return_goto_cycle_program(types: &mut TypeTable) -> MirProgram {
    let f32_ty = f32_type(types);
    goto_program(
        vec![mir_param(MirLocalId(0), f32_ty)],
        Vec::new(),
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(0)), span: test_span() },
                span: test_span(),
            },
        ],
        f32_ty,
    )
}

/// Build a scalar loop with a nested break/continue branch and entry trampoline 6.
///
/// Header/body/exit are 1/2/3; body block 2 chooses control block 4 or update block 5.
/// `control_is_break` sends block 4 to exit 3, otherwise back to header 1. Block 6 optionally
/// writes scratch local 2 or loops to itself, so tests can distinguish a transparent entry from
/// an obstructing statement or a validation-rejected cycle. Result local 1 starts at parameter 0.
pub(super) fn scalar_loop_control_entry_goto_program(
    types: &mut TypeTable,
    control_is_break: bool,
    side_effecting_entry_goto: bool,
    cyclic_entry_goto: bool,
) -> MirProgram {
    let f32_ty = f32_type(types);
    let side_statements = if side_effecting_entry_goto {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(2)),
            operand_value(MirValueId(3), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![mir_param(MirLocalId(0), f32_ty)],
        vec![mir_local(MirLocalId(1), f32_ty), mir_local(MirLocalId(2), f32_ty)],
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    operand_value(MirValueId(0), MirOperand::Place(MirPlace::local(MirLocalId(0))), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(6)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(false)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(5),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(if control_is_break { MirBlockId(3) } else { MirBlockId(1) }),
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(5),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    operand_value(MirValueId(1), MirOperand::Constant(MirConstant::Float(0.0)), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(6),
                statements: side_statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(if cyclic_entry_goto {
                        MirBlockId(6)
                    } else {
                        MirBlockId(1)
                    }),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        f32_ty,
    )
}

/// Build an indexed-write loop with a nested break/continue branch and entry block 6.
///
/// Tensor parameters 0/1 and index parameter 2 feed the write in block 5, which also updates
/// state local 3. `control_is_break` sends block 4 to exit 3, otherwise to header 1. Entry
/// block 6 can write scratch local 4 or self-cycle according to the remaining flags; the latter
/// intentionally has no path to a returning terminator and is a validation-negative fixture.
pub(super) fn indexed_loop_control_entry_goto_program(
    types: &mut TypeTable,
    control_is_break: bool,
    side_effecting_entry_goto: bool,
    cyclic_entry_goto: bool,
) -> MirProgram {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_goto_types(types);
    let side_statements = if side_effecting_entry_goto {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(4)),
            operand_value(MirValueId(4), MirOperand::Constant(MirConstant::Int(1)), u32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![
            mir_param(MirLocalId(0), tensor_ty),
            mir_param(MirLocalId(1), tensor_ty),
            mir_param(MirLocalId(2), u32_ty),
        ],
        vec![mir_local(MirLocalId(3), u32_ty), mir_local(MirLocalId(4), u32_ty)],
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(3)),
                    operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Int(0)), u32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(6)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(false)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(5),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(if control_is_break { MirBlockId(3) } else { MirBlockId(1) }),
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(5),
                statements: vec![
                    assign_stmt(
                        indexed_local_place(MirLocalId(1), MirLocalId(2)),
                        operand_value(
                            MirValueId(1),
                            MirOperand::Place(indexed_local_place(MirLocalId(0), MirLocalId(2))),
                            f32_ty,
                        ),
                    ),
                    assign_stmt(
                        MirPlace::local(MirLocalId(3)),
                        operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Int(1)), u32_ty),
                    ),
                ],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(6),
                statements: side_statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(if cyclic_entry_goto {
                        MirBlockId(6)
                    } else {
                        MirBlockId(1)
                    }),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        vacuum_ty,
    )
}

/// Build a return branch whose then arm reaches its return through block 1's goto.
///
/// Both arms return f32 parameter 0; the then arm can first replace it with `1.0` when
/// `side_effecting_arm` is true. That assignment makes the edge nontransparent even though
/// both final terminators read the same storage. No extra locals or temps are needed.
pub(super) fn scalar_return_branch_arm_goto_program(types: &mut TypeTable, side_effecting_arm: bool) -> MirProgram {
    let f32_ty = f32_type(types);
    let arm_statements = if side_effecting_arm {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(0)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![mir_param(MirLocalId(0), f32_ty)],
        Vec::new(),
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: arm_statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(3)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        f32_ty,
    )
}

/// Build a branch that joins through result local 1, returning a selected f32 value.
///
/// Arm trampolines 1/2 lead to stores in 3/4 and then return block 5. The then path copies
/// parameter 0; the else path stores zero. `side_effecting_arm` adds an earlier write to local 1
/// in block 1, intentionally obstructing transparent-arm recognition even though overwritten.
/// Cross-block results use storage rather than a `MirValueId` from a predecessor.
pub(super) fn scalar_value_join_branch_arm_goto_program(types: &mut TypeTable, side_effecting_arm: bool) -> MirProgram {
    let f32_ty = f32_type(types);
    let arm_statements = if side_effecting_arm {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(1)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![mir_param(MirLocalId(0), f32_ty)],
        vec![mir_local(MirLocalId(1), f32_ty)],
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: arm_statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(3)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    operand_value(MirValueId(1), MirOperand::Place(MirPlace::local(MirLocalId(0))), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(5)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(1)),
                    operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Float(0.0)), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(5)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(5),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(1))))),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        f32_ty,
    )
}

/// Build a boolean switch with a goto before the case arm's scalar return.
///
/// Case block 1 jumps to return block 3; default block 2 returns directly. Both read f32
/// parameter 0, which the case arm first sets to `1.0` when `side_effecting_arm` is true.
/// The constant selector keeps the fixture small without removing the default CFG obligation.
pub(super) fn scalar_return_switch_arm_goto_program(types: &mut TypeTable, side_effecting_arm: bool) -> MirProgram {
    let f32_ty = f32_type(types);
    let arm_statements = if side_effecting_arm {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(0)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    goto_program(
        vec![mir_param(MirLocalId(0), f32_ty)],
        Vec::new(),
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Constant(MirConstant::Bool(true)),
                        cases: vec![MirSwitchCase { value: MirConstant::Bool(true), target: MirBlockId(1) }],
                        default: MirBlockId(2),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: arm_statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(3)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
                    span: test_span(),
                },
                span: test_span(),
            },
        ],
        f32_ty,
    )
}

/// Build a switch whose case goto leads to an indexed copy and whose default stores zero.
///
/// Tensor parameters 0/1 and u32 parameter 2 provide input, output, and index; both paths join
/// at vacuum-return block 4. `side_effecting_arm` inserts a write of `1.0` in target block 3
/// before the indexed copy, not in trampoline block 1. This tests refusal of extra target work
/// as well as threading a switch arm's goto; distinct value IDs are retained for both writes.
pub(super) fn indexed_switch_arm_goto_program(types: &mut TypeTable, side_effecting_arm: bool) -> MirProgram {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_goto_types(types);
    let mut arm_statements = if side_effecting_arm {
        vec![assign_stmt(
            indexed_local_place(MirLocalId(1), MirLocalId(2)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    // Reserve an ID for the optional assignment so fixture definitions remain distinct.
    let output_write_id = u32::from(side_effecting_arm);
    arm_statements.push(assign_stmt(
        indexed_local_place(MirLocalId(1), MirLocalId(2)),
        operand_value(
            MirValueId(output_write_id),
            MirOperand::Place(indexed_local_place(MirLocalId(0), MirLocalId(2))),
            f32_ty,
        ),
    ));
    goto_program(
        vec![
            mir_param(MirLocalId(0), tensor_ty),
            mir_param(MirLocalId(1), tensor_ty),
            mir_param(MirLocalId(2), u32_ty),
        ],
        Vec::new(),
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Constant(MirConstant::Bool(true)),
                        cases: vec![MirSwitchCase { value: MirConstant::Bool(true), target: MirBlockId(1) }],
                        default: MirBlockId(2),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(3)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign_stmt(
                    indexed_local_place(MirLocalId(1), MirLocalId(2)),
                    operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Float(0.0)), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: arm_statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
                span: test_span(),
            },
        ],
        vacuum_ty,
    )
}

/// Build a branch whose then trampoline leads to an indexed copy before a vacuum join.
///
/// Tensor parameters 0/1 and u32 parameter 2 are input, output, and index. Default/else block 2
/// writes zero; then block 1 goes to copy block 3. `side_effecting_arm` writes `1.0` to the
/// output in block 1, so dropping the trampoline would discard a store. Both paths end in 4.
pub(super) fn indexed_branch_arm_goto_program(types: &mut TypeTable, side_effecting_arm: bool) -> MirProgram {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_goto_types(types);
    let arm_statements = if side_effecting_arm {
        vec![assign_stmt(
            indexed_local_place(MirLocalId(1), MirLocalId(2)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    // Reserve an ID for the optional assignment so fixture definitions remain distinct.
    let output_write_id = u32::from(side_effecting_arm);
    goto_program(
        vec![
            mir_param(MirLocalId(0), tensor_ty),
            mir_param(MirLocalId(1), tensor_ty),
            mir_param(MirLocalId(2), u32_ty),
        ],
        Vec::new(),
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: arm_statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(3)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign_stmt(
                    indexed_local_place(MirLocalId(1), MirLocalId(2)),
                    operand_value(MirValueId(2), MirOperand::Constant(MirConstant::Float(0.0)), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![assign_stmt(
                    indexed_local_place(MirLocalId(1), MirLocalId(2)),
                    operand_value(
                        MirValueId(output_write_id),
                        MirOperand::Place(indexed_local_place(MirLocalId(0), MirLocalId(2))),
                        f32_ty,
                    ),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
                span: test_span(),
            },
        ],
        vacuum_ty,
    )
}

/// Build a branch that joins an element in local 3, then stores it to an indexed output.
///
/// Parameters 0/1/2 are input tensor, output tensor, and u32 index. Arm trampolines 1/2 lead
/// to element stores in 3/4; join block 5 reads local 3 and returns vacuum after its output
/// write. `side_effecting_arm` adds a scratch-result write in block 1, deliberately making it
/// nontransparent. The join uses storage, never a predecessor block's value ID.
pub(super) fn indexed_value_join_branch_arm_goto_program(
    types: &mut TypeTable,
    side_effecting_arm: bool,
) -> MirProgram {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_goto_types(types);
    let arm_statements = if side_effecting_arm {
        vec![assign_stmt(
            MirPlace::local(MirLocalId(3)),
            operand_value(MirValueId(0), MirOperand::Constant(MirConstant::Float(1.0)), f32_ty),
        )]
    } else {
        Vec::new()
    };
    // Reserve space for the optional obstruction without colliding with the branch/join definitions.
    let then_value_id = u32::from(side_effecting_arm);
    let else_value_id = then_value_id + 1;
    let output_value_id = else_value_id + 1;
    goto_program(
        vec![
            mir_param(MirLocalId(0), tensor_ty),
            mir_param(MirLocalId(1), tensor_ty),
            mir_param(MirLocalId(2), u32_ty),
        ],
        vec![mir_local(MirLocalId(3), f32_ty)],
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: test_span(),
                },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: arm_statements,
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(3)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(4)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(3)),
                    operand_value(
                        MirValueId(then_value_id),
                        MirOperand::Place(indexed_local_place(MirLocalId(0), MirLocalId(2))),
                        f32_ty,
                    ),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(5)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![assign_stmt(
                    MirPlace::local(MirLocalId(3)),
                    operand_value(MirValueId(else_value_id), MirOperand::Constant(MirConstant::Float(0.0)), f32_ty),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(5)), span: test_span() },
                span: test_span(),
            },
            MirBlock {
                id: MirBlockId(5),
                statements: vec![assign_stmt(
                    indexed_local_place(MirLocalId(1), MirLocalId(2)),
                    operand_value(
                        MirValueId(output_value_id),
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        f32_ty,
                    ),
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: test_span() },
                span: test_span(),
            },
        ],
        vacuum_ty,
    )
}

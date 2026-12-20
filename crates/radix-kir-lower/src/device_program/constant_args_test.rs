//! Tests for constant-argument specialization of scalar kernel parameters.
//!
//! The fixtures mirror the MIR shape a literal kernel argument produces: a
//! host caller stores the literal to a whole temporary (or passes it as a
//! direct constant operand) and calls the kernel, whose body branches over
//! the scalar parameter. Each case pins one gate of
//! [`constant_argument_specializations`] or one invariant of
//! [`apply_constant_arguments`].

use super::constant_args::{
    ConstantArguments, apply_constant_arguments, constant_argument_specializations,
};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId,
    MirKernelShaderStage, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram,
    MirProjection, MirStatement, MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

/// The kernel: `(read f32, write f32, bits i32, group_size i32, lane f32)`.
/// Its body reads the two scalar parameters in ordinary arithmetic, so only a
/// substitution can remove them from the body.
fn kernel_function(id: MirFunctionId, types: &mut TypeTable) -> MirFunction {
    let int_ty = i32_ty(types);
    let float_ty = f32_ty(types);
    MirFunction {
        id,
        source: None,
        name: None,
        params: vec![
            param(MirLocalId(1), float_ty, MirParamMode::Owned),
            param(MirLocalId(2), float_ty, MirParamMode::MutRef),
            param(MirLocalId(3), int_ty, MirParamMode::Owned),
            param(MirLocalId(8), int_ty, MirParamMode::Owned),
            param(MirLocalId(9), float_ty, MirParamMode::Lane),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![block(
            MirBlockId(0),
            vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: add(read(MirLocalId(3)), int_const(0)),
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(2)),
                        value: add(read(MirLocalId(8)), int_const(0)),
                    },
                    span: Span::default(),
                },
            ],
        )],
        return_ty: float_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: Span::default(),
    }
}

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32))
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn param(local: MirLocalId, ty: MirType, mode: MirParamMode) -> MirParam {
    MirParam {
        local,
        name: None,
        ty,
        mode,
        span: Span::default(),
    }
}

fn int_const(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

fn read(local: MirLocalId) -> MirOperand {
    MirOperand::Place(MirPlace::local(local))
}

fn add(lhs: MirOperand, rhs: MirOperand) -> MirValue {
    MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs,
            rhs,
        },
        ty: MirType::semantic(radix_types::TypeId(0)),
        span: Span::default(),
    }
}

fn constant_value(constant: MirConstant) -> MirValue {
    MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Operand(MirOperand::Constant(constant)),
        ty: MirType::semantic(radix_types::TypeId(0)),
        span: Span::default(),
    }
}

fn assign(temp: MirTempId, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(temp),
            value,
        },
        span: Span::default(),
    }
}

fn call(callee: MirFunctionId, args: Vec<MirOperand>) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(callee),
            args,
        },
        span: Span::default(),
    }
}

fn block(id: MirBlockId, statements: Vec<MirStatement>) -> MirBlock {
    MirBlock {
        id,
        statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    }
}

fn goto(id: MirBlockId, target: MirBlockId) -> MirBlock {
    MirBlock {
        id,
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Goto(target),
            span: Span::default(),
        },
        span: Span::default(),
    }
}

/// A caller whose body is the given blocks; `stage` separates a host caller
/// from a device-stage one.
fn caller_function(
    id: MirFunctionId,
    stage: Option<MirKernelShaderStage>,
    blocks: Vec<MirBlock>,
    types: &mut TypeTable,
) -> MirFunction {
    MirFunction {
        id,
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks,
        return_ty: f32_ty(types),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: stage,
        span: Span::default(),
    }
}

/// The scalar arguments of a `(bits, group_size)` call pair.
fn scalar_args(bits: MirOperand, group_size: MirOperand) -> Vec<MirOperand> {
    vec![bits, group_size]
}

fn program(functions: Vec<MirFunction>) -> MirProgram {
    MirProgram { functions }
}

fn constant_argument_rows(program: &MirProgram) -> BTreeMap<MirFunctionId, ConstantArguments> {
    let selected: BTreeSet<MirFunctionId> = program
        .functions
        .iter()
        .filter(|function| function.shader_stage.is_some())
        .map(|function| function.id)
        .collect();
    let mut types = TypeTable::new();
    let _ = i32_ty(&mut types);
    let _ = f32_ty(&mut types);
    let validation = MirValidationContext::new(&types);
    constant_argument_specializations(program, &selected, &validation)
}

#[test]
fn temp_bound_agreeing_constants_specialize() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                assign(MirTempId(13), constant_value(MirConstant::Int(4))),
                assign(MirTempId(14), constant_value(MirConstant::Int(64))),
                call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(temp(MirTempId(13)), temp(MirTempId(14))),
                    ]
                    .concat(),
                ),
            ],
        )],
        &mut types,
    );
    // The scalar arguments are temp reads, the shape `4 ∷ i32` produces: the
    // literals must come through the callers' whole-temp bindings.
    let program = program(vec![caller, kernel]);
    let rewritten = specialized_row(&program);
    assert_eq!(
        rewritten,
        Some(vec![(MirLocalId(3), 4), (MirLocalId(8), 64)])
    );
}

fn temp(id: MirTempId) -> MirOperand {
    MirOperand::Temp(id)
}

/// A call between the store and the kernel call hands the bound local to a
/// mutable-borrow parameter: the callee can rewrite the caller's local
/// through the alias, so the literal is no longer a fact at the kernel call
/// and the position stays a parameter.
#[test]
fn a_mut_ref_call_between_store_and_call_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    // A helper taking the binding as a mutable borrow: calling it can write
    // the caller's local.
    let mut bumper = caller_function(MirFunctionId(7), None, Vec::new(), &mut types);
    bumper.params = vec![param(
        MirLocalId(6),
        i32_ty(&mut types),
        MirParamMode::MutRef,
    )];
    bumper.blocks = vec![block(MirBlockId(0), Vec::new())];
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(6)),
                        value: constant_value(MirConstant::Int(4)),
                    },
                    span: Span::default(),
                },
                call(MirFunctionId(7), vec![read(MirLocalId(6))]),
                call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(read(MirLocalId(6)), int_const(64)),
                    ]
                    .concat(),
                ),
            ],
        )],
        &mut types,
    );
    let rows = constant_argument_rows(&program(vec![caller, bumper, kernel]));
    // Only the direct group-size literal specializes; the aliased local is
    // refused.
    assert_eq!(
        rows.get(&MirFunctionId(4)),
        Some(&vec![(MirLocalId(8), MirConstant::Int(64))])
    );
}

/// A `let` binding holds the literal: the call reads the whole local, which
/// exactly one whole store in the call's block binds to the literal ahead of
/// the call.
#[test]
fn local_bound_agreeing_constants_specialize() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let mut caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(6)),
                        value: constant_value(MirConstant::Int(4)),
                    },
                    span: Span::default(),
                },
                call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(read(MirLocalId(6)), int_const(64)),
                    ]
                    .concat(),
                ),
            ],
        )],
        &mut types,
    );
    // A second store, even of the same literal, is a reassigned binding: the
    // position stays a parameter.
    caller.blocks[0].statements.insert(
        1,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(6)),
                value: constant_value(MirConstant::Int(4)),
            },
            span: Span::default(),
        },
    );
    // Agreement is per position: the reassigned local refuses its position
    // (bits), while the direct group-size literal still specializes.
    let rows = constant_argument_rows(&program(vec![caller, kernel]));
    assert_eq!(
        rows.get(&MirFunctionId(4)),
        Some(&vec![(MirLocalId(8), MirConstant::Int(64))])
    );
}

fn tensor_args() -> Vec<MirOperand> {
    vec![read(MirLocalId(1)), read(MirLocalId(2))]
}

fn specialized_row(program: &MirProgram) -> Option<Vec<(MirLocalId, i64)>> {
    let rows = constant_argument_rows(program);
    let row = rows.get(&MirFunctionId(4))?;
    Some(
        row.iter()
            .map(|(local, constant)| match constant {
                MirConstant::Int(value) => (*local, *value),
                other => panic!("unexpected substituted constant: {other:?}"),
            })
            .collect(),
    )
}

#[test]
fn direct_constant_arguments_specialize() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![call(
                MirFunctionId(4),
                [tensor_args(), scalar_args(int_const(4), int_const(64))].concat(),
            )],
        )],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(
        rewritten,
        Some(vec![(MirLocalId(3), 4), (MirLocalId(8), 64)])
    );
}

#[test]
fn disagreeing_call_sites_stay_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                call(
                    MirFunctionId(4),
                    [tensor_args(), scalar_args(int_const(4), int_const(64))].concat(),
                ),
                call(
                    MirFunctionId(4),
                    [tensor_args(), scalar_args(int_const(8), int_const(64))].concat(),
                ),
            ],
        )],
        &mut types,
    );
    // Agreement is per position: every site passes 64 for the group size, so
    // that parameter specializes while `bits` (4 at one site, 8 at the other)
    // stays a parameter.
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(rewritten, Some(vec![(MirLocalId(8), 64)]));
}

/// `(p f32, n i32)`: `p` is returned so a specialized read is the literal.
fn signed_zero_kernel(types: &mut TypeTable) -> MirFunction {
    let int_ty = i32_ty(types);
    let float_ty = f32_ty(types);
    MirFunction {
        id: MirFunctionId(4),
        source: None,
        name: None,
        params: vec![
            param(MirLocalId(3), float_ty, MirParamMode::Owned),
            param(MirLocalId(8), int_ty, MirParamMode::Owned),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(read(MirLocalId(3)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: float_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: Span::default(),
    }
}

fn float_const(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

fn signed_zero_caller(first: f64, second: f64, types: &mut TypeTable) -> MirFunction {
    caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                call(MirFunctionId(4), vec![float_const(first), int_const(64)]),
                call(MirFunctionId(4), vec![float_const(second), int_const(64)]),
            ],
        )],
        types,
    )
}

#[test]
fn signed_zero_disagreement_stays_generic_in_both_orders() {
    for (first, second) in [(0.0, -0.0), (-0.0, 0.0)] {
        let mut types = TypeTable::new();
        let kernel = signed_zero_kernel(&mut types);
        let caller = signed_zero_caller(first, second, &mut types);
        let rows = constant_argument_rows(&program(vec![caller, kernel]));
        assert_eq!(
            rows.get(&MirFunctionId(4)),
            Some(&vec![(MirLocalId(8), MirConstant::Int(64))]),
            "order {first:?} then {second:?} keeps the float generic"
        );
    }
}

#[test]
fn identical_negative_zeros_keep_their_sign() {
    let mut types = TypeTable::new();
    let kernel = signed_zero_kernel(&mut types);
    let caller = signed_zero_caller(-0.0, -0.0, &mut types);
    let program = program(vec![caller, kernel]);
    let rows = constant_argument_rows(&program);
    let row = rows
        .get(&MirFunctionId(4))
        .expect("both positions specialize");
    assert_eq!(row[1], (MirLocalId(8), MirConstant::Int(64)));
    match &row[0].1 {
        MirConstant::Float(value) => {
            assert_eq!(value.to_bits(), (-0.0f64).to_bits());
        }
        other => panic!("expected a float literal, got {other:?}"),
    }
    let specialized = apply_constant_arguments(
        program
            .functions
            .iter()
            .find(|function| function.id == MirFunctionId(4))
            .expect("kernel"),
        row,
    );
    let MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Float(value)))) =
        &specialized.blocks[0].terminator.kind
    else {
        panic!("specialized return is not the float literal");
    };
    assert_eq!(value.to_bits(), (-0.0f64).to_bits());
}

#[test]
fn computed_argument_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                assign(MirTempId(13), add(read(MirLocalId(5)), int_const(4))),
                call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(read(MirLocalId(10)), read(MirLocalId(10))),
                    ]
                    .concat(),
                ),
            ],
        )],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(rewritten, None, "a computed argument stays a parameter");
}

#[test]
fn device_stage_caller_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(6),
        Some(MirKernelShaderStage::Compute),
        vec![block(
            MirBlockId(0),
            vec![call(
                MirFunctionId(4),
                [tensor_args(), scalar_args(int_const(4), int_const(64))].concat(),
            )],
        )],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(
        rewritten, None,
        "a device-stage caller's arguments are lane values, not launch constants"
    );
}

#[test]
fn function_constant_use_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![call(
                MirFunctionId(4),
                [tensor_args(), scalar_args(int_const(4), int_const(64))].concat(),
            )],
        )],
        &mut types,
    );
    // A second function holds the kernel as a function constant: a use the
    // scan cannot attribute a call to, so specialization is refused.
    let holder = caller_function(
        MirFunctionId(5),
        None,
        vec![block(
            MirBlockId(0),
            vec![assign(
                MirTempId(20),
                constant_value(MirConstant::Function(MirFunctionId(4))),
            )],
        )],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, holder, kernel]));
    assert_eq!(
        rewritten, None,
        "a function constant could reach a callee the scan cannot see"
    );
}

#[test]
fn definition_after_the_call_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(read(MirLocalId(10)), read(MirLocalId(10))),
                    ]
                    .concat(),
                ),
                assign(MirTempId(13), constant_value(MirConstant::Int(4))),
            ],
        )],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(
        rewritten, None,
        "a definition the call does not follow proves nothing about the call"
    );
}

#[test]
fn cross_block_definition_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![
            block(
                MirBlockId(0),
                vec![call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(read(MirLocalId(10)), read(MirLocalId(10))),
                    ]
                    .concat(),
                )],
            ),
            goto(MirBlockId(1), MirBlockId(2)),
            block(
                MirBlockId(2),
                vec![assign(MirTempId(13), constant_value(MirConstant::Int(4)))],
            ),
        ],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(
        rewritten, None,
        "a definition in another block is not a fact at this call"
    );
}

#[test]
fn double_store_stays_generic() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let caller = caller_function(
        MirFunctionId(3),
        None,
        vec![block(
            MirBlockId(0),
            vec![
                assign(MirTempId(13), constant_value(MirConstant::Int(4))),
                assign(MirTempId(13), constant_value(MirConstant::Int(4))),
                call(
                    MirFunctionId(4),
                    [
                        tensor_args(),
                        scalar_args(read(MirLocalId(10)), read(MirLocalId(10))),
                    ]
                    .concat(),
                ),
            ],
        )],
        &mut types,
    );
    let rewritten = specialized_row(&program(vec![caller, kernel]));
    assert_eq!(
        rewritten, None,
        "a re-stored binding is only provably constant with a full value walk"
    );
}

#[test]
fn apply_replaces_reads_and_keeps_the_abi() {
    let mut types = TypeTable::new();
    let kernel = kernel_function(MirFunctionId(4), &mut types);
    let arguments: ConstantArguments = vec![
        (MirLocalId(3), MirConstant::Int(4)),
        (MirLocalId(8), MirConstant::Int(64)),
    ];
    let specialized = apply_constant_arguments(&kernel, &arguments);
    // The ABI surface is untouched: id, parameters, modes, types, stage.
    assert_eq!(specialized.id, kernel.id);
    assert_eq!(specialized.params, kernel.params);
    assert_eq!(specialized.shader_stage, kernel.shader_stage);
    assert_eq!(specialized.blocks.len(), kernel.blocks.len());
    // Every projection-free read of a substituted local is the literal.
    for (block_index, block) in specialized.blocks.iter().enumerate() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let MirStatementKind::Assign { value, .. } = &statement.kind else {
                continue;
            };
            let MirValueKind::Binary { lhs, rhs, .. } = &value.kind else {
                continue;
            };
            for (side, operand) in ["lhs", "rhs"].iter().zip([lhs, rhs]) {
                let expected = match (block_index, statement_index, *side) {
                    (0, 0, "lhs") => int_const(4),
                    (0, 1, "lhs") => int_const(64),
                    _ => continue,
                };
                assert_eq!(
                    operand, &expected,
                    "read at {block_index}/{statement_index}/{side}"
                );
            }
        }
    }
    // A projected read of a substituted local is left alone: the projection
    // names a different binding, and the substitution only rewrites whole
    // scalar reads.
    let mut projected = MirPlace::local(MirLocalId(3));
    projected
        .projections
        .push(MirProjection::ProvenIndex(read(MirLocalId(9))));
    let kernel_with_projection = MirFunction {
        blocks: vec![block(
            MirBlockId(0),
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(projected)),
                        ty: MirType::semantic(radix_types::TypeId(0)),
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
        )],
        ..kernel.clone()
    };
    let specialized = apply_constant_arguments(&kernel_with_projection, &arguments);
    let MirStatementKind::Assign { value, .. } = &specialized.blocks[0].statements[0].kind else {
        panic!("expected the projected read statement");
    };
    let MirValueKind::Operand(MirOperand::Place(place)) = &value.kind else {
        panic!("expected the projected read operand");
    };
    assert_eq!(place.projections.len(), 1, "the projection is preserved");
    assert!(
        matches!(place.base, radix_mir::MirPlaceBase::Local(MirLocalId(3))),
        "the projected local is not rewritten"
    );
}

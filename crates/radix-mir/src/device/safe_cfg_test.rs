//! Gap-identity suite for the structurize-based CFG admission in `safe`.
//!
//! Each test hand-builds the MIR of one former control-flow recognizer shape and asserts the
//! gate's gap identity (slug + shape), never prose. Branch, goto, and loop shapes that
//! `crate::structurize` gives a region tree are admitted (formerly they needed a per-shape
//! recognizer match, so extra statements in a goto chain or an arm refused the whole body).
//! Both switch shapes record `device switch terminator`: the structurizer refuses Switch, so a
//! multi-block switch body loses shared-gate admission until its target consumes the region
//! tree. An irreducible CFG keeps `device multi-block control flow`. Builders are fixture-local;
//! indexed-write shapes intern a four-element f32 tensor, and the classify helper rewrites that
//! type's view row into a device handle, the locus real device lowering gives kernel tensors.

use super::*;
use crate::validate::ValidatedMir;
use crate::{
    MirBlock, MirBlockId, MirConstant, MirDeviceViewLayout, MirFunction, MirFunctionId,
    MirLayoutKind, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProgram, MirProjection, MirScalarLayout, MirStatement, MirStatementKind,
    MirSwitchCase, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind,
};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{IndexExpr, Lowerability, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn test_span() -> Span {
    Span::default()
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Fractus, NumericWidth::F32))
}

/// An unnamed owned f32 parameter at `local`; the only declared parameter in every fixture.
fn param(local: MirLocalId, ty: MirType) -> MirParam {
    MirParam {
        local,
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: test_span(),
    }
}

/// An unnamed mutable f32 local; fixtures initialize it on every reaching path.
fn local(id: MirLocalId, ty: MirType) -> MirLocal {
    MirLocal {
        id,
        name: None,
        ty,
        mutable: true,
        span: test_span(),
    }
}

/// `place ← operand` as a plain scalar assignment with a fixture-local value id.
fn assign(id: MirValueId, place: MirPlace, operand: MirOperand, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id,
                kind: MirValueKind::Operand(operand),
                ty,
                span: test_span(),
            },
        },
        span: test_span(),
    }
}

fn goto(target: MirBlockId) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Goto(target),
        span: test_span(),
    }
}

fn branch(then_block: MirBlockId, else_block: MirBlockId) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Branch {
            condition: MirOperand::Constant(MirConstant::Bool(true)),
            then_block,
            else_block,
        },
        span: test_span(),
    }
}

fn switch(case_target: MirBlockId, default_target: MirBlockId) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Switch {
            value: MirOperand::Constant(MirConstant::Bool(true)),
            cases: vec![MirSwitchCase {
                value: MirConstant::Bool(true),
                target: case_target,
            }],
            default: default_target,
        },
        span: test_span(),
    }
}

fn return_param() -> MirTerminator {
    return_local(MirLocalId(0))
}

/// `return <local>`; value-join shapes return the join local, not the parameter.
fn return_local(target: MirLocalId) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(target)))),
        span: test_span(),
    }
}

fn return_none() -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(None),
        span: test_span(),
    }
}

fn unreachable_term() -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Unreachable,
        span: test_span(),
    }
}

/// `local ← operand` as a plain scalar assignment to the given local.
fn assign_local(
    id: MirValueId,
    target: MirLocalId,
    operand: MirOperand,
    ty: MirType,
) -> MirStatement {
    assign(id, MirPlace::local(target), operand, ty)
}

/// The indexed element place `base[index]` with a plain (unproven) index projection.
fn indexed_element(base: MirLocalId, index: MirLocalId) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(base),
        projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
            index,
        )))],
    }
}

/// `output[index] ← value`: the indexed output write the former indexed-write recognizers
/// required.
fn indexed_write(
    id: MirValueId,
    output: MirLocalId,
    index: MirLocalId,
    value: MirOperand,
    ty: MirType,
) -> MirStatement {
    assign(id, indexed_element(output, index), value, ty)
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: test_span(),
    }
}

fn empty_block(id: u32, terminator: MirTerminator) -> MirBlock {
    block(id, Vec::new(), terminator)
}

/// Package scalar fixtures as the kernel function this suite classifies: validate, then apply
/// the shared device-safe gate with a function-id kernel role. Tensor fixtures get their
/// default view rows rewritten to device handles first, mirroring real device lowering.
fn classify_kernel(types: &TypeTable, program: MirProgram) -> Lowerability {
    let mut validation = MirValidationContext::new(types);
    attach_device_handle_layouts(&mut validation);
    let validated = ValidatedMir::new(program, validation).expect("fixture MIR validates");
    let device = MirDeviceContext {
        by_function_id: FxHashMap::from_iter([(MirFunctionId(0), MirDeviceRole::Kernel)]),
        ..MirDeviceContext::default()
    };
    classify_device_safe(&validated, &device)
}

/// Rewrite every default tensor view row into a dense rank-one device handle, the locus real
/// device lowering gives kernel tensors; the shared gate refuses a host-owned kernel tensor.
fn attach_device_handle_layouts(validation: &mut MirValidationContext<'_>) {
    let mut device_rows = Vec::new();
    for index in 0..validation.types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; test type arenas stay far below u32::MAX"
        )]
        let ty = TypeId(index as u32);
        let Ok(layout) = validation.layouts.layout_for_type(MirType::semantic(ty)) else {
            continue;
        };
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            continue;
        };
        device_rows.push((ty, view.element, view.rank));
    }
    for (ty, element, rank) in device_rows {
        let mut handle = MirDeviceViewLayout::device_handle_row_major(MirScalarLayout::F32, rank);
        handle.element = element;
        validation
            .layouts
            .set_type_layout(ty, MirLayoutKind::DeviceView(handle));
    }
}

/// Intern `(tensor<f32, 4>, f32, u32, vacuum)` for the indexed-write fixtures, with semantic
/// MIR types.
fn indexed_types(types: &mut TypeTable) -> (MirType, MirType, MirType, MirType) {
    let f32_id = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let len = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, len)));
    let f32_ty = MirType::semantic(f32_id);
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Numerus, NumericWidth::U32));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Vacuum));
    (tensor_ty, f32_ty, u32_ty, vacuum_ty)
}

/// The indexed kernel layout the former indexed-write recognizers assumed: parameters 0/1 are
/// four-element f32 tensors, parameter 2 is the u32 index, and local 3 is mutable loop state.
fn indexed_kernel_parts(
    types: &mut TypeTable,
) -> (
    Vec<MirParam>,
    Vec<MirLocal>,
    MirType,
    MirType,
    MirType,
    MirType,
) {
    let (tensor_ty, f32_ty, u32_ty, vacuum_ty) = indexed_types(types);
    let params = vec![
        param(MirLocalId(0), tensor_ty),
        param(MirLocalId(1), tensor_ty),
        param(MirLocalId(2), u32_ty.clone()),
    ];
    let locals = vec![local(MirLocalId(3), f32_ty.clone())];
    (params, locals, f32_ty, u32_ty, vacuum_ty, tensor_ty)
}

fn kernel_program(
    param_ty: MirType,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirProgram {
    program_for(
        vec![param(MirLocalId(0), param_ty)],
        locals,
        blocks,
        return_ty,
    )
}

fn program_for(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params,
            locals,
            temps: Vec::new(),
            blocks,
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: test_span(),
        }],
    }
}

fn assert_gap(result: &Lowerability, slug: &str, shape: &str, message: &str) {
    let Lowerability::Rejected(gaps) = result else {
        panic!("{message}: got {result:?}");
    };
    assert!(
        gaps.iter()
            .any(|gap| gap.slug() == slug && gap.shape() == shape),
        "{message}: expected {slug}/{shape}, got {gaps:?}"
    );
}

fn assert_admitted(result: &Lowerability, message: &str) {
    assert!(result.is_capable(), "{message}: got {result:?}");
}

/// The former `is_structured_return_branch` shape: an entry branch whose arms each return.
#[test]
fn return_branch_shape_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        Vec::new(),
        vec![
            empty_block(MirBlockId(0).0, branch(MirBlockId(1), MirBlockId(2))),
            empty_block(MirBlockId(1).0, return_param()),
            empty_block(MirBlockId(2).0, return_param()),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a value-returning branch shape must be admitted through structurize",
    );
}

/// The former goto recognizers refused a chain with statements off the recognized target block;
/// structurize gives that CFG a region tree, so the shape is now admitted.
#[test]
fn goto_chain_with_intermediate_statement_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        vec![local(MirLocalId(1), ty)],
        vec![
            block(
                MirBlockId(0).0,
                vec![assign(
                    MirValueId(0),
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            block(
                MirBlockId(1).0,
                vec![assign(
                    MirValueId(1),
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    ty,
                )],
                goto(MirBlockId(2)),
            ),
            empty_block(MirBlockId(2).0, return_param()),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a goto chain with an intermediate statement must be admitted through structurize",
    );
}

/// The former `is_structured_scalar_loop` shape: header branch, body back edge, exit return.
#[test]
fn scalar_loop_shape_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        vec![local(MirLocalId(1), ty)],
        vec![
            block(
                MirBlockId(0).0,
                vec![assign(
                    MirValueId(0),
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(3))),
            block(
                MirBlockId(2).0,
                vec![assign(
                    MirValueId(1),
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(3).0, return_param()),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a scalar loop shape must be admitted through structurize",
    );
}

/// The former `is_structured_scalar_loop_break` shape: a nested body branch with a break edge
/// to the loop continuation.
#[test]
fn scalar_loop_with_break_shape_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        vec![local(MirLocalId(1), ty)],
        vec![
            block(
                MirBlockId(0).0,
                vec![assign(
                    MirValueId(0),
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(5))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(3), MirBlockId(4))),
            block(
                MirBlockId(3).0,
                vec![assign(
                    MirValueId(1),
                    MirPlace::local(MirLocalId(1)),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(4).0, goto(MirBlockId(5))),
            empty_block(MirBlockId(5).0, return_param()),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a scalar loop with a break edge must be admitted through structurize",
    );
}

/// The former `is_structured_scalar_switch` shape now records `device switch terminator`: the
/// structurizer refuses Switch, so the multi-block gate also fires.
#[test]
fn scalar_switch_shape_records_switch_terminator() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        Vec::new(),
        vec![
            empty_block(MirBlockId(0).0, switch(MirBlockId(1), MirBlockId(2))),
            empty_block(MirBlockId(1).0, return_param()),
            empty_block(MirBlockId(2).0, return_param()),
        ],
        ty,
    );
    let verdict = classify_kernel(&types, program);

    assert_gap(
        &verdict,
        "target-policy-rejection",
        "device switch terminator",
        "a scalar switch shape must record the switch terminator gap",
    );
    assert_gap(
        &verdict,
        "target-policy-rejection",
        "device multi-block control flow",
        "a switch body must also lose the multi-block allowance",
    );
}

/// The former `is_structured_indexed_write_switch` shape (switch arms threading a goto) records
/// the same switch terminator gap; its goto arms gain no separate admission either.
#[test]
fn indexed_switch_shape_records_switch_terminator() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        Vec::new(),
        vec![
            empty_block(MirBlockId(0).0, switch(MirBlockId(1), MirBlockId(2))),
            empty_block(MirBlockId(1).0, goto(MirBlockId(3))),
            empty_block(MirBlockId(2).0, return_param()),
            empty_block(MirBlockId(3).0, return_param()),
        ],
        ty,
    );
    let verdict = classify_kernel(&types, program);

    assert_gap(
        &verdict,
        "target-policy-rejection",
        "device switch terminator",
        "an indexed-write switch shape must record the switch terminator gap",
    );
    assert_gap(
        &verdict,
        "target-policy-rejection",
        "device multi-block control flow",
        "an indexed-write switch body must also lose the multi-block allowance",
    );
}

/// Two loop headers entered from outside the cycle leave no back edge to a dominator, so the
/// structurizer refuses and the multi-block gap keeps its identity.
#[test]
fn irreducible_cfg_records_multi_block_gap() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        Vec::new(),
        vec![
            empty_block(MirBlockId(0).0, branch(MirBlockId(1), MirBlockId(2))),
            empty_block(MirBlockId(1).0, goto(MirBlockId(3))),
            empty_block(MirBlockId(2).0, goto(MirBlockId(4))),
            empty_block(MirBlockId(3).0, branch(MirBlockId(4), MirBlockId(5))),
            empty_block(MirBlockId(4).0, goto(MirBlockId(3))),
            empty_block(MirBlockId(5).0, return_param()),
        ],
        ty,
    );
    let verdict = classify_kernel(&types, program);

    assert_gap(
        &verdict,
        "target-policy-rejection",
        "device multi-block control flow",
        "an irreducible CFG must record the multi-block gap",
    );
    assert_gap(
        &verdict,
        "target-policy-rejection",
        "device goto terminator",
        "an irreducible CFG must keep its raw goto edges visible",
    );
}

/// The former `is_structured_scalar_loop_continue` shape: the control block returns to the loop
/// condition instead of the exit, and structurize gives that CFG a region tree.
#[test]
fn scalar_loop_continue_shape_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        vec![local(MirLocalId(1), ty)],
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(1),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(5))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(3), MirBlockId(4))),
            empty_block(MirBlockId(3).0, goto(MirBlockId(1))),
            block(
                MirBlockId(4).0,
                vec![assign_local(
                    MirValueId(1),
                    MirLocalId(1),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(5).0, return_param()),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a scalar loop continue shape must be admitted through structurize",
    );
}

/// The former `is_structured_nested_scalar_loop_branch` shape: an inner branch whose both arms
/// update the loop local before reaching the condition again.
#[test]
fn nested_scalar_loop_branch_shape_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        vec![local(MirLocalId(1), ty)],
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(1),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(3))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(4), MirBlockId(5))),
            empty_block(MirBlockId(3).0, return_param()),
            block(
                MirBlockId(4).0,
                vec![assign_local(
                    MirValueId(1),
                    MirLocalId(1),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    ty,
                )],
                goto(MirBlockId(5)),
            ),
            block(
                MirBlockId(5).0,
                vec![assign_local(
                    MirValueId(2),
                    MirLocalId(1),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    ty,
                )],
                goto(MirBlockId(1)),
            ),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a nested scalar loop branch shape must be admitted through structurize",
    );
}

/// The former `is_structured_value_join_branch` shape: both arms assign the local the join
/// block returns.
#[test]
fn value_join_branch_shape_is_admitted() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let program = kernel_program(
        ty,
        vec![local(MirLocalId(1), ty)],
        vec![
            empty_block(MirBlockId(0).0, branch(MirBlockId(1), MirBlockId(3))),
            block(
                MirBlockId(1).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(1),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    ty,
                )],
                goto(MirBlockId(2)),
            ),
            empty_block(MirBlockId(2).0, return_local(MirLocalId(1))),
            empty_block(MirBlockId(3).0, goto(MirBlockId(4))),
            block(
                MirBlockId(4).0,
                vec![assign_local(
                    MirValueId(1),
                    MirLocalId(1),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    ty,
                )],
                goto(MirBlockId(2)),
            ),
        ],
        ty,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a value join branch shape must be admitted through structurize",
    );
}

/// The former `is_structured_indexed_write_loop` shape: a loop whose body writes one indexed
/// output element and updates the loop local.
#[test]
fn indexed_write_loop_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(3))),
            block(
                MirBlockId(2).0,
                vec![
                    indexed_write(
                        MirValueId(1),
                        MirLocalId(1),
                        MirLocalId(2),
                        MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                        f32,
                    ),
                    assign_local(
                        MirValueId(2),
                        MirLocalId(3),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                        f32,
                    ),
                ],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(3).0, return_none()),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "an indexed write loop shape must be admitted through structurize",
    );
}

/// The former `is_structured_indexed_write_loop_break` shape: a nested body branch whose
/// control block targets the loop exit.
#[test]
fn indexed_write_loop_break_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(5))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(3), MirBlockId(4))),
            empty_block(MirBlockId(3).0, goto(MirBlockId(5))),
            block(
                MirBlockId(4).0,
                vec![
                    indexed_write(
                        MirValueId(1),
                        MirLocalId(1),
                        MirLocalId(2),
                        MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                        f32,
                    ),
                    assign_local(
                        MirValueId(2),
                        MirLocalId(3),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                        f32,
                    ),
                ],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(5).0, return_none()),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "an indexed write loop break shape must be admitted through structurize",
    );
}

/// The former `is_structured_indexed_write_loop_continue` shape: the same nested branch with
/// the control block returning to the condition.
#[test]
fn indexed_write_loop_continue_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(5))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(3), MirBlockId(4))),
            empty_block(MirBlockId(3).0, goto(MirBlockId(1))),
            block(
                MirBlockId(4).0,
                vec![
                    indexed_write(
                        MirValueId(1),
                        MirLocalId(1),
                        MirLocalId(2),
                        MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                        f32,
                    ),
                    assign_local(
                        MirValueId(2),
                        MirLocalId(3),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                        f32,
                    ),
                ],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(5).0, return_none()),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "an indexed write loop continue shape must be admitted through structurize",
    );
}

/// The former `is_structured_nested_indexed_write_loop_branch` shape: an inner branch whose
/// continuation writes one indexed element and updates the loop local.
#[test]
fn nested_indexed_write_loop_branch_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(3))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(4), MirBlockId(5))),
            empty_block(MirBlockId(3).0, return_none()),
            block(
                MirBlockId(4).0,
                vec![assign_local(
                    MirValueId(1),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    f32,
                )],
                goto(MirBlockId(5)),
            ),
            block(
                MirBlockId(5).0,
                vec![
                    indexed_write(
                        MirValueId(2),
                        MirLocalId(1),
                        MirLocalId(2),
                        MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                        f32,
                    ),
                    assign_local(
                        MirValueId(3),
                        MirLocalId(3),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                        f32,
                    ),
                ],
                goto(MirBlockId(1)),
            ),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a nested indexed write loop branch shape must be admitted through structurize",
    );
}

/// The former `is_structured_nested_indexed_write_loop_break` shape: a nested branch whose
/// control block targets the outer loop exit.
#[test]
fn nested_indexed_write_loop_break_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(3))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(4), MirBlockId(5))),
            empty_block(MirBlockId(3).0, return_none()),
            empty_block(MirBlockId(4).0, branch(MirBlockId(6), MirBlockId(7))),
            block(
                MirBlockId(5).0,
                vec![
                    indexed_write(
                        MirValueId(1),
                        MirLocalId(1),
                        MirLocalId(2),
                        MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                        f32,
                    ),
                    assign_local(
                        MirValueId(2),
                        MirLocalId(3),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                        f32,
                    ),
                ],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(6).0, goto(MirBlockId(3))),
            block(
                MirBlockId(7).0,
                vec![assign_local(
                    MirValueId(3),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    f32,
                )],
                goto(MirBlockId(5)),
            ),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a nested indexed write loop break shape must be admitted through structurize",
    );
}

/// The former `is_structured_nested_indexed_write_loop_continue` shape: the same nested branch
/// with the control block returning to the condition.
#[test]
fn nested_indexed_write_loop_continue_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            block(
                MirBlockId(0).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(1).0, branch(MirBlockId(2), MirBlockId(3))),
            empty_block(MirBlockId(2).0, branch(MirBlockId(4), MirBlockId(5))),
            empty_block(MirBlockId(3).0, return_none()),
            empty_block(MirBlockId(4).0, branch(MirBlockId(6), MirBlockId(7))),
            block(
                MirBlockId(5).0,
                vec![
                    indexed_write(
                        MirValueId(1),
                        MirLocalId(1),
                        MirLocalId(2),
                        MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                        f32,
                    ),
                    assign_local(
                        MirValueId(2),
                        MirLocalId(3),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                        f32,
                    ),
                ],
                goto(MirBlockId(1)),
            ),
            empty_block(MirBlockId(6).0, goto(MirBlockId(1))),
            block(
                MirBlockId(7).0,
                vec![assign_local(
                    MirValueId(3),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    f32,
                )],
                goto(MirBlockId(5)),
            ),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "a nested indexed write loop continue shape must be admitted through structurize",
    );
}

/// The former `is_structured_indexed_write_goto` shape: entry threads a goto straight to a
/// block whose only work is one indexed output write.
#[test]
fn indexed_write_goto_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            empty_block(MirBlockId(0).0, goto(MirBlockId(1))),
            block(
                MirBlockId(1).0,
                vec![indexed_write(
                    MirValueId(0),
                    MirLocalId(1),
                    MirLocalId(2),
                    MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                    f32,
                )],
                return_none(),
            ),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "an indexed write goto shape must be admitted through structurize",
    );
}

/// The former `is_structured_indexed_write_branch` shape: two arms that each write one indexed
/// element before joining in one return block.
#[test]
fn indexed_write_branch_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            empty_block(MirBlockId(0).0, branch(MirBlockId(1), MirBlockId(4))),
            block(
                MirBlockId(1).0,
                vec![indexed_write(
                    MirValueId(0),
                    MirLocalId(1),
                    MirLocalId(2),
                    MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                    f32,
                )],
                goto(MirBlockId(3)),
            ),
            empty_block(MirBlockId(2).0, unreachable_term()),
            empty_block(MirBlockId(3).0, return_none()),
            empty_block(MirBlockId(4).0, goto(MirBlockId(5))),
            block(
                MirBlockId(5).0,
                vec![indexed_write(
                    MirValueId(1),
                    MirLocalId(1),
                    MirLocalId(2),
                    MirOperand::Place(indexed_element(MirLocalId(0), MirLocalId(2))),
                    f32,
                )],
                goto(MirBlockId(3)),
            ),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "an indexed write branch shape must be admitted through structurize",
    );
}

/// The former `is_structured_indexed_value_join_branch` shape: both arms assign the join local,
/// and the join block writes it to one indexed output element.
#[test]
fn indexed_value_join_branch_shape_is_admitted() {
    let mut types = TypeTable::new();
    let (params, locals, f32, _u32, vacuum, _tensor) = indexed_kernel_parts(&mut types);
    let program = program_for(
        params,
        locals,
        vec![
            empty_block(MirBlockId(0).0, branch(MirBlockId(1), MirBlockId(3))),
            block(
                MirBlockId(1).0,
                vec![assign_local(
                    MirValueId(0),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    f32,
                )],
                goto(MirBlockId(2)),
            ),
            block(
                MirBlockId(2).0,
                vec![indexed_write(
                    MirValueId(1),
                    MirLocalId(1),
                    MirLocalId(2),
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    f32,
                )],
                return_none(),
            ),
            empty_block(MirBlockId(3).0, goto(MirBlockId(4))),
            block(
                MirBlockId(4).0,
                vec![assign_local(
                    MirValueId(2),
                    MirLocalId(3),
                    MirOperand::Constant(MirConstant::Float(1.0)),
                    f32,
                )],
                goto(MirBlockId(2)),
            ),
        ],
        vacuum,
    );

    assert_admitted(
        &classify_kernel(&types, program),
        "an indexed value join branch shape must be admitted through structurize",
    );
}

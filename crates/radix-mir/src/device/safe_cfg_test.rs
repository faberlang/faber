//! Gap-identity suite for the structurize-based CFG admission in `safe`.
//!
//! Each test hand-builds the MIR of one former control-flow recognizer shape and asserts the
//! gate's gap identity (slug + shape), never prose. Branch, goto, and loop shapes that
//! `crate::structurize` gives a region tree are admitted (formerly they needed a per-shape
//! recognizer match, so extra statements in a goto chain or an arm refused the whole body).
//! Both switch shapes record `device switch terminator`: the structurizer refuses Switch, so a
//! multi-block switch body loses shared-gate admission until its target consumes the region
//! tree. An irreducible CFG keeps `device multi-block control flow`. Builders are fixture-local;
//! they intern scalar types only, so no device tensor layout facts are needed.

use super::*;
use crate::validate::ValidatedMir;
use crate::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirStatement, MirStatementKind,
    MirSwitchCase, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind,
};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{Lowerability, NumericWidth, Primitive, TypeTable};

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
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
        span: test_span(),
    }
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
/// the shared device-safe gate with a function-id kernel role.
fn classify_kernel(types: &TypeTable, program: MirProgram) -> Lowerability {
    let validation = MirValidationContext::new(types);
    let validated = ValidatedMir::new(program, validation).expect("fixture MIR validates");
    let device = MirDeviceContext {
        by_function_id: FxHashMap::from_iter([(MirFunctionId(0), MirDeviceRole::Kernel)]),
        ..MirDeviceContext::default()
    };
    classify_device_safe(&validated, &device)
}

fn kernel_program(
    param_ty: MirType,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(MirLocalId(0), param_ty)],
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

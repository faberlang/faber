//! CLIF JIT differential for the shared generator-frame pass.
//!
//! The untransformed generator runs through CLIF's stepped lazy cursor; the
//! transformed generator runs as the init/resume frame machine on the same
//! CLIF JIT harness. Both consume the unbounded corpus lazy-cursor shape with
//! `rumpe` and must print the same interleaved producer/consumer lines.

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::generator_frame::{GeneratorFrameLayout, lower_generator};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand,
    MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValueKind,
};
use radix_types::{Primitive, TypeTable};

fn typed_local(id: u32, ty: MirType) -> MirLocal {
    MirLocal { id: MirLocalId(id), name: None, ty, mutable: true, span: Span::default() }
}

fn runtime_to(
    destination: radix_mir::MirPlace,
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call: MirRuntimeCall { intrinsic, args, return_ty: ty },
        },
        span: Span::default(),
    }
}

fn value_assign(id: u32, place: radix_mir::MirPlace, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: radix_mir::MirValue { id: radix_mir::MirValueId(id), kind, ty, span: Span::default() },
        },
        span: Span::default(),
    }
}

/// The `infinite-sync-cursor-with-early-break-terminates` corpus shape: a
/// generator that prints before each of its unbounded yields, and a consumer
/// that prints each value and stops with `rumpe` at one.
fn lazy_cursor_generator(types: &mut TypeTable, interner: &mut Interner) -> (MirFunction, MirType) {
    let int = types.primitive(Primitive::Int);
    let mir_int = MirType::semantic(int);
    let text = types.primitive(Primitive::String);
    let mir_text = MirType::semantic(text);
    let template = interner.intern("produce §");
    let function = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(7)),
        name: None,
        params: Vec::new(),
        locals: vec![typed_local(0, mir_int)],
        temps: vec![
            radix_mir::MirTemp { id: radix_mir::MirTempId(0), ty: mir_text, span: Span::default() },
            radix_mir::MirTemp { id: radix_mir::MirTempId(1), ty: mir_int, span: Span::default() },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![value_assign(
                    0,
                    radix_mir::MirPlace::local(MirLocalId(0)),
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    mir_int,
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: Span::default() },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![
                    runtime_to(
                        radix_mir::MirPlace::temp(radix_mir::MirTempId(0)),
                        MirIntrinsic::FormatString { template },
                        vec![MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(0)))],
                        mir_text,
                    ),
                    console_fixture_test::line(
                        MirOperand::Temp(radix_mir::MirTempId(0)),
                        MirType::semantic(types.primitive(Primitive::Void)),
                    ),
                    runtime_to(
                        radix_mir::MirPlace::temp(radix_mir::MirTempId(1)),
                        MirIntrinsic::Suspend,
                        vec![MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(0)))],
                        mir_int,
                    ),
                    value_assign(
                        1,
                        radix_mir::MirPlace::local(MirLocalId(0)),
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs: MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        mir_int,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: Span::default() },
                span: Span::default(),
            },
        ],
        return_ty: mir_int,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    (function, mir_int)
}

/// Native consumer: `for from naturals() let n { print n; if n >= 1 { break } }`.
///
/// Uses the `MirTemp`-based stepped-walk shape recognized by `radix-mir-clif`'s
/// stepped cursor lowering.
fn native_consumer(types: &mut TypeTable, interner: &mut Interner, mir_int: MirType) -> MirFunction {
    let int = mir_int.semantic_id();
    let cursor = types.cursor(int);
    let bool_ty = types.primitive(Primitive::Bool);
    let text = types.primitive(Primitive::String);
    let vacuum = types.primitive(Primitive::Void);
    let mir_cursor = MirType::semantic(cursor);
    let mir_bool = MirType::semantic(bool_ty);
    let mir_text = MirType::semantic(text);
    let mir_vacuum = MirType::semantic(vacuum);
    let template = interner.intern("consume §");
    let done = interner.intern("done");
    let local = |index: u32| radix_mir::MirPlace::local(MirLocalId(index));
    let temp = |index: u32| radix_mir::MirPlace::temp(radix_mir::MirTempId(index));
    let mut element = temp(0);
    element
        .projections
        .push(radix_mir::MirProjection::Index(MirOperand::Place(local(0))));
    MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![typed_local(0, mir_int), typed_local(1, mir_int)],
        temps: vec![
            radix_mir::MirTemp { id: radix_mir::MirTempId(0), ty: mir_cursor, span: Span::default() },
            radix_mir::MirTemp { id: radix_mir::MirTempId(1), ty: mir_int, span: Span::default() },
            radix_mir::MirTemp { id: radix_mir::MirTempId(2), ty: mir_bool, span: Span::default() },
            radix_mir::MirTemp { id: radix_mir::MirTempId(3), ty: mir_bool, span: Span::default() },
            radix_mir::MirTemp { id: radix_mir::MirTempId(4), ty: mir_int, span: Span::default() },
            radix_mir::MirTemp { id: radix_mir::MirTempId(5), ty: mir_text, span: Span::default() },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    runtime_to(
                        temp(0),
                        MirIntrinsic::CursorStream(radix_mir::MirCursorStream { callee: DefId(7), stepped: true }),
                        Vec::new(),
                        mir_cursor,
                    ),
                    value_assign(
                        0,
                        local(0),
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        mir_int,
                    ),
                ],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: Span::default() },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![
                    runtime_to(
                        temp(1),
                        MirIntrinsic::Collection(radix_mir::MirCollectionOp::Length),
                        vec![MirOperand::Place(temp(0))],
                        mir_int,
                    ),
                    value_assign(
                        1,
                        temp(2),
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Lt,
                            lhs: MirOperand::Place(local(0)),
                            rhs: MirOperand::Temp(radix_mir::MirTempId(1)),
                        },
                        mir_bool,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(radix_mir::MirTempId(2)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(4),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    value_assign(2, local(1), MirValueKind::Operand(MirOperand::Place(element)), mir_int),
                    runtime_to(
                        temp(5),
                        MirIntrinsic::FormatString { template },
                        vec![MirOperand::Place(local(1))],
                        mir_text,
                    ),
                    console_fixture_test::line(MirOperand::Temp(radix_mir::MirTempId(5)), mir_vacuum),
                    value_assign(
                        3,
                        temp(3),
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::GtEq,
                            lhs: MirOperand::Place(local(1)),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        mir_bool,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(radix_mir::MirTempId(3)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(3),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![
                    value_assign(
                        4,
                        temp(4),
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs: MirOperand::Place(local(0)),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        mir_int,
                    ),
                    value_assign(
                        5,
                        local(0),
                        MirValueKind::Operand(MirOperand::Temp(radix_mir::MirTempId(4))),
                        mir_int,
                    ),
                ],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: Span::default() },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![console_fixture_test::line(
                    MirOperand::Constant(MirConstant::String(done)),
                    mir_vacuum,
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: Span::default() },
                span: Span::default(),
            },
        ],
        return_ty: mir_vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// Machine consumer: init once, then resume until the status is not yielded,
/// stopping with `rumpe` after the same value.
fn machine_consumer(
    types: &mut TypeTable,
    interner: &mut Interner,
    mir_int: MirType,
    resume_id: MirFunctionId,
) -> MirFunction {
    let bool_ty = types.primitive(Primitive::Bool);
    let text = types.primitive(Primitive::String);
    let vacuum = types.primitive(Primitive::Void);
    let mir_bool = MirType::semantic(bool_ty);
    let mir_text = MirType::semantic(text);
    let mir_vacuum = MirType::semantic(vacuum);
    let template = interner.intern("consume §");
    let done = interner.intern("done");
    let frame_ty = MirType::semantic(types.record([
        (interner.intern("state"), types.primitive(Primitive::Int)),
        (interner.intern("i"), types.primitive(Primitive::Int)),
        (interner.intern("formatted"), types.primitive(Primitive::String)),
        (interner.intern("yielded"), types.primitive(Primitive::Int)),
    ]));
    let c = |index: u32| radix_mir::MirPlace::local(MirLocalId(index));
    MirFunction {
        id: MirFunctionId(3),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            typed_local(0, frame_ty),
            typed_local(1, mir_int),
            typed_local(2, mir_int),
            typed_local(3, mir_bool),
        ],
        temps: vec![radix_mir::MirTemp { id: radix_mir::MirTempId(0), ty: mir_text, span: Span::default() }],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(c(0)),
                            callee: radix_mir::MirCallee::Function(MirFunctionId(0)),
                            args: Vec::new(),
                        },
                        span: Span::default(),
                    },
                    value_assign(
                        0,
                        c(1),
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        mir_int,
                    ),
                ],
                terminator: MirTerminator { kind: MirTerminatorKind::Goto(MirBlockId(1)), span: Span::default() },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(c(2)),
                            callee: radix_mir::MirCallee::Function(resume_id),
                            args: vec![MirOperand::Place(c(0)), MirOperand::Place(c(1))],
                        },
                        span: Span::default(),
                    },
                    value_assign(
                        1,
                        c(3),
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Eq,
                            lhs: MirOperand::Place(c(2)),
                            rhs: MirOperand::Constant(MirConstant::Int(0)),
                        },
                        mir_bool,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(c(3)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    runtime_to(
                        radix_mir::MirPlace::temp(radix_mir::MirTempId(0)),
                        MirIntrinsic::FormatString { template },
                        vec![MirOperand::Place(c(1))],
                        mir_text,
                    ),
                    console_fixture_test::line(MirOperand::Temp(radix_mir::MirTempId(0)), mir_vacuum),
                    value_assign(
                        2,
                        c(3),
                        MirValueKind::Binary {
                            op: radix_mir::MirBinOp::GtEq,
                            lhs: MirOperand::Place(c(1)),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        mir_bool,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(c(3)),
                        then_block: MirBlockId(3),
                        else_block: MirBlockId(1),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![console_fixture_test::line(
                    MirOperand::Constant(MirConstant::String(done)),
                    mir_vacuum,
                )],
                terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span: Span::default() },
                span: Span::default(),
            },
        ],
        return_ty: mir_vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// The two lowerings print identical interleaved producer/consumer output and
/// both stop on `rumpe` against the unbounded generator. The corpus case in
/// `corpus/behavior/lazy-cursor/infinite-sync-cursor-with-early-break-terminates`
/// is this shape.
#[test]
fn runner_differential_matches_lazy_cursor_interleaving_and_rumpe() {
    use crate::clif_jit_test::run_clif_jit_function;
    use radix_mir::validate::ValidatedMir;

    // Untransformed: CLIF JIT runs the generator through its stepped cursor.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (generator, mir_int) = lazy_cursor_generator(&mut types, &mut interner);
    let native = native_consumer(&mut types, &mut interner, mir_int);
    let native_program = MirProgram { functions: vec![generator.clone(), native] };
    let (native_program, native_types, native_interner) =
        console_fixture_test::finish(&native_program, &types, &interner, false);
    let mut native_context = MirValidationContext::new(&native_types);
    native_context.sermo_def = Some(radix_hir::DefId(9000));
    native_context.meus_def = Some(radix_hir::DefId(9001));
    native_context.interner = radix_mir::MirInterner::Borrowed(&native_interner);
    let validated = ValidatedMir::new(native_program, native_context).expect("native lazy-cursor fixture validates");
    let native_lines = run_clif_jit_function(&validated, &native_interner, MirFunctionId(2));

    // Transformed: shared pass builds init/resume from a real type table.
    let int = mir_int.semantic_id();
    let mir_text = MirType::semantic(types.primitive(Primitive::String));
    let state = interner.intern("state");
    let slot = interner.intern("i");
    let formatted = interner.intern("formatted");
    let yielded = interner.intern("yielded");
    let frame_ty = MirType::semantic(types.record([
        (state, int),
        (slot, types.primitive(Primitive::Int)),
        (formatted, types.primitive(Primitive::String)),
        (yielded, types.primitive(Primitive::Int)),
    ]));
    let layout = GeneratorFrameLayout {
        frame_ty,
        state_field: state,
        state_ty: mir_int,
        fields: vec![slot],
        temp_fields: vec![formatted, yielded],
        defaults: vec![MirOperand::Constant(MirConstant::Int(0))],
        temp_defaults: vec![
            MirOperand::Constant(MirConstant::String(interner.intern("produce"))),
            MirOperand::Constant(MirConstant::Int(0)),
        ],
        status_ty: mir_int,
        yielded: 0,
        done: 1,
        error: 2,
        resume_id: MirFunctionId(1),
    };
    let machine = lower_generator(&generator, &layout).expect("frame layout matches plan");
    let consumer = machine_consumer(&mut types, &mut interner, mir_int, layout.resume_id);
    let machine_program = MirProgram { functions: vec![machine.init, machine.resume, consumer] };
    let (machine_program, machine_types, machine_interner) =
        console_fixture_test::finish(&machine_program, &types, &interner, false);
    let mut machine_context = MirValidationContext::new(&machine_types);
    machine_context.sermo_def = Some(radix_hir::DefId(9000));
    machine_context.meus_def = Some(radix_hir::DefId(9001));
    machine_context.interner = radix_mir::MirInterner::Borrowed(&machine_interner);
    let validated = ValidatedMir::new(machine_program, machine_context).expect("transformed fixture validates");
    let machine_lines = run_clif_jit_function(&validated, &machine_interner, MirFunctionId(3));
    let _ = mir_text;

    assert_eq!(native_lines, machine_lines);
    assert_eq!(machine_lines, vec!["produce 0", "consume 0", "produce 1", "consume 1", "done"]);
}

// This shared fixture is formatted by radix-mir-clif's rustfmt configuration.
#[rustfmt::skip]
#[path = "../../radix-mir-clif/src/console_fixture_test.rs"]
mod console_fixture_test;

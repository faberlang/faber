//! End-to-end mixed-locale `JitBundle` test driving the shipped `faber-host-clif` runtime setter
//! and rendering paths in one process.

#![cfg(feature = "mir-clif")]

#[path = "support/console_sink.rs"]
mod console_sink;

use std::process::{Command, Stdio};

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCallee, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirSermoOp,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, ValidatedMir,
};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_types::{Primitive, Type, TypeTable};

const CHILD_ENV: &str = "CLIF_BUNDLE_DISPLAY_TOKENS_CHILD";

fn build_shared_tuple_program() -> (TypeTable, Interner, MirProgram) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§\n");
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let tuple_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        integer.semantic_id(),
        boolean.semantic_id(),
    ])));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let handle = MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(900))));
    let view_base = types.intern(Type::Struct(radix_hir::DefId(901)));
    let view = MirType::semantic(types.intern(Type::Applied(
        view_base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let span = Span::new(0, 0);
    let call = |intrinsic, args, destination, return_ty| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span,
    };
    let place = |id| MirPlace::local(MirLocalId(id));

    let param_flag = MirLocalId(0);
    let local_tuple = MirLocalId(1);
    let helper = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_flag,
            name: None,
            ty: boolean,
            mode: MirParamMode::Owned,
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals: vec![
            MirLocal {
                id: param_flag,
                name: None,
                ty: boolean,
                mutable: false,
                span,
            },
            MirLocal {
                id: local_tuple,
                name: None,
                ty: tuple_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: handle,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: view,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: text,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                call(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(route))],
                    Some(place(2)),
                    handle,
                ),
                call(
                    MirIntrinsic::Channel(MirSermoOp::SendView),
                    vec![MirOperand::Place(place(2))],
                    Some(place(3)),
                    view,
                ),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(local_tuple),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    7,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                    param_flag,
                                ))),
                            ]),
                        },
                    },
                    span,
                },
                call(
                    MirIntrinsic::FormatString { template },
                    vec![MirOperand::Place(place(1))],
                    Some(place(4)),
                    text,
                ),
                call(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![MirOperand::Place(place(3)), MirOperand::Place(place(4))],
                    None,
                    void_ty,
                ),
                call(
                    MirIntrinsic::FormatString { template },
                    vec![MirOperand::Place(place(0))],
                    Some(place(4)),
                    text,
                ),
                call(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![MirOperand::Place(place(3)), MirOperand::Place(place(4))],
                    None,
                    void_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        span,
    };

    let make_entry = |id: u32| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: Vec::new(),
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(true))],
                        destination: None,
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(false))],
                        destination: None,
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        span,
    };

    let program = MirProgram {
        functions: vec![helper, make_entry(1), make_entry(2)],
    };
    (types, interner, program)
}

fn run_bundle_in_child() {
    let (types, interner, program) = build_shared_tuple_program();
    let english = DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    };
    let latin = DisplayTokens {
        true_: "verum".to_owned(),
        false_: "falsum".to_owned(),
        none: "nihil".to_owned(),
        tuple: "iuncta".to_owned(),
    };
    let mut context = MirValidationContext::new(&types);
    context.interner = radix_mir::MirInterner::Borrowed(&interner);
    context.sermo_def = Some(radix_hir::DefId(900));
    context.meus_def = Some(radix_hir::DefId(901));
    context.display_tokens.assign(MirFunctionId(1), &english);
    context.display_tokens.assign(MirFunctionId(2), &latin);
    let validated = ValidatedMir::new(program, context).expect("valid mixed-locale MIR");

    let symbols = console_sink::symbols();
    let bundle = radix_mir_clif::emit_jit_functions(
        &validated,
        &interner,
        &symbols,
        None,
        &[MirFunctionId(1), MirFunctionId(2)],
    )
    .expect("mixed-locale bundle emits cleanly");

    let entry_a = bundle.entry_for(MirFunctionId(1)).expect("entry A exists");
    let entry_b = bundle.entry_for(MirFunctionId(2)).expect("entry B exists");

    // Separate runs alternating A / B / A through the shipped runtime setter and renderers.
    for entry in [entry_a, entry_b, entry_a] {
        // SAFETY: `bundle` is live and compiled against the console fixture symbols.
        assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
    }

    // Reusing one arena across A / B / A must also replace the installed tokens.
    // SAFETY: `with_run_arena` supplies a live root arena for all three calls while `bundle` lives.
    unsafe {
        faber_rt_clif::with_run_arena(Vec::new(), |arena| {
            for entry in [entry_a, entry_b, entry_a] {
                assert_eq!(entry(arena), 0);
            }
        });
    }

    // SAFETY: no entry pointers are invoked after releasing the bundle.
    unsafe { bundle.free_memory() };
}

#[test]
fn mixed_locale_bundle_alternates_tuple_and_bool_tokens() {
    if std::env::var_os(CHILD_ENV).is_some() {
        run_bundle_in_child();
        return;
    }

    let output = Command::new(std::env::current_exe().expect("test executable path"))
        .arg("--exact")
        .arg("mixed_locale_bundle_alternates_tuple_and_bool_tokens")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn mixed-locale bundle child");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed ({:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );

    let expected_cycle = [
        "tuple [7, true]",
        "true",
        "tuple [7, false]",
        "false",
        "iuncta [7, verum]",
        "verum",
        "iuncta [7, falsum]",
        "falsum",
        "tuple [7, true]",
        "true",
        "tuple [7, false]",
        "false",
    ];
    let rendered: Vec<&str> = stdout
        .lines()
        .filter(|line| {
            line.starts_with("tuple [")
                || line.starts_with("iuncta [")
                || matches!(*line, "true" | "false" | "verum" | "falsum")
        })
        .collect();
    let expected: Vec<&str> = expected_cycle
        .iter()
        .chain(expected_cycle.iter())
        .copied()
        .collect();
    assert_eq!(rendered, expected, "stdout:\n{stdout}\nstderr:\n{stderr}");
}

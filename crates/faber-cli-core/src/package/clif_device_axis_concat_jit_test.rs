//! End-to-end axis-concat bridge execution: the same `TensorConcat` / `TensorSliceAxis`
//! runtime calls the CLIF lowering emits run on the Cranelift JIT against the real faber
//! bridge (`tensor_concat` / `tensor_slice_axis` in this module), and a non-axis extent
//! mismatch ends the run with the shared executor's message, as the interpreter reports it.

#[path = "../../../faber/tests/support/console_sink.rs"]
mod console_sink;

use super::*;
use radix::module::lexer::{Interner, Span};
use radix_mir::*;
use radix_runtime_contract::trap::{TrapKind, exit_status, trap_line};
use radix_types::{IndexExpr, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    }
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn construct(
    id: u32,
    ty: MirType,
    kind: MirAggregateKind,
    items: Vec<MirConstant>,
) -> MirStatement {
    statement(MirStatementKind::Construct {
        destination: MirPlace::local(MirLocalId(id)),
        aggregate: MirAggregate {
            kind,
            ty,
            fields: MirAggregateFields::Ordered(
                items
                    .into_iter()
                    .map(|item| MirAggregateItem::Operand(MirOperand::Constant(item)))
                    .collect(),
            ),
        },
    })
}

fn runtime_call(
    destination: Option<u32>,
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination: destination.map(|id| MirPlace::local(MirLocalId(id))),
        call: MirRuntimeCall {
            intrinsic,
            args,
            return_ty,
        },
    })
}

/// Build the reverse-AD pair the lowering test drives: concat two peers along axis 1, then
/// slice input 1 back out of the cotangent. With `mismatched`, the second peer widens the
/// non-concat axis instead (`[4, 2]` against `[3, 2]`), which the executor must refuse.
fn axis_concat_program(
    mismatched: bool,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> MirProgram {
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§\n");
    let text = MirType::semantic(types.primitive(Primitive::String));
    let handle = MirType::semantic(types.intern(Type::Struct(radix_types::DefId(900))));
    let base = types.intern(Type::Struct(radix_types::DefId(901)));
    let view = MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let float_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let float = MirType::semantic(float_id);
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let flat_list = MirType::semantic(types.array(float_id));
    let coordinates = MirType::semantic(types.array(integer_id));
    let tensor_of = |types: &mut TypeTable, dims: &[u64]| {
        let dims: Vec<_> = dims
            .iter()
            .map(|&extent| types.intern_index(IndexExpr::Literal(extent)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        MirType::semantic(types.intern(Type::Tensor(float_id, shape)))
    };
    let peer0_ty = tensor_of(types, &[3, 2]);
    let peer1_ty = tensor_of(types, if mismatched { &[4, 2] } else { &[3, 4] });
    let concat_ty = tensor_of(types, &[3, 6]);
    let place = |id: u32| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let int = |value: i64| MirOperand::Constant(MirConstant::Int(value));
    let float_values = |values: &[f64]| values.iter().map(|&v| MirConstant::Float(v)).collect();

    let mut statements = vec![
        construct(
            2,
            flat_list.clone(),
            MirAggregateKind::Array,
            float_values(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ),
        construct(
            4,
            coordinates.clone(),
            MirAggregateKind::Array,
            vec![MirConstant::Int(3), MirConstant::Int(2)],
        ),
        construct(0, peer0_ty.clone(), MirAggregateKind::Tensor, Vec::new()),
        runtime_call(
            Some(0),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![place(0), place(2), place(4)],
            peer0_ty.clone(),
        ),
        construct(
            3,
            flat_list.clone(),
            MirAggregateKind::Array,
            float_values(if mismatched {
                &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
            } else {
                &[
                    7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
                ]
            }),
        ),
        construct(
            5,
            coordinates.clone(),
            MirAggregateKind::Array,
            vec![
                MirConstant::Int(3),
                MirConstant::Int(if mismatched { 4 } else { 3 }),
            ],
        ),
        construct(1, peer1_ty.clone(), MirAggregateKind::Tensor, Vec::new()),
        runtime_call(
            Some(1),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![place(1), place(3), place(5)],
            peer1_ty.clone(),
        ),
        runtime_call(
            Some(6),
            MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
            vec![int(1), place(0), place(1)],
            concat_ty,
        ),
    ];
    let mut locals = vec![
        local(0, peer0_ty, false),
        local(1, peer1_ty.clone(), false),
        local(2, flat_list.clone(), false),
        local(3, flat_list.clone(), false),
        local(4, coordinates.clone(), false),
        local(5, coordinates, false),
        local(6, concat_ty, true),
        local(7, peer1_ty.clone(), true),
        local(8, flat_list.clone(), true),
        local(9, flat_list.clone(), true),
    ];
    if !mismatched {
        locals.extend([
            local(10, handle, true),
            local(11, view, true),
            local(12, text, true),
        ]);
        statements.extend([
            runtime_call(
                Some(10),
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                handle,
            ),
            runtime_call(
                Some(11),
                MirIntrinsic::Channel(MirSermoOp::SendView),
                vec![place(10)],
                view,
            ),
        ]);
        // Slice input 1 back out of the cotangent, then print both results flattened.
        // Each element is copied, never computed, so the printed float text is exact.
        statements.extend([
            runtime_call(
                Some(7),
                MirIntrinsic::Collection(MirCollectionOp::TensorSliceAxis),
                vec![int(1), int(1), place(6), place(0), place(1)],
                peer1_ty.clone(),
            ),
            runtime_call(
                Some(8),
                MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                vec![place(6)],
                flat_list.clone(),
            ),
            runtime_call(
                Some(12),
                MirIntrinsic::FormatString { template },
                vec![place(8)],
                text,
            ),
            runtime_call(
                None,
                MirIntrinsic::Channel(MirSermoOp::Send),
                vec![place(11), place(12)],
                unit,
            ),
            runtime_call(
                Some(9),
                MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                vec![place(7)],
                flat_list,
            ),
            runtime_call(
                Some(12),
                MirIntrinsic::FormatString { template },
                vec![place(9)],
                text,
            ),
            runtime_call(
                None,
                MirIntrinsic::Channel(MirSermoOp::Send),
                vec![place(11), place(12)],
                unit,
            ),
        ]);
    } else {
        locals.truncate(7);
    }
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(1),
            source: None,
            name: None,
            params: Vec::new(),
            locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: unit,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
        ..MirProgram::default()
    }
}

/// Emit the program through the real JIT pipeline with this module's bridge installed and
/// run it. A shape failure traps inside `run_program` and never returns.
fn run_axis_concat_jit(mismatched: bool) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let program = axis_concat_program(mismatched, &mut types, &mut interner);
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    context.sermo_def = Some(radix_types::DefId(900));
    context.meus_def = Some(radix_types::DefId(901));
    let validated = ValidatedMir::new(program, context).expect("axis concat MIR validates");
    let mut symbols = console_sink::symbols();
    symbols.extend(bridge_symbols());
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let image = radix_mir_clif::emit_jit_function(
        &validated,
        &interner,
        &symbols,
        Some(&route),
        MirFunctionId(1),
    )
    .expect("axis concat JIT emission");
    install_host_tensors(
        Vec::new(),
        PathBuf::from("axis-concat-bridge-jit-test"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
    // SAFETY: the image and registered bridge live for the duration of this run.
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), image.incipit()) };
    BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
    assert_eq!(status, 0);
}

#[test]
fn axis_concat_jit_bridge_runs_concat_and_slice_on_the_real_bridge() {
    const CHILD: &str = "FABER_AXIS_CONCAT_JIT_CHILD";
    if std::env::var(CHILD).is_ok() {
        run_axis_concat_jit(false);
        return;
    }

    // The JIT runtime may exit the process; capture the program's real stdout in a child.
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::axis_concat_jit_bridge_runs_concat_and_slice_on_the_real_bridge",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run axis concat JIT child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "axis concat child failed with {}:\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    // Concat along axis 1 lays each row out as `[p0 row] ++ [p1 row]`; the slice of input 1
    // recovers p1 exactly. Both shapes follow from the printed row-major element order.
    assert!(
        stdout.contains(
            "[1.0, 2.0, 7.0, 8.0, 9.0, 10.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0, 5.0, 6.0, 15.0, 16.0, 17.0, 18.0]\n",
        ),
        "concat flatten must read [3,2]++[3,4] row by row: {stdout:?}"
    );
    assert!(
        stdout.contains("[7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]\n"),
        "slice of input 1 must recover p1: {stdout:?}"
    );
}

#[test]
fn axis_concat_jit_non_axis_extent_mismatch_traps_with_executor_message() {
    use radix_mir_values::tensor_concat::AxisConcatError;

    const CHILD: &str = "FABER_AXIS_CONCAT_JIT_TRAP_CHILD";
    if std::env::var(CHILD).is_ok() {
        run_axis_concat_jit(true);
        panic!("a non-axis extent mismatch must trap");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::axis_concat_jit_non_axis_extent_mismatch_traps_with_executor_message",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run axis concat trap child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The bridge refuses the run through the executor the interpreter shares
    // (`concat_axis`'s own error), so its message and the trap class must match.
    // The expected stderr line comes from the shared executor's message helper and
    // the runtime contract's own trap-line prefix, never copied prose.
    let expected = AxisConcatError::Extent {
        axis: 0,
        expected: 3,
        found: 4,
    };
    let expected_line = trap_line(&expected.message());
    assert_eq!(
        output.status.code(),
        Some(exit_status(TrapKind::ProgramLogic)),
        "{stderr}"
    );
    assert_eq!(
        stderr.lines().collect::<Vec<_>>(),
        vec![expected_line],
        "trap identity: {stderr:?}"
    );
}

//! End-to-end host tensor Fill through the JIT and registered bridge.

#[path = "../../../faber/tests/support/console_sink.rs"]
mod console_sink;

use super::*;
use radix::module::lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn terminator(kind: MirTerminatorKind) -> MirTerminator {
    MirTerminator { kind, span: span() }
}

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: terminator(kind),
        span: span(),
    }
}

fn assign(place: MirPlace, id: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    statement(MirStatementKind::Assign {
        place,
        value: MirValue {
            id: MirValueId(id),
            kind,
            ty,
            span: span(),
        },
    })
}

fn format_output(
    operand: MirOperand,
    text: MirType,
    template: radix::module::lexer::Symbol,
) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::local(MirLocalId(10))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::FormatString { template },
            args: vec![operand],
            return_ty: text,
        },
    })
}

fn send_output(unit: MirType) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Channel(MirSermoOp::Send),
            args: vec![
                MirOperand::Place(MirPlace::local(MirLocalId(9))),
                MirOperand::Place(MirPlace::local(MirLocalId(10))),
            ],
            return_ty: unit,
        },
    })
}

fn function(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals,
        temps,
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

struct FillProgram {
    receiver_shape: Vec<i64>,
    fill_data: Vec<MirConstant>,
    fill_shape: Vec<i64>,
    fill_scalar: Option<MirConstant>,
    drop_first_fill: bool,
}

fn fill_row_program(
    case: &FillProgram,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> (MirProgram, TypeTable) {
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
    let receiver_axes: Vec<_> = case
        .receiver_shape
        .iter()
        .map(|extent| radix_types::IndexExpr::Literal(*extent as u64))
        .map(|expr| types.intern_index(expr))
        .collect();
    let tensor_element = types.intern_index(radix_types::IndexExpr::Tuple(receiver_axes));
    let receiver_id = types.intern(Type::Tensor(float_id, tensor_element));
    let receiver = MirType::semantic(receiver_id);
    let fill_axes: Vec<_> = case
        .fill_shape
        .iter()
        .map(|extent| radix_types::IndexExpr::Literal(*extent as u64))
        .map(|expr| types.intern_index(expr))
        .collect();
    let fill_extents = types.intern_index(radix_types::IndexExpr::Tuple(fill_axes));
    let fill_tensor = MirType::semantic(types.intern(Type::Tensor(float_id, fill_extents)));
    let shape_list = MirType::semantic(types.array(integer_id));
    let data_list = MirType::semantic(types.array(float_id));
    let float = MirType::semantic(float_id);
    let unit = MirType::semantic(types.primitive(Primitive::Void));

    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id, ty, kind, items| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(items),
            },
        })
    };
    let call = |destination: Option<MirPlace>,
                intrinsic: MirIntrinsic,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    let list_items = |items: &[MirConstant]| {
        items
            .iter()
            .map(|item| MirAggregateItem::Operand(MirOperand::Constant(item.clone())))
            .collect()
    };
    let fill_operand = case
        .fill_scalar
        .clone()
        .map(MirOperand::Constant)
        .unwrap_or_else(|| MirOperand::Place(place(3)));
    let statements = vec![
        call(
            Some(place(8)),
            MirIntrinsic::ChannelOpen,
            vec![MirOperand::Constant(MirConstant::String(route))],
            handle,
        ),
        call(
            Some(place(9)),
            MirIntrinsic::Channel(MirSermoOp::SendView),
            vec![MirOperand::Place(place(8))],
            view,
        ),
        construct(0, receiver, MirAggregateKind::Tensor, vec![]),
        construct(
            1,
            shape_list,
            MirAggregateKind::Array,
            list_items(
                &case
                    .receiver_shape
                    .iter()
                    .map(|extent| MirConstant::Int(*extent))
                    .collect::<Vec<_>>(),
            ),
        ),
        assign(
            place(2),
            0,
            float,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
        ),
        call(
            Some(place(0)),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Place(place(2)),
                MirOperand::Place(place(1)),
            ],
            receiver,
        ),
        construct(3, fill_tensor, MirAggregateKind::Tensor, vec![]),
        construct(
            4,
            data_list,
            MirAggregateKind::Array,
            list_items(&case.fill_data),
        ),
        construct(
            5,
            shape_list,
            MirAggregateKind::Array,
            list_items(
                &case
                    .fill_shape
                    .iter()
                    .map(|extent| MirConstant::Int(*extent))
                    .collect::<Vec<_>>(),
            ),
        ),
        call(
            Some(place(3)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(place(3)),
                MirOperand::Place(place(4)),
                MirOperand::Place(place(5)),
            ],
            fill_tensor,
        ),
        // The bound fill must leave the receiver untouched.
        call(
            (!case.drop_first_fill).then_some(place(6)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(0)), fill_operand],
            receiver,
        ),
        format_output(MirOperand::Place(place(6)), text, template),
        send_output(unit),
        format_output(MirOperand::Place(place(0)), text, template),
        send_output(unit),
        // Filling the result again must not mutate either earlier tensor.
        call(
            Some(place(7)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![
                MirOperand::Place(place(6)),
                MirOperand::Constant(MirConstant::Float(-9.5)),
            ],
            receiver,
        ),
        format_output(MirOperand::Place(place(7)), text, template),
        send_output(unit),
        format_output(MirOperand::Place(place(6)), text, template),
        send_output(unit),
        format_output(MirOperand::Place(place(0)), text, template),
        send_output(unit),
        // A dropped row Fill mutates its receiver.
        call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(0)), MirOperand::Place(place(3))],
            receiver,
        ),
        format_output(MirOperand::Place(place(0)), text, template),
        send_output(unit),
        // Mutating the original must not change either bound result.
        format_output(MirOperand::Place(place(6)), text, template),
        send_output(unit),
        format_output(MirOperand::Place(place(7)), text, template),
        send_output(unit),
        // A dropped scalar Fill also mutates its receiver.
        call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Constant(MirConstant::Float(-3.25)),
            ],
            receiver,
        ),
        format_output(MirOperand::Place(place(0)), text, template),
        send_output(unit),
        format_output(MirOperand::Place(place(6)), text, template),
        send_output(unit),
        format_output(MirOperand::Place(place(7)), text, template),
        send_output(unit),
    ];
    let locals = [
        receiver,
        shape_list,
        float,
        fill_tensor,
        data_list,
        shape_list,
        receiver,
        receiver,
        handle,
        view,
        text,
    ]
    .into_iter()
    .zip(0..)
    .map(|(ty, id)| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    })
    .collect();
    (
        MirProgram {
            functions: vec![function(
                1,
                vec![],
                locals,
                vec![],
                vec![block(0, statements, MirTerminatorKind::Return(None))],
                unit,
            )],
        },
        types.clone(),
    )
}

struct Case {
    shape: Vec<i64>,
    fill_shape: Vec<i64>,
    fill: Vec<f64>,
    scalar: bool,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            shape: vec![2, 3],
            fill_shape: vec![2],
            fill: vec![1.5, 2.5],
            scalar: false,
        },
        Case {
            shape: vec![4],
            fill_shape: vec![],
            fill: vec![3.5],
            scalar: false,
        },
        Case {
            shape: vec![2, 0],
            fill_shape: vec![2],
            fill: vec![1.5, 2.5],
            scalar: false,
        },
        Case {
            shape: vec![2, 3, 4],
            fill_shape: vec![2, 3],
            fill: vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
            scalar: false,
        },
        Case {
            shape: vec![2, 0],
            fill_shape: vec![2],
            fill: vec![7.5, 8.5],
            scalar: true,
        },
        Case {
            shape: vec![2, 3],
            fill_shape: vec![2],
            fill: vec![7.5, 8.5],
            scalar: true,
        },
    ]
}

// Compute values by decoding each receiver coordinate, independently of the bridge's traversal.
fn expected(case: &Case) -> String {
    let count = case.shape.iter().map(|&n| n as usize).product::<usize>();
    let row_values: Vec<_> = (0..count)
        .map(|flat_index| {
            let mut row_index = 0;
            for axis in 0..case.shape.len().saturating_sub(1) {
                let stride = case.shape[axis + 1..]
                    .iter()
                    .map(|&extent| extent as usize)
                    .product::<usize>();
                let coordinate = (flat_index / stride) % case.shape[axis] as usize;
                row_index = row_index * case.shape[axis] as usize + coordinate;
            }
            case.fill[row_index]
        })
        .collect();
    let bound_values: Vec<_> = if case.scalar {
        vec![case.fill[0]; count]
    } else {
        row_values.clone()
    };
    // The runtime renders a whole float with one fraction digit (`0.0`),
    // the shared display contract every route follows.
    let line = |values: &[f64]| {
        format!(
            "[{}]\n",
            values
                .iter()
                .copied()
                .map(radix_runtime_contract::display::display_fractus)
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let zeros = vec![0.0; count];
    let replaced = vec![-9.5; count];
    let dropped_scalar = vec![-3.25; count];
    format!(
        "{}{}{}{}{}{}{}{}{}{}{}",
        line(&bound_values),
        line(&zeros),
        line(&replaced),
        line(&bound_values),
        line(&zeros),
        line(&row_values),
        line(&bound_values),
        line(&replaced),
        line(&dropped_scalar),
        line(&bound_values),
        line(&replaced),
    )
}

fn run_fill_jit(fixture: &FillProgram) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (program, types) = fill_row_program(fixture, &mut types, &mut interner);
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    context.sermo_def = Some(radix_types::DefId(900));
    context.meus_def = Some(radix_types::DefId(901));
    let validated = ValidatedMir::new(program, context).expect("fill MIR validates");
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
    .expect("fill JIT emission");
    install_host_tensors_with_record_specs(
        &validated,
        &interner,
        Vec::new(),
        PathBuf::from("tensor-fill-jit-test"),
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
fn tensor_fill_row_broadcast_real_bridge_jit() {
    const CHILD: &str = "FABER_FILL_JIT_CASE";
    let cases = cases();
    if let Ok(index) = std::env::var(CHILD) {
        let case = &cases[index.parse::<usize>().expect("case index")];
        let fixture = FillProgram {
            receiver_shape: case.shape.clone(),
            fill_shape: case.fill_shape.clone(),
            fill_data: case.fill.iter().copied().map(MirConstant::Float).collect(),
            fill_scalar: case.scalar.then_some(MirConstant::Float(case.fill[0])),
            drop_first_fill: false,
        };
        run_fill_jit(&fixture);
        return;
    }
    for (index, case) in cases.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                &format!(
                    "{}::tensor_fill_row_broadcast_real_bridge_jit",
                    module_path!().split_once("::").expect("crate module").1
                ),
                "--nocapture",
            ])
            .env(CHILD, index.to_string())
            .output()
            .expect("run JIT child");
        assert!(output.status.success(), "case {index}: {output:?}");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
        assert!(stdout.contains(&expected(case)), "case {index}: {stdout:?}");
        assert!(
            output.stderr.is_empty(),
            "case {index}: {:?}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn tensor_fill_row_broadcast_real_bridge_jit_rejects_shapes() {
    const CHILD: &str = "FABER_FILL_JIT_INVALID_CASE";
    let cases: &[(&[i64], &[i64], bool)] = &[
        (&[2, 3], &[1, 2], false),    // wrong rank
        (&[2, 3], &[3], false),       // wrong extent
        (&[2, 3, 4], &[3, 2], false), // same number of cells, wrong prefix
        (&[2, 3, 4], &[3, 2], true),  // dropped fill checks the prefix too
        (&[2, 0, 4], &[0, 2], false), // equal empty counts still need matching axes
    ];
    if let Ok(index) = std::env::var(CHILD) {
        let (receiver_shape, fill_shape, drop_first_fill) =
            cases[index.parse::<usize>().expect("case index")];
        let count = fill_shape.iter().product::<i64>() as usize;
        let fixture = FillProgram {
            receiver_shape: receiver_shape.to_vec(),
            fill_shape: fill_shape.to_vec(),
            fill_data: vec![MirConstant::Float(1.5); count],
            fill_scalar: None,
            drop_first_fill,
        };
        run_fill_jit(&fixture);
        panic!("incompatible shape must trap");
    }
    for index in 0..cases.len() {
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                &format!(
                    "{}::tensor_fill_row_broadcast_real_bridge_jit_rejects_shapes",
                    module_path!().split_once("::").expect("crate module").1
                ),
                "--nocapture",
            ])
            .env(CHILD, index.to_string())
            .output()
            .expect("run invalid-shape JIT child");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(70), "case {index}: {stderr}");
        assert!(
            stderr.contains("tensor broadcast shape mismatch"),
            "case {index}: {stderr}"
        );
    }
}

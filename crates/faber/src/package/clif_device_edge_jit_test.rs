//! End-to-end custom tensor edge policies through Cranelift-generated callbacks: the bridge
//! invokes JIT remap/transform shims, a callback reenters the bridge, materialize copies the
//! resolved view, and an out-of-bounds remap ends the run with the interpreter's identity.

use super::*;
use radix::module::lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{DefId, IndexExpr, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    }
}

fn parameter(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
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

fn construct(
    id: u32,
    ty: MirType,
    kind: MirAggregateKind,
    items: Vec<MirAggregateItem>,
) -> MirStatement {
    statement(MirStatementKind::Construct {
        destination: MirPlace::local(MirLocalId(id)),
        aggregate: MirAggregate {
            kind,
            ty,
            fields: MirAggregateFields::Ordered(items),
        },
    })
}

fn call(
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

fn items(items: &[MirConstant]) -> Vec<MirAggregateItem> {
    items
        .iter()
        .map(|item| MirAggregateItem::Operand(MirOperand::Constant(item.clone())))
        .collect()
}

fn function(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    statements: Vec<MirStatement>,
    result: Option<u32>,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(
                    result.map(|id| MirOperand::Place(MirPlace::local(MirLocalId(id)))),
                ),
                span: span(),
            },
            span: span(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    }
}

/// Build a three-element float tensor, shift it by one, and resolve a custom policy over it.
///
/// The JIT remap callback rebuilds its return coordinates through a tensor read so the bridge is
/// reentered from generated code; the transform callback negates the selected cell. `remap_oob`
/// makes the callback return a coordinate outside the axis, which is the policy-mapping failure.
fn edge_program(remap_oob: bool, types: &mut TypeTable) -> MirProgram {
    let float_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let float = MirType::semantic(float_id);
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let coordinates = MirType::semantic(types.array(integer_id));
    let float_list = MirType::semantic(types.array(float_id));
    let extent = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float_id, shape)));
    let optional = types.intern(Type::Option(float_id));
    let shifted_tensor = MirType::semantic(types.intern(Type::Tensor(optional, shape)));
    let one_extent = types.intern_index(IndexExpr::Literal(1));
    let one_shape = types.intern_index(IndexExpr::Tuple(vec![one_extent]));
    let one_tensor = MirType::semantic(types.intern(Type::Tensor(float_id, one_shape)));
    let policy_def = DefId(9);
    let policy = MirType::semantic(types.intern(Type::Struct(policy_def)));

    // A remap callback (receiver, coordinates) -> coordinates. Its MIR params stay in the
    // callback contract; the lowering inserts the unused environment word in the shim.
    let remap = function(
        2,
        vec![parameter(0, policy), parameter(1, coordinates)],
        vec![
            local(0, policy),
            local(1, coordinates),
            local(2, coordinates),
            local(3, one_tensor),
            local(4, float_list),
            local(5, coordinates),
            local(6, float),
            local(7, coordinates),
        ],
        vec![
            construct(
                2,
                coordinates,
                MirAggregateKind::Array,
                items(&[MirConstant::Int(if remap_oob { 7 } else { 0 })]),
            ),
            // Reenter the bridge from generated code: build a one-cell tensor and read it.
            construct(
                4,
                float_list,
                MirAggregateKind::Array,
                items(&[MirConstant::Float(7.0)]),
            ),
            construct(
                5,
                coordinates,
                MirAggregateKind::Array,
                items(&[MirConstant::Int(1)]),
            ),
            construct(3, one_tensor, MirAggregateKind::Tensor, Vec::new()),
            call(
                Some(3),
                MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(4))),
                    MirOperand::Place(MirPlace::local(MirLocalId(5))),
                ],
                one_tensor,
            ),
            construct(
                7,
                coordinates,
                MirAggregateKind::Array,
                items(&[MirConstant::Int(0)]),
            ),
            call(
                Some(6),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(7))),
                ],
                float,
            ),
        ],
        Some(2),
        coordinates,
    );

    // A transform callback (receiver, coordinates, value) -> value negates the selected cell.
    let transform = function(
        3,
        vec![
            parameter(0, policy),
            parameter(1, coordinates),
            parameter(2, float),
        ],
        vec![
            local(0, policy),
            local(1, coordinates),
            local(2, float),
            local(3, float),
        ],
        vec![assign(
            MirPlace::local(MirLocalId(3)),
            1,
            float,
            MirValueKind::Unary {
                op: MirUnOp::Neg,
                operand: MirOperand::Place(MirPlace::local(MirLocalId(2))),
            },
        )],
        Some(3),
        float,
    );

    let statements = vec![
        construct(0, tensor, MirAggregateKind::Tensor, Vec::new()),
        construct(
            1,
            float_list,
            MirAggregateKind::Array,
            items(&[
                MirConstant::Float(1.0),
                MirConstant::Float(2.0),
                MirConstant::Float(3.0),
            ]),
        ),
        construct(
            2,
            coordinates,
            MirAggregateKind::Array,
            items(&[MirConstant::Int(3)]),
        ),
        call(
            Some(0),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                MirOperand::Place(MirPlace::local(MirLocalId(2))),
            ],
            tensor,
        ),
        construct(
            4,
            coordinates,
            MirAggregateKind::Array,
            items(&[MirConstant::Int(1)]),
        ),
        call(
            Some(3),
            MirIntrinsic::Collection(MirCollectionOp::TensorShift),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(4))),
            ],
            shifted_tensor,
        ),
        call(
            Some(5),
            MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                policy_def,
                remap: MirFunctionId(2),
                transform: Some(MirFunctionId(3)),
            }),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(3)))],
            tensor,
        ),
        // The corpus cases materialize the resolved view, so the duplicate read is on this path.
        call(
            Some(6),
            MirIntrinsic::Collection(MirCollectionOp::TensorMaterialize),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(5)))],
            tensor,
        ),
        call(
            Some(7),
            MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(6)))],
            float_list,
        ),
        statement(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(7)))],
                return_ty: unit,
            },
        }),
    ];

    MirProgram {
        functions: vec![
            function(
                1,
                Vec::new(),
                vec![
                    local(0, tensor),
                    local(1, float_list),
                    local(2, coordinates),
                    local(3, shifted_tensor),
                    local(4, coordinates),
                    local(5, tensor),
                    local(6, tensor),
                    local(7, float_list),
                ],
                statements,
                None,
                unit,
            ),
            remap,
            transform,
        ],
    }
}

fn run_edge_jit(remap_oob: bool) {
    let mut types = TypeTable::new();
    let program = edge_program(remap_oob, &mut types);
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    // The policy class is a zero-field record; its receiver carries no data.
    context
        .struct_fields
        .insert(DefId(9), std::collections::HashMap::default());
    let validated = ValidatedMir::new(program, context).expect("custom edge MIR validates");
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let image = radix_mir_clif::emit_jit_function(
        &validated,
        &interner,
        &symbols,
        Some(&route),
        MirFunctionId(1),
    )
    .expect("custom edge JIT emission");
    install_host_tensors(
        Vec::new(),
        PathBuf::from("tensor-edge-custom-jit-test"),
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
fn custom_edge_jit_generated_callbacks_materialize_remapped_values() {
    const CHILD: &str = "FABER_EDGE_JIT_HAPPY";
    if std::env::var(CHILD).is_ok() {
        run_edge_jit(false);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::custom_edge_jit_generated_callbacks_materialize_remapped_values",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run custom edge JIT child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "child failed: {stdout}");
    assert!(
        stdout.contains("[2.0, 3.0, -1.0]\n"),
        "JIT callbacks must produce the interpreter's values: {stdout:?}"
    );
}

#[test]
fn custom_edge_jit_generated_remap_traps_with_the_interpreter_identity() {
    use radix_mir_values::tensor_edge::{
        CustomEdgePolicyError, CustomEdgeValueError, custom_edge_error,
    };

    const CHILD: &str = "FABER_EDGE_JIT_OOB";
    if std::env::var(CHILD).is_ok() {
        EDGE_TEST_DIAGNOSTIC.store(true, std::sync::atomic::Ordering::Relaxed);
        run_edge_jit(true);
        panic!("an out-of-bounds remap must trap");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::custom_edge_jit_generated_remap_traps_with_the_interpreter_identity",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run custom edge OOB JIT child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The interpreter maps this stage through `custom_edge_error`; the bridge hands that same
    // error to `fail_run`, whose trap prints its message and exits by its code's status class.
    let expected = custom_edge_error(
        CustomEdgeValueError::Policy(CustomEdgePolicyError::MappedCoordinateOutOfBounds),
        Span::default(),
    );
    assert_eq!(expected.code, radix_mir_values::RUNNER_CODE_INTERNAL);
    assert!(
        expected
            .issue
            .starts_with("runner_tensor_edge_policy_mapping_failed"),
        "interpreter identity: {}",
        expected.issue
    );
    let trap_line = format!("error: {}", expected.message);
    assert_eq!(
        output.status.code(),
        Some(expected.exit_status()),
        "{stderr}"
    );
    let identity = format!(
        "bridge diagnostic identity: {} {}",
        expected.code, expected.issue
    );
    assert_eq!(
        stderr.lines().collect::<Vec<_>>(),
        vec![identity, trap_line],
        "trap identity: {stderr:?}"
    );
}

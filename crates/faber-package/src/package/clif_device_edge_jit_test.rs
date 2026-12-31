#![cfg(feature = "private-tests")]
//! End-to-end custom tensor edge policies through Cranelift-generated callbacks: the bridge
//! invokes JIT remap/transform shims, a callback reenters the bridge, materialize copies the
//! resolved view, and an out-of-bounds remap ends the run with the interpreter's identity.

#[path = "../../../faber/tests/support/console_sink.rs"]
mod console_sink;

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

// Build the same formatted console sink used by production lowering.
fn console(
    types: &mut TypeTable,
    interner: &mut Interner,
    first: u32,
) -> (
    Vec<MirLocal>,
    Vec<MirStatement>,
    radix::module::lexer::Symbol,
    MirType,
) {
    let text = MirType::semantic(types.primitive(Primitive::String));
    let handle = MirType::semantic(types.intern(Type::Struct(DefId(900))));
    let base = types.intern(Type::Struct(DefId(901)));
    let view = MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§\n");
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    (
        vec![
            local(first, handle),
            local(first + 1, view),
            local(first + 2, text),
        ],
        vec![
            call(
                Some(first),
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                handle,
            ),
            call(
                Some(first + 1),
                MirIntrinsic::Channel(MirSermoOp::SendView),
                vec![place(first)],
                view,
            ),
        ],
        template,
        text,
    )
}

fn console_output(
    operand: MirOperand,
    first: u32,
    template: radix::module::lexer::Symbol,
    text: MirType,
    unit: MirType,
) -> [MirStatement; 2] {
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    [
        call(
            Some(first + 2),
            MirIntrinsic::FormatString { template },
            vec![operand],
            text,
        ),
        call(
            None,
            MirIntrinsic::Channel(MirSermoOp::Send),
            vec![place(first + 1), place(first + 2)],
            unit,
        ),
    ]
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
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

/// Build a three-element float tensor, shift it by one, and resolve a custom policy over it.
///
/// The JIT remap callback rebuilds its return coordinates through a tensor read so the bridge is
/// reentered from generated code; the transform callback negates the selected cell. `remap_oob`
/// makes the callback return a coordinate outside the axis, which is the policy-mapping failure.
fn edge_program(remap_oob: bool, types: &mut TypeTable, interner: &mut Interner) -> MirProgram {
    let (sink_locals, sink_open, template, text) = console(types, interner, 8);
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
    ];
    let mut statements = statements;
    statements.extend(sink_open);
    statements.extend(console_output(
        MirOperand::Place(MirPlace::local(MirLocalId(7))),
        8,
        template,
        text,
        unit,
    ));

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
                ]
                .into_iter()
                .chain(sink_locals)
                .collect(),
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
    let mut interner = Interner::new();
    let program = edge_program(remap_oob, &mut types, &mut interner);
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    context.sermo_def = Some(radix_types::DefId(900));
    context.meus_def = Some(radix_types::DefId(901));
    // The policy class is a zero-field record; its receiver carries no data.
    context
        .struct_fields
        .insert(DefId(9), std::collections::HashMap::default());
    let validated = ValidatedMir::new(program, context).expect("custom edge MIR validates");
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

// The padded TensorFromFlat contract is exercised against both engines below. The bridge's
// CF64 carrier is deliberately not used as evidence of a narrow logical component format.
fn narrow_padded_program(
    types: &mut TypeTable,
    width: radix_types::NumericWidth,
    le: radix::module::lexer::Symbol,
    interner: &mut Interner,
) -> MirProgram {
    let (sink_locals, sink_open, template, text) = console(types, interner, 17);
    let component = types.sized_numeric(Primitive::Float, width);
    let element = types.complex(component);
    let complex = MirType::semantic(element);
    let list = MirType::semantic(types.array(element));
    let integer = types.primitive(Primitive::Int);
    let indices = MirType::semantic(types.array(integer));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let extent = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let mut locals = vec![
        local(0, complex),
        local(1, list),
        local(2, indices),
        local(3, tensor),
        local(4, complex),
        local(5, indices),
        local(15, MirType::semantic(component)),
        local(16, MirType::semantic(component)),
    ];
    let mut statements = vec![
        assign(
            MirPlace::local(MirLocalId(15)),
            1,
            MirType::semantic(component),
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.5))),
        ),
        assign(
            MirPlace::local(MirLocalId(16)),
            2,
            MirType::semantic(component),
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(-2.0))),
        ),
        construct(
            0,
            complex,
            MirAggregateKind::Complex,
            vec![
                MirAggregateItem::Operand(place(15)),
                MirAggregateItem::Operand(place(16)),
            ],
        ),
        construct(
            1,
            list,
            MirAggregateKind::Array,
            vec![MirAggregateItem::Operand(place(0))],
        ),
        construct(
            2,
            indices,
            MirAggregateKind::Array,
            items(&[MirConstant::Int(3)]),
        ),
        construct(3, tensor, MirAggregateKind::Tensor, Vec::new()),
        assign(
            MirPlace::local(MirLocalId(4)),
            0,
            complex,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
        ),
        call(
            Some(3),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![place(3), place(1), place(2), place(4)],
            tensor,
        ),
        call(
            Some(5),
            MirIntrinsic::Collection(MirCollectionOp::TensorShape),
            vec![place(3)],
            indices,
        ),
    ];
    locals.extend(sink_locals);
    statements.extend(sink_open);
    statements.extend(console_output(place(5), 17, template, text, unit));
    // Read each cell through generated TensorGet and serialize it at its declared component
    // width. The byte image distinguishes f16 from bf16 as well as from float[4,3].
    let byte = types.bits(radix_types::BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    for index in 0..3 {
        let index_local = 6 + index * 3;
        let cell = index_local + 1;
        let encoded = index_local + 2;
        locals.extend([
            local(index_local, indices),
            local(cell, complex),
            local(encoded, bytes),
        ]);
        statements.push(construct(
            index_local,
            indices,
            MirAggregateKind::Array,
            items(&[MirConstant::Int(i64::from(index))]),
        ));
        statements.push(call(
            Some(cell),
            MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            vec![place(3), place(index_local)],
            complex,
        ));
        statements.extend(console_output(place(cell), 17, template, text, unit));
        statements.push(call(
            Some(encoded),
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: complex,
                target_ty: bytes,
                params: vec![le],
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![place(cell)],
            bytes,
        ));
        statements.extend(console_output(place(encoded), 17, template, text, unit));
    }
    locals.sort_by_key(|local| local.id.0);
    MirProgram {
        functions: vec![function(1, Vec::new(), locals, statements, None, unit)],
    }
}

#[test]
fn narrow_complex_padded_fill_matches_expected() {
    use radix_types::{FloatFormat, NumericWidth};

    const CHILD: &str = "FABER_NARROW_PADDED_PARITY";
    let cases = [
        (
            NumericWidth::F16,
            "[0x00, 0x3e, 0x00, 0xc0]",
            "[0x00, 0x00, 0x00, 0x00]",
        ),
        (
            NumericWidth::BF16,
            "[0xc0, 0x3f, 0x00, 0xc0]",
            "[0x00, 0x00, 0x00, 0x00]",
        ),
        (
            NumericWidth::FloatBits(FloatFormat::new(true, 4, 3).unwrap()),
            "[0x3c, 0xc0]",
            "[0x00, 0x00]",
        ),
    ];
    let child = std::env::var(CHILD)
        .ok()
        .map(|s| s.parse::<usize>().unwrap());
    let selected = child.map_or(0..cases.len(), |i| i..i + 1);
    for index in selected {
        let (width, first_bytes, zero_bytes) = cases[index];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let le = interner.intern("le");
        let program = narrow_padded_program(&mut types, width, le, &mut interner);
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        context.sermo_def = Some(radix_types::DefId(900));
        context.meus_def = Some(radix_types::DefId(901));
        let validated = ValidatedMir::new(program, context).expect("padded MIR validates");
        if child.is_some() {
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
            .expect("padded MIR JIT emission");
            install_host_tensors(
                Vec::new(),
                PathBuf::from("narrow-padded-parity"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
            );
            // SAFETY: the production runtime owns the arena and the JIT image remains live.
            let status = unsafe { faber_rt_clif::run_program(Vec::new(), image.incipit()) };
            BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            assert_eq!(status, 0);
            return;
        }
        let expected = vec![
            "[3]",
            "1.5 - 2.0i",
            first_bytes,
            "0.0 + 0.0i",
            zero_bytes,
            "0.0 + 0.0i",
            zero_bytes,
        ];
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                &format!(
                    "{}::narrow_complex_padded_fill_matches_expected",
                    module_path!().split_once("::").expect("crate module").1
                ),
                "--nocapture",
            ])
            .env(CHILD, index.to_string())
            .output()
            .expect("run JIT child");
        let stdout = String::from_utf8(output.stdout).expect("UTF-8 output");
        assert!(
            output.status.success(),
            "JIT case {index}: {stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains(&format!("{}\n", expected.join("\n"))),
            "JIT case {index}: {stdout:?}"
        );
    }
}

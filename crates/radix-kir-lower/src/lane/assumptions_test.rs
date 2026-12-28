use super::*;
use radix_kir::build::expr;
use radix_kir::param::{Access, AlignFact, Param};
use radix_kir::range::Facts;
use radix_kir::types::{ElemType, Type as KirType};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirFunctionId, MirParam, MirPlace, MirRuntimeCall, MirStatement, MirTemp,
    MirTerminator, MirType,
};
use radix_types::{IntPolicy, NumericWidth, Primitive};

#[test]
fn extracts_ranged_scalar_shape_and_prelaunch_assumptions() {
    let mut types = TypeTable::new();
    let span = Span::default();
    let f32_ty = types.primitive(Primitive::Float);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);
    let str_ty = types.primitive(Primitive::String);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let dh_ty = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, 1, 960);

    let sym_qd = radix_lexer::Symbol(10);
    let qd_idx = types.intern_index(IndexExpr::Param(sym_qd));
    let q_shape = types.intern_index(IndexExpr::Tuple(vec![qd_idx]));
    let q_ty = types.intern(Type::Tensor(f32_ty, q_shape));
    let o_shape = types.intern_index(IndexExpr::Tuple(vec![qd_idx]));
    let o_ty = types.intern(Type::Tensor(f32_ty, o_shape));

    let kernel_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: MirType::semantic(q_ty),
                mode: MirParamMode::Ref,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: MirType::semantic(o_ty),
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: MirType::semantic(i32_ty),
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: MirType::semantic(dh_ty),
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        return_ty: MirType::semantic(void_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Prelaunch check:
    //   assert H >= 1; assert H <= 4096;
    //   if !(H * dh == q.extent[0]) { return_error "bad" } else { return () }
    let prelaunch = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: kernel_fn.params.clone(),
        locals: Vec::new(),
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: MirType::semantic(bool_ty),
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: MirType::semantic(bool_ty),
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: MirType::semantic(i32_ty),
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: MirType::semantic(i32_ty),
                span,
            },
            MirTemp {
                id: MirTempId(4),
                ty: MirType::semantic(bool_ty),
                span,
            },
        ],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::GtEq,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                ty: MirType::semantic(bool_ty),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Assert,
                                args: vec![MirOperand::Temp(MirTempId(0))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::LtEq,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                    rhs: MirOperand::Constant(MirConstant::Int(4096)),
                                },
                                ty: MirType::semantic(bool_ty),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Assert,
                                args: vec![MirOperand::Temp(MirTempId(1))],
                                return_ty: MirType::semantic(void_ty),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(2)),
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Mul,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                },
                                ty: MirType::semantic(i32_ty),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(3)),
                            value: MirValue {
                                id: MirValueId(3),
                                kind: MirValueKind::TensorExtent {
                                    tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    axis: 0,
                                },
                                ty: MirType::semantic(i32_ty),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(4)),
                            value: MirValue {
                                id: MirValueId(4),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Eq,
                                    lhs: MirOperand::Temp(MirTempId(2)),
                                    rhs: MirOperand::Temp(MirTempId(3)),
                                },
                                ty: MirType::semantic(bool_ty),
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Value(MirValueId(4)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::ReturnError(MirOperand::Constant(
                        MirConstant::String(radix_lexer::Symbol(1)),
                    )),
                    span,
                },
                span,
            },
        ],
        return_ty: MirType::semantic(void_ty),
        error_ty: Some(MirType::semantic(str_ty)),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Lower a guard-free lane store with a host assert and require. Compare
    // each missing fact as well as the fully seeded device body.
    use radix_mir::{
        MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
        MirKernelResourceRole, MirKernelSignature, MirProjection, MirWorkgroupSize,
    };
    let mut device = kernel_fn.clone();
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let out_i64 = types.intern(Type::Tensor(i64_ty, o_shape));
    device.params[1].ty = MirType::semantic(out_i64);
    device.params[2].ty = MirType::semantic(i64_ty);
    let mut statements = Vec::new();
    for (id, lhs, rhs, op) in [
        (
            5,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Constant(MirConstant::Int(960)),
            MirBinOp::Mul,
        ),
        (
            6,
            MirOperand::Temp(MirTempId(5)),
            MirOperand::Constant(MirConstant::Int(1_000_000_000_000)),
            MirBinOp::Mul,
        ),
        (
            7,
            MirOperand::Temp(MirTempId(6)),
            MirOperand::Constant(MirConstant::Int(1_000_000_000_000)),
            MirBinOp::Div,
        ),
    ] {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(id)),
                value: MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Binary { op, lhs, rhs },
                    ty: MirType::semantic(i64_ty),
                    span,
                },
            },
            span,
        });
    }
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(20),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(7))),
                ty: MirType::semantic(i64_ty),
                span,
            },
        },
        span,
    });
    device.temps = prelaunch.temps.clone();
    device.temps.extend((5..8).map(|id| MirTemp {
        id: MirTempId(id),
        ty: MirType::semantic(i64_ty),
        span,
    }));
    device.blocks = vec![
        MirBlock {
            id: MirBlockId(0),
            statements: vec![prelaunch.blocks[0].statements[0].clone()],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(0)),
                    then_block: MirBlockId(1),
                    else_block: MirBlockId(3),
                },
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(1),
            statements: vec![prelaunch.blocks[0].statements[2].clone()],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(4)),
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(2),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(3),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Panic,
                        args: vec![MirOperand::Constant(MirConstant::String(
                            radix_lexer::Symbol(1),
                        ))],
                        return_ty: MirType::semantic(void_ty),
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(1)),
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(4),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(1)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(5),
                },
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(5),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                    radix_lexer::Symbol(1),
                ))),
                span,
            },
            span,
        },
    ];
    device.error_ty = Some(MirType::semantic(str_ty));
    let resource = |binding, local, ty, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: MirType::semantic(ty),
        element_count: if local < 2 {
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
        } else {
            1
        },
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: device.id,
        input: resource(
            0,
            0,
            f32_ty,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: vec![
            resource(
                2,
                2,
                i64_ty,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
            ),
            resource(
                3,
                3,
                dh_ty,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
            ),
        ],
        output: resource(
            1,
            1,
            i64_ty,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut interner = radix_lexer::Interner::new();
    interner.intern("dummy");
    assert_eq!(interner.intern("bad"), radix_lexer::Symbol(1));
    let mut context = radix_mir::MirValidationContext::new(&types);
    context.interner = radix_mir::MirInterner::Borrowed(&interner);
    let kernel = crate::lane::LaneKernel {
        name: "prelaunch_inspection",
        function: &device,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[(44, "bad".to_owned())],
        checked_slots: &[42],
    };
    let lower = |host| {
        crate::lane::lower_lane_kernel_with_prelaunch(
            &kernel,
            host,
            &radix_kir::Target::metal(),
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("kernel lowers")
    };
    let mut host = prelaunch.clone();
    host.params[2].ty = MirType::semantic(i64_ty);
    host.blocks[0].statements.truncate(3);
    host.blocks[0].terminator.kind = MirTerminatorKind::Branch {
        condition: MirOperand::Value(MirValueId(1)),
        then_block: MirBlockId(1),
        else_block: MirBlockId(2),
    };
    let unseeded_program = lower(None);
    let seeded_program = lower(Some(&host));
    let mut assert_only = host.clone();
    assert_only.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let assert_only_program = lower(Some(&assert_only));
    let mut require_only = host.clone();
    require_only.blocks[0].statements.remove(1);
    let require_only_program = lower(Some(&require_only));
    // Generated-code evidence, one check kind at a time: drop one check from the
    // host prelaunch and only that check's fault returns to the device body.
    // `assert_only` proves the require's predicate on the host, so the require's
    // throw fault is gone while the assert's own panic fault stays; `require_only`
    // proves the assert's predicate, so the panic is gone and the throw stays. The
    // seeded body below carries neither fault, nor a lane guard, mask or carrier.
    let assert_body = format!("{:?}", assert_only_program.stages[0].kernel().unwrap().body);
    let require_body = format!(
        "{:?}",
        require_only_program.stages[0].kernel().unwrap().body
    );
    assert!(
        assert_body.contains("code: 44") && !assert_body.contains("code: 42"),
        "{assert_body}"
    );
    assert!(
        require_body.contains("code: 42") && !require_body.contains("code: 44"),
        "{require_body}"
    );
    let unseeded_body = &unseeded_program.stages[0].kernel().unwrap().body;
    let body = &seeded_program.stages[0].kernel().unwrap().body;
    assert!(
        format!("{unseeded_body:?}").contains("Fault"),
        "{unseeded_body:#?}"
    );
    let dump = format!("{body:?}");
    assert!(
        !dump.contains("Fault") && !dump.contains("If {") && !dump.contains("Arith(And"),
        "{body:#?}"
    );
    assert!(dump.contains("Store"), "{body:#?}");
    assert!(
        radix_kir::capability::required(&unseeded_program)
            .iter()
            .any(|r| r.feature == radix_kir::capability::Feature::WideIntegerCarrier),
        "{:?}",
        radix_kir::capability::required(&unseeded_program)
    );
    assert!(
        !radix_kir::capability::required(&seeded_program)
            .iter()
            .any(|r| matches!(
                r.feature,
                radix_kir::capability::Feature::WideIntegerCarrier
                    | radix_kir::capability::Feature::WideUnsignedCarrier
            ))
    );

    let arg_buffers = vec![Some("b0".to_owned()), Some("b1".to_owned()), None, None];
    let arg_scalars = vec![
        None,
        None,
        Some(("h_dim".to_owned(), ScalarType::I32)),
        Some(("dh".to_owned(), ScalarType::I32)),
    ];
    let kir_params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ElemType::Value(KirType::Scalar(ScalarType::F32)),
            access: Access::Read,
            align: AlignFact::Element,
        },
        Param::Buffer {
            name: "b1".to_owned(),
            elem: ElemType::Value(KirType::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b0", 0),
        Param::extent("b1", 0),
        Param::Scalar {
            name: "h_dim".to_owned(),
            ty: KirType::Scalar(ScalarType::I32),
        },
        Param::Scalar {
            name: "dh".to_owned(),
            ty: KirType::Scalar(ScalarType::I32),
        },
    ];
    // The declared extent parameters, exactly as the lane and tensor routes
    // pass them: an assumption naming any other extent is dropped.
    let declared_extents: std::collections::HashSet<(String, u8)> = kir_params
        .iter()
        .filter_map(|param| match param {
            Param::Extent { buffer, axis } => Some((buffer.clone(), *axis)),
            _ => None,
        })
        .collect();
    let assumptions = extract_assumptions_for_params(
        &kernel_fn,
        &types,
        &arg_buffers,
        &arg_scalars,
        Some(&prelaunch),
        &declared_extents,
    );
    let tensor_kernel = LaneKernel {
        function: &kernel_fn,
        ..kernel
    };
    let tensor_full = extract_tensor_assumptions(&tensor_kernel, &kir_params, None);
    let tensor_partial_params: Vec<_> = kir_params
        .iter()
        .filter(|param| !matches!(param, Param::Extent { buffer, .. } if buffer == "b0"))
        .cloned()
        .collect();
    let tensor_partial = extract_tensor_assumptions(&tensor_kernel, &tensor_partial_params, None);
    assert!(format!("{tensor_full:?}").contains("buffer: \"b0\""));
    assert!(!format!("{tensor_partial:?}").contains("buffer: \"b0\""));
    let partial_extents = std::collections::HashSet::from([("b0".to_owned(), 0)]);
    let partial = extract_assumptions_for_params(
        &kernel_fn,
        &types,
        &arg_buffers,
        &arg_scalars,
        Some(&prelaunch),
        &partial_extents,
    );
    assert!(format!("{assumptions:?}").contains("buffer: \"b1\""));
    assert!(!format!("{partial:?}").contains("buffer: \"b1\""));
    assert!(
        partial
            .iter()
            .all(|expr| !mentions_undeclared_extent(expr, &partial_extents))
    );
    assert!(
        partial.iter().any(|expr| {
            let mut found = false;
            radix_kir::for_each_expr(expr, &mut |node| {
                if matches!(node, Expr::ExtentOf { buffer, axis: 0 } if buffer == "b0") {
                    found = true;
                }
            });
            found
        }),
        "declared extent facts should survive: {partial:?}"
    );
    let empty = Vec::new();
    let mut facts = Facts::analyze_with_assumptions(&empty, &kir_params, None, &assumptions);
    assert_eq!(
        facts.range(&expr::scalar_of("h_dim")),
        (Some(1), Some(4096))
    );
    assert_eq!(facts.range(&expr::scalar_of("dh")), (Some(1), Some(960)));
    assert_eq!(
        facts.range(&expr::extent_of("b0", 0)),
        (Some(1), Some(4096 * 960))
    );
    assert_eq!(
        facts.range(&expr::extent_of("b1", 0)),
        (Some(1), Some(4096 * 960))
    );
    // A kernel that binds no extent parameter keeps only facts it can
    // evaluate: shape facts reading an unbound extent drop instead of failing
    // validation, while declared scalar ranges and scalar prelaunch facts stay.
    let unbound = extract_assumptions_for_params(
        &kernel_fn,
        &types,
        &arg_buffers,
        &arg_scalars,
        Some(&prelaunch),
        &HashSet::new(),
    );
    assert!(
        unbound.iter().all(|fact| !touches_extent(fact)),
        "{unbound:?}"
    );
    let mut unbound_facts = Facts::analyze_with_assumptions(&empty, &kir_params, None, &unbound);
    // Without the shape facts an extent parameter carries only its intrinsic
    // bounds, not the transposed shape's 1..=4096*960 window.
    assert_eq!(
        unbound_facts.range(&expr::extent_of("b0", 0)),
        (Some(1), Some(4_294_901_760))
    );
    assert_eq!(
        unbound_facts.range(&expr::extent_of("b1", 0)),
        (Some(1), Some(4_294_901_760))
    );
    assert_eq!(
        unbound_facts.range(&expr::scalar_of("h_dim")),
        (Some(1), Some(4096))
    );
    assert_eq!(
        unbound_facts.range(&expr::scalar_of("dh")),
        (Some(1), Some(960))
    );
}

/// Whether an expression reads any buffer axis extent.
fn touches_extent(expr: &Expr) -> bool {
    matches!(expr, Expr::ExtentOf { .. }) || expr.children().into_iter().any(touches_extent)
}

#[test]
fn prelaunch_shape_arguments_only_resolve_matching_parameter_locals() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();
    let params = (0..2)
        .map(|id| MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span,
        })
        .collect();
    let mut prelaunch = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let buffers = vec![Some("b0".into()), Some("b1".into())];
    let scalars = vec![Some("s0".into()), Some("s1".into())];
    // `argument` indexes the call's operand vector, never the kernel's non-lane parameter
    // ordinal. `Some(1)` means the operand is the second parameter's own local, which must
    // resolve to parameter ordinal 1 ("b1"/"s1"); `None` means no assumption may be
    // produced, because the operand is not that parameter's local. The operand-1 cases pin
    // the silent misattribution: the old parameter-ordinal fallback answered with "b1"/"s1"
    // even though operand 1 was a constant, and with "b0"/"s0" at operand 0.
    // A parameter-copy duplicate (`emit_copy_param_entries`) is a local that is not a param,
    // so the resolver's parameter maps do not hold it; `MirLocalId(7)` has that same shape.
    let duplicate_param = MirOperand::Place(MirPlace::local(MirLocalId(7)));
    let shape_size = MirOperand::Constant(MirConstant::ShapeSize {
        shape: IndexId(0),
        axis: None,
    });
    let cases: [(u32, Vec<MirOperand>, Option<u32>); 6] = [
        (0, vec![MirOperand::Temp(MirTempId(7))], None),
        (0, vec![duplicate_param], None),
        (0, vec![shape_size.clone()], None),
        (
            0,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
            Some(1),
        ),
        (
            1,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            Some(1),
        ),
        (
            1,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                shape_size,
            ],
            None,
        ),
    ];
    for tensor in [false, true] {
        for (argument, operands, expected) in &cases {
            let shape = if tensor {
                MirShapeExpr::TensorAxis {
                    argument: *argument,
                    axis: 0,
                }
            } else {
                MirShapeExpr::ScalarArgument {
                    argument: *argument,
                }
            };
            prelaunch.blocks = vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TensorShapeSize(shape),
                                args: operands.clone(),
                                return_ty: ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Assert,
                                args: vec![MirOperand::Temp(MirTempId(0))],
                                return_ty: ty,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }];
            let mut assumptions = vec![];
            collect_prelaunch_assumptions(&prelaunch, &buffers, &scalars, &mut assumptions);
            match (*expected, tensor) {
                (None, _) => assert!(
                    assumptions.is_empty(),
                    "argument {argument} with {operands:?} assumed {assumptions:?}"
                ),
                (Some(ordinal), true) => {
                    let name = format!("b{ordinal}");
                    assert_eq!(assumptions.len(), 1, "{assumptions:?}");
                    assert!(
                        matches!(&assumptions[0], Expr::ExtentOf { buffer, axis: 0 } if *buffer == name),
                        "argument {argument} assumed {:?}, not {name}",
                        assumptions[0]
                    );
                }
                (Some(ordinal), false) => {
                    let name = format!("s{ordinal}");
                    assert_eq!(assumptions.len(), 1, "{assumptions:?}");
                    assert!(
                        matches!(&assumptions[0], Expr::ScalarOf(found) if *found == name),
                        "argument {argument} assumed {:?}, not {name}",
                        assumptions[0]
                    );
                }
            }
        }
    }
}

#[test]
fn kernel_assumptions_preserve_declared_stride_extents_without_axis_zero() {
    use crate::lane::body::{Bindings, Buffer};
    use crate::lane::types::{Carrier, Cell};
    use radix_kir::ir::StorePolicy;
    use radix_mir::abi::{
        MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
        MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize,
    };

    let mut types = TypeTable::new();
    let span = Span::default();
    let f32_ty = types.primitive(Primitive::Float);
    let void_ty = types.primitive(Primitive::Void);
    let d5 = types.intern_index(IndexExpr::Literal(5));
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let d256 = types.intern_index(IndexExpr::Literal(256));
    let d64 = types.intern_index(IndexExpr::Literal(64));
    let q_shape = types.intern_index(IndexExpr::Tuple(vec![d5, d3, d256, d64]));
    let s_shape = types.intern_index(IndexExpr::Tuple(vec![d5, d3, d256, d256]));
    let q_ty = types.intern(Type::Tensor(f32_ty, q_shape));
    let s_ty = types.intern(Type::Tensor(f32_ty, s_shape));

    let kernel_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: MirType::semantic(q_ty),
                mode: MirParamMode::Ref,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: MirType::semantic(s_ty),
                mode: MirParamMode::MutRef,
                span,
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        return_ty: MirType::semantic(void_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let res =
        |binding: u32, local: u32, role: MirKernelResourceRole, access: MirKernelResourceAccess| {
            MirKernelResource {
                group: 0,
                binding,
                role,
                kind: MirKernelResourceKind::StorageBuffer,
                access,
                element_ty: MirType::semantic(f32_ty),
                element_count: radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
                source_local: Some(MirLocalId(local)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            }
        };
    let signature = MirKernelSignature {
        function: kernel_fn.id,
        input: res(
            0,
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: vec![],
        output: res(
            1,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "gqa_scores",
        function: &kernel_fn,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 4,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };

    // Row-major indexing into non-domain `b0` ([5, 3, 256, 64]) only declares
    // stride extents axes 1, 2, 3 (never axis 0), while domain `b1` declares
    // all four axes 0..4.
    let f32_cell = Cell {
        scalar: ScalarType::F32,
        policy: StorePolicy::Plain,
        carrier: Carrier::F32,
        range: None,
    };
    let mut bindings = Bindings::for_lane();
    bindings.buffers.map.insert(
        (MirLocalId(0), None),
        Buffer {
            name: "b0".to_owned(),
            cell: f32_cell,
            lanes: None,
            packed: None,
            record: None,
        },
    );
    bindings.buffers.map.insert(
        (MirLocalId(1), None),
        Buffer {
            name: "b1".to_owned(),
            cell: f32_cell,
            lanes: None,
            packed: None,
            record: None,
        },
    );
    for axis in 1..4u8 {
        bindings.buffers.extents.insert(("b0".to_owned(), axis));
    }
    for axis in 0..4u8 {
        bindings.buffers.extents.insert(("b1".to_owned(), axis));
    }

    let assumptions = extract_kernel_assumptions(&kernel, &bindings, None);
    assert!(
        assumptions
            .iter()
            .all(|expr| !mentions_undeclared_extent(expr, &bindings.buffers.extents)),
        "undeclared extent leaked into assumptions: {assumptions:?}"
    );
    let kir_params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ElemType::Value(KirType::Scalar(ScalarType::F32)),
            access: Access::Read,
            align: AlignFact::Element,
        },
        Param::Buffer {
            name: "b1".to_owned(),
            elem: ElemType::Value(KirType::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b0", 1),
        Param::extent("b0", 2),
        Param::extent("b0", 3),
        Param::extent("b1", 0),
        Param::extent("b1", 1),
        Param::extent("b1", 2),
        Param::extent("b1", 3),
    ];
    let empty = Vec::new();
    let mut facts = Facts::analyze_with_assumptions(&empty, &kir_params, None, &assumptions);
    assert_eq!(facts.range(&expr::extent_of("b0", 1)), (Some(3), Some(3)));
    assert_eq!(
        facts.range(&expr::extent_of("b0", 2)),
        (Some(256), Some(256))
    );
    assert_eq!(facts.range(&expr::extent_of("b0", 3)), (Some(64), Some(64)));
    assert_eq!(facts.range(&expr::extent_of("b1", 0)), (Some(5), Some(5)));
}
